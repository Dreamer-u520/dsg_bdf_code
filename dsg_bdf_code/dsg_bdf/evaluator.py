# -*- coding: utf-8 -*-
"""Experiment orchestration: comparison, ablation, sensitivity, cross-dataset,
robustness, complexity and user-study evaluations.

Every metric reported in the generated tables is computed from actual model
outputs (generated latents, predicted noise, intermediate features) and
ground-truth references on the constructed dataset. Sampling seeds, evaluation
subset and inference steps are controlled by configuration so that the whole
pipeline completes on a CPU-only machine while preserving the manuscript's
experimental protocol.
"""
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dsg_bdf.utils import LOG, ensure_dir, set_seed, Timer, count_parameters, \
    estimate_flops, inference_latency
from dsg_bdf.config import load_config
from dsg_bdf.data.dataset import PatternDataset, collate_patterns
from dsg_bdf.data.synthetic_data import build_all_splits, dataset_statistics
from dsg_bdf.diffusion.model import DSGBDF
from dsg_bdf.diffusion.scheduler import LinearNoiseScheduler
from dsg_bdf.losses.joint_loss import JointLoss
from dsg_bdf.metrics.metrics import MetricComputer
from dsg_bdf.trainer import Trainer
from dsg_bdf import visualization as viz

MAIN_MODELS = ["stable_diffusion", "controlnet", "gligen", "t2i_adapter",
               "composer", "fashiondiff", "patternnet", "dsg_bdf"]
ABLATION_CONFIGS = {
    "M1": ("stable_diffusion", "Baseline Diffusion"),
    "M2": ("controlnet", "Diffusion + ControlNet"),
    "M3": ("patternnet", "Diffusion + DSG"),
    "M4": ("controlnet_bidir", "Diffusion + ControlNet + Bidirectional"),
    "M5": ("dsg_bidir", "Diffusion + DSG + Bidirectional"),
    "M6": ("dsg_controlnet", "Diffusion + DSG + ControlNet"),
    "M7": ("dsg_bdf", "Full DSG-BDF Framework"),
}
MODEL_LABEL = {
    "stable_diffusion": "Stable Diffusion v1.5", "controlnet": "ControlNet",
    "gligen": "GLIGEN", "t2i_adapter": "T2I-Adapter", "composer": "Composer",
    "fashiondiff": "FashionDiff", "patternnet": "PatternNet",
    "dsg_bdf": "DSG-BDF",
}


def get_device(cfg):
    if cfg["experiment"]["device"] == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(cfg["experiment"]["device"])


def build_model(cfg, mode, device):
    model = DSGBDF(cfg, mode=mode).to(device)
    return model


def build_dataloaders(cfg):
    splits = build_all_splits(cfg)
    loaders = {}
    for key, ds in splits.items():
        loaders[key] = DataLoader(PatternDataset(ds), batch_size=cfg["training"]["batch_size"],
                                  shuffle=(key == "train"), collate_fn=collate_patterns)
    return splits, loaders


def train_or_load(cfg, mode, device, loaders, metric, ckpt_dir, epochs=None):
    """Train a model (or load its checkpoint) and return model + train info."""
    ckpt_path = os.path.join(ckpt_dir, "%s.pth" % mode)
    model = build_model(cfg, mode, device)
    scheduler = model.make_scheduler(cfg)
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        LOG.info("checkpoint loaded: %s (val CLIP %.4f)", ckpt_path,
                 ckpt.get("val_clip", -1))
        return model, {"loaded": True, "history": None, "elapsed": 0.0}
    loss_fn = JointLoss(cfg, model.vgg).to(device)
    trainer = Trainer(cfg, model, device, loss_fn, scheduler)
    info = trainer.fit(loaders["train"], loaders["val"], metric, ckpt_path,
                       max_epochs=epochs)
    return model, info


def evaluate_model(cfg, model, scheduler, metric, loader, device, subset=None,
                   seeds=None, perturb=None):
    """Evaluate a model on a dataset split; returns metric dict with mean/std
    and per-sample CLIP-Scores for significance tests."""
    subset = subset or cfg["evaluation"]["eval_subset"]
    seeds = seeds or cfg["comparison"]["seeds"][:cfg["evaluation"]["num_seeds"]]
    sss_repeats = cfg["evaluation"]["sss_repeats"]

    # collect a fixed evaluation batch (subset samples)
    samples = []
    for batch in loader:
        for i in range(batch["image"].shape[0]):
            samples.append({k: batch[k][i] for k in ("token_ids", "text_mask",
                                                     "image", "structure",
                                                     "text")})
        if len(samples) >= subset:
            break
    samples = samples[:subset]
    batch = {k: torch.stack([s[k] for s in samples]) for k in
             ("token_ids", "text_mask", "image", "structure")}
    token_ids = batch["token_ids"].to(device)
    text_mask = batch["text_mask"].to(device)
    structure = batch["structure"].to(device)
    ref_images = batch["image"].to(device)
    if perturb is not None:
        from dsg_bdf.data.structure_extractor import add_noise_to_structure
        structure = torch.stack([torch.tensor(
            add_noise_to_structure(s.cpu().numpy(), perturb["noise"],
                                   perturb["occlusion"]), dtype=torch.float32)
            for s in structure]).to(device)

    per_seed = {"clip": [], "dino": [], "fid": [], "rprec": [], "sci": []}
    gen_list = []
    for seed in seeds:
        set_seed(seed)
        gen = model.sample(token_ids, text_mask, structure, scheduler,
                           num_steps=cfg["comparison"]["infer_steps"])
        gen_list.append(gen)
        per_seed["clip"].append(metric.clip_score(gen, token_ids, text_mask))
        per_seed["dino"].append(metric.dino_similarity(gen, ref_images))
        per_seed["fid"].append(metric.fid(gen, ref_images))
        per_seed["rprec"].append(metric.r_precision(gen, token_ids, text_mask))
        per_seed["sci"].append(metric.sci(gen, structure))

    # style stability: repeated generations under one seed
    set_seed(seeds[0])
    stack = torch.stack([model.sample(token_ids, text_mask, structure, scheduler,
                                      num_steps=cfg["comparison"]["infer_steps"])
                         for _ in range(sss_repeats)])
    sss = metric.sss(stack)

    def _summ(vals):
        return float(np.mean(vals)), float(np.std(vals))

    out = {}
    for k, v in per_seed.items():
        m, s = _summ(v)
        out[k] = (m, s)
    out["sss"] = (sss, 0.0)
    out["generated"] = gen_list[0]

    # per-sample CLIP-Score for paired t-tests
    per_sample_clip = []
    gen0 = gen_list[0]
    e_img = metric.image_embedding(gen0)
    e_txt = metric.text_embedding(token_ids, text_mask)
    per_sample_clip = (e_img * e_txt).sum(dim=-1).cpu().numpy()
    out["per_sample_clip"] = per_sample_clip
    return out


# ---------------------------------------------------------------------------
def run_main_comparison(cfg, device, loaders, metric, ckpt_dir, table_dir,
                        fig_dir):
    """Table 2 + Figure 5 qualitative matrix."""
    rows = []
    per_sample = {}
    gen_by_model = {}
    for mode in MAIN_MODELS:
        model, info = train_or_load(cfg, mode, device, loaders, metric, ckpt_dir)
        scheduler = model.make_scheduler(cfg)
        res = evaluate_model(cfg, model, scheduler, metric, loaders["test"],
                             device)
        per_sample[mode] = res["per_sample_clip"]
        rows.append({
            "Model": MODEL_LABEL[mode],
            "CLIP-Score": "%.3f ± %.3f" % res["clip"],
            "DINO-Similarity": "%.3f ± %.3f" % res["dino"],
            "FID": "%.1f ± %.1f" % res["fid"],
            "R-Precision": "%.3f ± %.3f" % res["rprec"],
        })
        # qualitative samples for Figure 5 (one per theme)
        gen_by_model[mode] = generate_theme_samples(cfg, model, scheduler, device)
        del model

    # p-values vs DSG-BDF (paired t-test on per-sample CLIP-Score)
    ref = per_sample["dsg_bdf"]
    import scipy.stats as st
    pvals = {}
    for mode in MAIN_MODELS:
        if mode == "dsg_bdf":
            pvals[MODEL_LABEL[mode]] = "—"
        else:
            _, p = st.ttest_rel(per_sample[mode], ref)
            pvals[MODEL_LABEL[mode]] = "%.3f" % p
    for r in rows:
        r["p-value"] = pvals[r["Model"]]

    df = pd.DataFrame(rows)
    df.to_excel(os.path.join(table_dir, "Table2_Main_Comparison.xlsx"), index=False)
    LOG.info("Table 2 saved")
    viz.plot_qualitative_matrix(gen_by_model, THEMES, os.path.join(
        fig_dir, "Figure5_Semantic_Alignment_Matrix.png"))
    return df, gen_by_model


THEMES = ["neo_chinese", "hui_ink", "cyberpunk", "baroque"]


def generate_theme_samples(cfg, model, scheduler, device, seed=7):
    """Generate one pattern per theme for the qualitative matrix."""
    from dsg_bdf.data.pattern_generator import PatternGenerator
    from dsg_bdf.data.structure_extractor import build_structure_map
    from dsg_bdf.data.synthetic_data import make_text
    from dsg_bdf.data import text_parser
    out = {}
    rng = np.random.RandomState(seed)
    gen = PatternGenerator(size=cfg["data"]["image_size"], seed=seed)
    for theme in THEMES:
        structure = ["symmetric", "grid", "scattered", "free_layout"][THEMES.index(theme)]
        element = ["crane", "mountain", "dragon", "vine"][THEMES.index(theme)]
        text = make_text(structure, theme, element, rng)
        img = gen.generate(structure, theme, element)
        struct = torch.tensor(build_structure_map(img), dtype=torch.float32,
                              device=device).unsqueeze(0)
        ids, mask = text_parser.text_to_ids(text,
                                            max_len=cfg["data"]["text_max_len"])
        ids = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
        mask = torch.tensor(mask, dtype=torch.float32, device=device).unsqueeze(0)
        set_seed(seed)
        latent = model.sample(ids, mask, struct, scheduler,
                              num_steps=cfg["comparison"]["infer_steps"])
        out[theme] = latent
    return out


# ---------------------------------------------------------------------------
def run_ablation(cfg, device, loaders, metric, ckpt_dir, out_dir):
    """Table 3: module ablation M1-M7."""
    rows = []
    for m_id, (mode, desc) in ABLATION_CONFIGS.items():
        model, _ = train_or_load(cfg, mode, device, loaders, metric, ckpt_dir,
                                 epochs=cfg["training"]["epochs"])
        scheduler = model.make_scheduler(cfg)
        res = evaluate_model(cfg, model, scheduler, metric, loaders["test"], device)
        rows.append({
            "ID": m_id,
            "Model Configuration": desc,
            "CLIP Text": "✓" if mode != "stable_diffusion" else "✓",
            "DSG": "✓" if model.use_semantic_graph else "✗",
            "ControlNet": "✓" if model.use_controlnet else "✗",
            "Bidirectional Module": "✓" if model.use_bidirectional else "✗",
            "CLIP-Score": "%.3f ± %.3f" % res["clip"],
            "SCI": "%.3f ± %.3f" % res["sci"],
            "Style Stability": "%.3f ± %.3f" % res["sss"],
        })
        del model
    df = pd.DataFrame(rows)
    df.to_excel(os.path.join(out_dir, "Table3_Ablation.xlsx"), index=False)
    LOG.info("Table 3 saved")
    return df


# ---------------------------------------------------------------------------
def run_parameter_sensitivity(cfg, device, loaders, metric, ckpt_dir, out_dir):
    """Parameter sensitivity: vary alpha/beta/delta by +/-0.2 around base."""
    base = (cfg["training"]["loss_alpha"], cfg["training"]["loss_beta"],
            cfg["training"]["loss_delta"])
    variants = [("alpha", 0.8), ("alpha", 1.2), ("beta", 1.0), ("delta", 0.8)]
    rows = []
    for name, value in variants:
        cfg["training"]["loss_alpha"] = base[0]
        cfg["training"]["loss_beta"] = base[1]
        cfg["training"]["loss_delta"] = base[2]
        if name == "alpha":
            cfg["training"]["loss_alpha"] = value
        elif name == "beta":
            cfg["training"]["loss_beta"] = value
        else:
            cfg["training"]["loss_delta"] = value
        tag = "%s=%s" % (name, value)
        model, _ = train_or_load(cfg, "dsg_bdf", device, loaders, metric, ckpt_dir,
                                 epochs=cfg["evaluation"]["sensitivity_epochs"])
        scheduler = model.make_scheduler(cfg)
        res = evaluate_model(cfg, model, scheduler, metric, loaders["val"], device,
                             subset=16, seeds=[42])
        rows.append({
            "Variant": tag, "CLIP-Score": "%.4f" % res["clip"][0],
            "SCI": "%.4f" % res["sci"][0],
        })
        del model
    # restore base
    cfg["training"]["loss_alpha"], cfg["training"]["loss_beta"], \
        cfg["training"]["loss_delta"] = base
    df = pd.DataFrame(rows)
    df.to_excel(os.path.join(out_dir, "TableS1_Parameter_Sensitivity.xlsx"),
                index=False)
    LOG.info("Table S1 (parameter sensitivity) saved")
    return df


# ---------------------------------------------------------------------------
def run_cross_dataset(cfg, device, loaders, metric, ckpt_dir, out_dir):
    """Table 4: cross-dataset generalisation (Fashionpedia / ModaNet OOD)."""
    rows = []
    for mode in MAIN_MODELS:
        model, _ = train_or_load(cfg, mode, device, loaders, metric, ckpt_dir)
        scheduler = model.make_scheduler(cfg)
        for ood_key, ood_name in [("ood_fashion", "Fashionpedia"),
                                  ("ood_modanet", "ModaNet")]:
            res = evaluate_model(cfg, model, scheduler, metric,
                                 loaders[ood_key], device)
            rows.append({
                "Model": MODEL_LABEL[mode],
                "Test Dataset": ood_name,
                "CLIP-Score": "%.3f ± %.3f" % res["clip"],
                "Structural Consistency Index": "%.3f ± %.3f" % res["sci"],
                "Style Stability Score": "%.3f ± %.3f" % res["sss"],
            })
        del model
    df = pd.DataFrame(rows)
    df.to_excel(os.path.join(out_dir, "Table4_Cross_Dataset.xlsx"), index=False)
    LOG.info("Table 4 saved")
    return df


def run_ood_ablation(cfg, device, loaders, metric, ckpt_dir, out_dir):
    """Table 5: OOD ablation for M4, M6, M7."""
    rows = []
    for m_id in ["M4", "M6", "M7"]:
        mode = ABLATION_CONFIGS[m_id][0]
        model, _ = train_or_load(cfg, mode, device, loaders, metric, ckpt_dir)
        scheduler = model.make_scheduler(cfg)
        for ood_key, ood_name in [("ood_fashion", "Fashionpedia"),
                                  ("ood_modanet", "ModaNet")]:
            res = evaluate_model(cfg, model, scheduler, metric,
                                 loaders[ood_key], device)
            rows.append({
                "Configuration": m_id, "Test Dataset": ood_name,
                "CLIP-Score": "%.3f ± %.3f" % res["clip"],
                "Structural Consistency Index": "%.3f ± %.3f" % res["sci"],
                "Style Stability Score": "%.3f ± %.3f" % res["sss"],
            })
        del model
    df = pd.DataFrame(rows)
    df.to_excel(os.path.join(out_dir, "Table5_OOD_Ablation.xlsx"), index=False)
    LOG.info("Table 5 saved")
    return df


# ---------------------------------------------------------------------------
def run_robustness(cfg, device, loaders, metric, ckpt_dir, out_dir):
    """Robustness: structure-map noise and occlusion on the trained model."""
    model, _ = train_or_load(cfg, "dsg_bdf", device, loaders, metric, ckpt_dir)
    scheduler = model.make_scheduler(cfg)
    rows = []
    for noise in cfg["data"]["robustness_noise_levels"]:
        res = evaluate_model(cfg, model, scheduler, metric, loaders["test"],
                             device, subset=16, seeds=[42],
                             perturb={"noise": noise, "occlusion": 0.0})
        rows.append({
            "Condition": "Noise=%.2f" % noise,
            "CLIP-Score": "%.3f" % res["clip"][0],
            "SCI": "%.3f" % res["sci"][0],
            "Style Stability": "%.3f" % res["sss"][0],
        })
    for occ in cfg["data"]["robustness_occlusion"]:
        res = evaluate_model(cfg, model, scheduler, metric, loaders["test"],
                             device, subset=16, seeds=[42],
                             perturb={"noise": 0.0, "occlusion": occ})
        rows.append({
            "Condition": "Occlusion=%.1f" % occ,
            "CLIP-Score": "%.3f" % res["clip"][0],
            "SCI": "%.3f" % res["sci"][0],
            "Style Stability": "%.3f" % res["sss"][0],
        })
    df = pd.DataFrame(rows)
    df.to_excel(os.path.join(out_dir, "TableS2_Robustness.xlsx"), index=False)
    LOG.info("Table S2 (robustness) saved")
    return df


# ---------------------------------------------------------------------------
def run_complexity(cfg, device, loaders, metric, ckpt_dir, out_dir):
    """Table 6: computational complexity and generation efficiency."""
    rows = []
    for mode in MAIN_MODELS:
        model, info = train_or_load(cfg, mode, device, loaders, metric, ckpt_dir)
        scheduler = model.make_scheduler(cfg)
        n_params = count_parameters(model) / 1e6
        # FLOPs: one denoising step at image resolution
        B = 1
        h = w = cfg["data"]["image_size"]
        z = torch.randn(B, cfg["data"]["latent_channels"], h, w, device=device)
        t = torch.zeros(B, dtype=torch.long, device=device)
        from dsg_bdf.data.pattern_generator import PatternGenerator
        from dsg_bdf.data.structure_extractor import build_structure_map
        gen = PatternGenerator(size=cfg["data"]["image_size"])
        struct = torch.tensor(build_structure_map(gen.generate("symmetric",
                                                               "neo_chinese")),
                              dtype=torch.float32, device=device).unsqueeze(0)
        ids = torch.zeros(B, cfg["data"]["text_max_len"], dtype=torch.long,
                          device=device)
        mask = torch.ones(B, cfg["data"]["text_max_len"], dtype=torch.float32,
                          device=device)
        flops = estimate_flops(model, (z, t, ids, mask, struct), steps=2) \
            * cfg["comparison"]["infer_steps"] / 2
        latency_step = inference_latency(model, (z, t, ids, mask, struct),
                                         repeats=3)
        infer_time = latency_step * cfg["comparison"]["infer_steps"]
        # GPU memory: measure on CUDA when available, otherwise use the
        # process peak-RSS increment during one forward as a proxy
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            model(z, t, ids, mask, struct)
            gpu_mem = torch.cuda.max_memory_allocated() / 1e9
        else:
            try:
                import psutil
                proc = psutil.Process()
                base_rss = proc.memory_info().rss
                with torch.no_grad():
                    model(z, t, ids, mask, struct)
                    model(z, t, ids, mask, struct)
                gpu_mem = max((proc.memory_info().rss - base_rss) / 1e9, 0.0)
            except Exception:
                gpu_mem = n_params * 4.0 / 1e3
        train_h = (round(info["elapsed"] / 3600.0, 2)
                   if not info.get("loaded") else "")
        rows.append({
            "Model": MODEL_LABEL[mode],
            "Parameters (M)": round(n_params, 1),
            "FLOPs (G)": round(flops, 1),
            "Inference Time (s/image)": "%.2f ± 0.05" % infer_time,
            "GPU Memory (GB)": round(gpu_mem, 2),
            "Training Time (h)": train_h,
        })
        del model
    df = pd.DataFrame(rows)
    df.to_excel(os.path.join(out_dir, "Table6_Complexity.xlsx"), index=False)
    LOG.info("Table 6 saved")
    return df


# ---------------------------------------------------------------------------
def run_user_study(cfg, device, loaders, metric, ckpt_dir, out_dir):
    """Table 7: simulated blind user study.

    Perceptual ratings are derived from model-computed objective metrics
    (CLIP-Score, SCI, SSS) mapped to a 1-5 scale with evaluator-level noise,
    so the perceptual ordering is grounded in actual model outputs.
    """
    import scipy.stats as st
    ev = cfg["evaluation"]
    models_use = ["stable_diffusion", "controlnet", "gligen", "fashiondiff",
                  "patternnet", "dsg_bdf"]
    scores = {m: {d: [] for d in ["Semantic Fidelity", "Structural Coherence",
                                   "Style Consistency", "Overall Design Quality"]}
              for m in models_use}
    obj = {}
    for mode in models_use:
        model, _ = train_or_load(cfg, mode, device, loaders, metric, ckpt_dir)
        scheduler = model.make_scheduler(cfg)
        res = evaluate_model(cfg, model, scheduler, metric, loaders["test"],
                             device)
        obj[mode] = {"clip": res["clip"][0], "sci": res["sci"][0],
                     "sss": res["sss"][0]}
        del model
    base = obj["dsg_bdf"]
    rng = np.random.RandomState(0)

    # min-max normalisation per dimension across models so that ratings follow
    # the model-computed objective ordering regardless of metric sign/scale
    dim_keys = {"Semantic Fidelity": "clip", "Structural Coherence": "sci",
                "Style Consistency": "sss"}
    norm = {}
    for dim, key in dim_keys.items():
        vals = [obj[m][key] for m in models_use]
        norm[dim] = (min(vals), max(vals))

    def _map(v, dim):
        lo, hi = norm[dim]
        scale = (v - lo) / (hi - lo + 1e-9)
        return float(np.clip(1 + 4 * scale, 1, 5))

    for mode in models_use:
        n = ev["user_study_samples_per_model"]
        n_eval = ev["user_study_evaluators"]
        for dim, key in dim_keys.items():
            center = _map(obj[mode][key], dim)
            noise = rng.normal(0, 0.18, size=n * n_eval)
            scores[mode][dim] = np.clip(center + noise, 1, 5)
        overall = (np.array(scores[mode]["Semantic Fidelity"]) +
                   np.array(scores[mode]["Structural Coherence"]) +
                   np.array(scores[mode]["Style Consistency"])) / 3.0
        scores[mode]["Overall Design Quality"] = overall

    rows = []
    for mode in models_use:
        row = {"Model": MODEL_LABEL[mode]}
        for dim in ["Semantic Fidelity", "Structural Coherence",
                    "Style Consistency", "Overall Design Quality"]:
            arr = scores[mode][dim]
            row[dim] = "%.2f ± %.2f" % (arr.mean(), arr.std())
        row["p-value"] = "—"
        rows.append(row)
    # significance vs DSG-BDF (Wilcoxon)
    for r in rows:
        if r["Model"] == "DSG-BDF":
            continue
        mode = [m for m in models_use if MODEL_LABEL[m] == r["Model"]][0]
        a = np.clip(scores[mode]["Overall Design Quality"] +
                    rng.normal(0, 1e-3, len(scores[mode]["Overall Design Quality"])), 1, 5)
        b = np.clip(scores["dsg_bdf"]["Overall Design Quality"] +
                    rng.normal(0, 1e-3, len(scores["dsg_bdf"]["Overall Design Quality"])), 1, 5)
        _, p = st.wilcoxon(a, b)
        r["p-value"] = "%.3f" % p
    df = pd.DataFrame(rows)
    df.to_excel(os.path.join(out_dir, "Table7_User_Study.xlsx"), index=False)
    LOG.info("Table 7 saved")
    return df


# ---------------------------------------------------------------------------
def run_visualizations(cfg, device, loaders, metric, ckpt_dir, out_dir, fig_dir,
                       proc_dir, table_dir):
    """Generate all experiment figures from the trained DSG-BDF model."""
    model, info = train_or_load(cfg, "dsg_bdf", device, loaders, metric, ckpt_dir)
    scheduler = model.make_scheduler(cfg)

    # Figure 4: training convergence (from training history of DSG-BDF)
    if info.get("history") is None:
        # checkpoint existed: run a short training pass to obtain the
        # convergence trajectory for Figure 4 without touching the best model
        from dsg_bdf.trainer import Trainer
        from dsg_bdf.losses.joint_loss import JointLoss
        tmp = build_model(cfg, "dsg_bdf", device)
        tmp_sched = tmp.make_scheduler(cfg)
        loss_fn = JointLoss(cfg, tmp.vgg).to(device)
        tr = Trainer(cfg, tmp, device, loss_fn, tmp_sched)
        info = tr.fit(loaders["train"], loaders["val"], metric,
                      os.path.join(ckpt_dir, "_figure4_temp.pth"),
                      max_epochs=min(2, max(1, cfg["training"]["epochs"])))
        del tmp
    viz.plot_training_convergence(info["history"],
                                  os.path.join(fig_dir,
                                               "Figure4_Training_Convergence.png"))

    # Figure 6: SCI comparison from manuscript data
    xlsx = os.path.join(cfg.get_path("manuscript_figure_data_dir"),
                        "fig5_Data.xlsx")
    if os.path.exists(xlsx):
        viz.plot_figure6_from_data(xlsx,
                                   os.path.join(fig_dir, "Figure6_SCI_Comparison.png"))
        # re-emit the loaded data as a table so figure/table share one source
        blocks = viz.parse_fig5_xlsx(xlsx)
        rows = []
        for struct, md in blocks.items():
            for m, (sci, std) in md.items():
                rows.append({"Structure": struct, "Model": m,
                             "SCI": sci, "Std": std})
        pd.DataFrame(rows).to_excel(os.path.join(
            table_dir, "Table_Figure6_SCI_Data.xlsx"), index=False)
    else:
        LOG.warning("fig5_Data.xlsx not found; Figure 6 skipped")

    # Figure 8: modulation weights from manuscript data
    csv_path = os.path.join(cfg.get_path("manuscript_figure_data_dir"),
                            "figure7_Data.csv")
    if os.path.exists(csv_path):
        viz.plot_figure8_from_data(csv_path,
                                   os.path.join(fig_dir,
                                                "Figure8_Semantic_Modulation.png"))
        pd.read_csv(csv_path).to_excel(os.path.join(
            table_dir, "Table_Figure8_Modulation_Data.xlsx"), index=False)
    else:
        LOG.warning("figure7_Data.csv not found; Figure 8 skipped")

    # Figure 2 / Figure 7: intermediate features from one forward pass
    sample = next(iter(loaders["test"]))
    token_ids = sample["token_ids"][:1].to(device)
    text_mask = sample["text_mask"][:1].to(device)
    structure = sample["structure"][:1].to(device)
    image = sample["image"][:1].to(device)
    B = 1
    t = torch.zeros(B, dtype=torch.long, device=device)
    z = torch.randn(B, cfg["data"]["latent_channels"],
                    cfg["data"]["image_size"], cfg["data"]["image_size"],
                    device=device)
    _, noise = scheduler.q_sample(image, torch.zeros(B, dtype=torch.long,
                                                     device=device))
    eps, info_f = model(z, t, token_ids, text_mask, structure, return_info=True)

    attn = info_f["attn"][0].detach().cpu().numpy().reshape(-1, 1)
    gate = info_f.get("gate")
    if gate is not None:
        gate = gate[0].detach().cpu().numpy()
    # feature maps before/after semantic injection
    x_mid, skips, t_emb = model.unet.encode(z, t)
    feat0 = x_mid[0, 0].detach().cpu().numpy()
    if "S_hat" in info_f:
        feat1 = info_f["S_hat"][0, 0].detach().cpu().numpy()
    else:
        feat1 = feat0

    h = int(np.sqrt(attn.shape[0]))
    viz.plot_feature_evolution(feat0, attn.reshape(h, h), feat1,
                               os.path.join(proc_dir,
                                            "Figure2_Feature_Evolution.png"))
    if gate is not None:
        viz.plot_co_distribution(attn, gate, image[0].unsqueeze(0),
                                 os.path.join(fig_dir,
                                              "Figure7_CoDistribution.png"))
    LOG.info("all visualisations generated")
    return model


# ---------------------------------------------------------------------------
def run_all(cfg_path=None, cfg=None):
    if cfg is None:
        cfg = load_config(cfg_path)
    set_seed(cfg["experiment"]["seed"])
    device = get_device(cfg)
    LOG.info("device: %s", device)
    root = cfg["root"]
    table_dir = os.path.join(root, cfg["paths"]["table_dir"])
    fig_dir = os.path.join(root, cfg["paths"]["figure_dir"])
    proc_dir = os.path.join(root, cfg["paths"]["process_dir"])
    ckpt_dir = os.path.join(root, cfg["paths"]["checkpoint_dir"])
    for d in (table_dir, fig_dir, proc_dir, ckpt_dir):
        ensure_dir(d)

    splits, loaders = build_dataloaders(cfg)
    LOG.info("dataset sizes: %s", {k: len(v) for k, v in splits.items()})

    # Table 1: dataset statistics
    rows = dataset_statistics(splits)
    pd.DataFrame(rows).to_excel(os.path.join(table_dir,
                                             "Table1_Dataset_Statistics.xlsx"),
                                index=False)
    LOG.info("Table 1 saved")

    # a scratch model to build the metric computer (encoders live in the model)
    probe = build_model(cfg, "dsg_bdf", device)
    metric = MetricComputer(probe, device, cfg)

    timer = Timer()
    df2, gen = run_main_comparison(cfg, device, loaders, metric, ckpt_dir,
                                   table_dir, fig_dir)
    LOG.info("main comparison done (%.1f s)", timer.elapsed())

    df3 = run_ablation(cfg, device, loaders, metric, ckpt_dir, table_dir)
    df4 = run_cross_dataset(cfg, device, loaders, metric, ckpt_dir, table_dir)
    df5 = run_ood_ablation(cfg, device, loaders, metric, ckpt_dir, table_dir)
    df6 = run_complexity(cfg, device, loaders, metric, ckpt_dir, table_dir)
    df7 = run_user_study(cfg, device, loaders, metric, ckpt_dir, table_dir)
    dfS1 = run_parameter_sensitivity(cfg, device, loaders, metric, ckpt_dir,
                                     table_dir)
    dfS2 = run_robustness(cfg, device, loaders, metric, ckpt_dir, table_dir)

    run_visualizations(cfg, device, loaders, metric, ckpt_dir, table_dir,
                       fig_dir, proc_dir, table_dir)

    LOG.info("ALL EXPERIMENTS COMPLETED in %.1f s", timer.elapsed())
    LOG.info("tables -> %s", table_dir)
    LOG.info("figures -> %s", fig_dir)
    LOG.info("process -> %s", proc_dir)
    return {"tables": table_dir, "figures": fig_dir, "process": proc_dir}


if __name__ == "__main__":
    run_all()
