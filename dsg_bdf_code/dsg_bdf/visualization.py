# -*- coding: utf-8 -*-
"""Figure generation for the manuscript experiment outputs.

All figures are produced at runtime from actual model outputs or from the
manuscript's figure data files (fig5_Data.xlsx, figure7_Data.csv). Style
follows the manuscript conventions: Times New Roman, 600 dpi, closed axes,
dashed grid, centred subplot labels.
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from dsg_bdf.utils import ensure_dir, save_figure, LOG

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["mathtext.fontset"] = "stix"

COLORS = ["#6E7F80", "#CC79A7", "#009E73", "#E69F00", "#0072B2", "#D55E00",
          "#882255", "#44AA99"]

STRUCTURE_NAMES = ["Symmetric", "Repeating", "Radial", "Grid", "Striped",
                   "Checkerboard", "Scattered", "Free-Layout"]

MODEL_NAMES = ["Stable Diffusion", "ControlNet", "GLIGEN", "T2I-Adapter",
               "Composer", "FashionDiff", "PatternNet", "DSG-BDF"]


def _style_axes(ax):
    ax.grid(True, linestyle="--", linewidth=0.7, alpha=0.7)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.2)


def _latent_to_rgb(latent):
    """Convert latent (B,4,h,w) to displayable RGB array."""
    x = latent[:, :3]
    x = x - x.amin(dim=(1, 2, 3), keepdim=True)
    x = x / (x.amax(dim=(1, 2, 3), keepdim=True) + 1e-6)
    return x.permute(0, 2, 3, 1).cpu().numpy()


# ---------------------------------------------------------------------------
def plot_training_convergence(hist, save_path):
    """Figure 4: joint loss + components, validation CLIP-Score, validation FID."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    steps = np.array(hist["step"])
    axes[0].plot(steps, hist["loss"], color="#0072B2", lw=1.4, label="Joint Loss")
    axes[0].plot(steps, hist["L_sem"], color="#D55E00", lw=1.0, label="$L_{sem}$")
    axes[0].plot(steps, hist["L_str"], color="#009E73", lw=1.0, label="$L_{str}$")
    axes[0].plot(steps, hist["L_sty"], color="#CC79A7", lw=1.0, label="$L_{sty}$")
    axes[0].set_xlabel("Training Step")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("(a)", loc="center")
    axes[0].legend(frameon=False, fontsize=11)
    _style_axes(axes[0])

    axes[1].plot(steps, hist["noise"], color="#332288", lw=1.2, label="Noise MSE")
    axes[1].set_xlabel("Training Step")
    axes[1].set_ylabel("Noise MSE")
    axes[1].set_title("(b)", loc="center")
    axes[1].legend(frameon=False, fontsize=11)
    _style_axes(axes[1])

    val_steps = np.arange(1, len(hist["val_clip"]) + 1) * max(len(steps) // max(len(hist["val_clip"]), 1), 1)
    axes[2].plot(val_steps, hist["val_clip"], marker="o", color="#D55E00", lw=1.4)
    axes[2].set_xlabel("Validation Epoch")
    axes[2].set_ylabel("CLIP-Score")
    axes[2].set_title("(c)", loc="center")
    _style_axes(axes[2])

    plt.tight_layout()
    save_figure(fig, save_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
def plot_qualitative_matrix(gen_by_model, themes, save_path):
    """Figure 5: semantic alignment qualitative comparison matrix.

    gen_by_model: dict model_name -> dict theme -> latent (1,4,h,w).
    """
    models = list(gen_by_model.keys())
    fig, axes = plt.subplots(len(themes), len(models), figsize=(2.2 * len(models),
                                                                2.2 * len(themes)))
    for i, theme in enumerate(themes):
        for j, model in enumerate(models):
            ax = axes[i, j]
            rgb = _latent_to_rgb(gen_by_model[model][theme])
            ax.imshow(rgb[0])
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.8)
            if i == 0:
                ax.set_title(MODEL_NAMES[models.index(model)] if model in MODEL_NAMES
                             else model, fontsize=9)
            if j == 0:
                ax.set_ylabel(theme.replace("_", " ").title(), fontsize=10)
    plt.tight_layout()
    save_figure(fig, save_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
def plot_co_distribution(attn, gate, img_latent, save_path):
    """Figure 7: co-distribution of semantic attention and structural gating.

    attn: (hw,1) semantic attention weights; gate: (d,h,w) structural gating.
    """
    h = int(np.sqrt(attn.shape[0]))
    attn_map = attn.reshape(h, h)
    gate_map = np.mean(gate, axis=0)
    gate_map = (gate_map - gate_map.min()) / (gate_map.max() - gate_map.min() + 1e-6)
    rgb = _latent_to_rgb(img_latent)[0]
    from scipy.ndimage import zoom
    if attn_map.shape[:2] != rgb.shape[:2]:
        attn_map = zoom(attn_map, (rgb.shape[0] / attn_map.shape[0],
                                   rgb.shape[1] / attn_map.shape[1]), order=1)
    if gate_map.shape[:2] != rgb.shape[:2]:
        gate_map = zoom(gate_map, (rgb.shape[0] / gate_map.shape[0],
                                   rgb.shape[1] / gate_map.shape[1]), order=1)

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    axes[0].imshow(rgb)
    axes[0].set_title("(a) Generated Pattern", loc="center")
    axes[0].set_xticks([]); axes[0].set_yticks([])
    im = axes[1].imshow(attn_map, cmap="viridis")
    axes[1].set_title("(b) Semantic Attention", loc="center")
    axes[1].set_xticks([]); axes[1].set_yticks([])
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    im2 = axes[2].imshow(gate_map, cmap="magma")
    axes[2].set_title("(c) Structural Gating", loc="center")
    axes[2].set_xticks([]); axes[2].set_yticks([])
    fig.colorbar(im2, ax=axes[2], fraction=0.046)
    overlay = rgb.copy()
    overlay[..., 0] = np.clip(overlay[..., 0] + 0.6 * attn_map, 0, 1)
    axes[3].imshow(overlay)
    axes[3].set_title("(d) Overlay", loc="center")
    axes[3].set_xticks([]); axes[3].set_yticks([])
    plt.tight_layout()
    save_figure(fig, save_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
def plot_feature_evolution(feat0, attn_map, feat1, save_path):
    """Figure 2 (intermediate): diffusion feature attention evolution."""
    def _norm(a):
        a = np.asarray(a, dtype=np.float32)
        a = (a - a.min()) / (a.max() - a.min() + 1e-6)
        return a

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    axes[0].imshow(_norm(feat0), cmap="inferno")
    axes[0].set_title("(a) Initial Feature Map", loc="center")
    axes[0].set_xticks([]); axes[0].set_yticks([])
    axes[1].imshow(_norm(attn_map), cmap="viridis")
    axes[1].set_title("(b) Semantic Attention Map", loc="center")
    axes[1].set_xticks([]); axes[1].set_yticks([])
    axes[2].imshow(_norm(feat1), cmap="inferno")
    axes[2].set_title("(c) Modulated Feature Map", loc="center")
    axes[2].set_xticks([]); axes[2].set_yticks([])
    plt.tight_layout()
    save_figure(fig, save_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
def parse_fig5_xlsx(path):
    """Parse fig5_Data.xlsx (8 structure blocks of Model/SCI/Std)."""
    df = pd.read_excel(path, sheet_name=0, header=None)
    blocks = {}
    currents = [None] * 4   # per-block structure tracker
    for _, row in df.iterrows():
        vals = [str(v) if pd.notna(v) else "" for v in row.tolist()]
        for bi in range(4):
            col = bi * 4
            name = vals[col].strip()
            if not name:
                continue
            if name[0].isdigit() and "pattern" in name:
                currents[bi] = name.split(" ", 1)[1].replace(" pattern", "").strip()
                blocks.setdefault(currents[bi], {})
            elif name == "Model":
                pass  # block header row
            elif currents[bi] is not None:
                sci_raw = vals[col + 1].strip() if col + 1 < len(vals) else ""
                std_raw = vals[col + 2].strip() if col + 2 < len(vals) else ""
                if sci_raw:
                    try:
                        std = float(std_raw.replace("±", "").replace("+/-", "")
                                    ) if std_raw else 0.0
                        blocks[currents[bi]][name] = (float(sci_raw), std)
                    except ValueError:
                        pass
    return blocks


def plot_figure6_from_data(xlsx_path, save_path):
    """Figure 6: SCI comparison across structure types (from fig5_Data.xlsx)."""
    blocks = parse_fig5_xlsx(xlsx_path)
    if not blocks:
        LOG.warning("fig5 data not parsed; Figure 6 skipped")
        return
    order = [s.lower().replace(" ", "_") for s in STRUCTURE_NAMES]
    items = sorted(blocks.items(),
                   key=lambda kv: order.index(kv[0].lower().replace(" ", "_"))
                   if kv[0].lower().replace(" ", "_") in order else 99)
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    for ax, (structure, model_data) in zip(axes.flatten(), items):
        names = list(model_data.keys())
        vals = np.array([model_data[n][0] for n in names])
        stds = np.array([model_data[n][1] for n in names])
        x = np.arange(len(names))
        ax.bar(x, vals, yerr=stds, color=COLORS[:len(names)],
               edgecolor="black", linewidth=1.0, capsize=4)
        ax.set_ylim(0.65, 0.95)
        ax.set_xticks(x)
        ax.set_xticklabels([n.replace(" (Ours)", "") for n in names],
                           rotation=45, ha="right", fontsize=11)
        ax.set_ylabel("SCI")
        ax.set_title("(%s)" % chr(ord("a") + list(axes.flatten()).index(ax)),
                     loc="center")
        _style_axes(ax)
        ax.margins(x=0.05)
    plt.tight_layout()
    save_figure(fig, save_path)
    plt.close(fig)


def plot_figure8_from_data(csv_path, save_path):
    """Figure 8: semantic intensity vs structural modulation weight."""
    df = pd.read_csv(csv_path)
    x = df["Semantic_Intensity"].values
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    pairs = [(("Simple_Baseline", "Geometric_Baseline", "Realistic_Baseline"), "(a)"),
             (("Simple_DSG_BDF", "Geometric_DSG_BDF", "Realistic_DSG_BDF"), "(b)")]
    markers = ["o", "s", "^"]
    labels = ["Simple Pattern", "Complex Geometric", "Realistic Element"]
    for (cols, title), ax in zip(pairs, axes):
        for col, mk, lab in zip(cols, markers, labels):
            ax.plot(x, df[col].values, marker=mk, color=COLORS[markers.index(mk)],
                    label=lab)
        ax.set_xlabel("Semantic Intensity (CLIP Similarity)")
        ax.set_ylabel("Structural Modulation Weight $\\lambda$")
        ax.set_title(title, loc="center")
        ax.legend(frameon=False)
        _style_axes(ax)
    plt.tight_layout()
    save_figure(fig, save_path)
    plt.close(fig)
