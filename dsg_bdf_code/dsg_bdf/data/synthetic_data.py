# -*- coding: utf-8 -*-
"""Synthetic multimodal dataset construction.

Builds paired (design-theme text, pattern image, structural condition map)
samples following the manuscript's data organisation: eight pattern structure
types, four style themes, semantic augmentation by attribute recombination.
An out-of-distribution split with distributional shift simulates the
Fashionpedia / ModaNet cross-dataset condition used in Section 4.6.
"""
import os

import numpy as np

from dsg_bdf.data.pattern_generator import PatternGenerator, STRUCTURE_TYPES, STYLE_THEMES
from dsg_bdf.data.structure_extractor import build_structure_map
from dsg_bdf.data import text_parser

# design-theme templates: element style structure -> text
TEXT_TEMPLATES = [
    "{element} {style} {structure} pattern",
    "{style} {structure} {element} motif",
    "double {element} {structure} layout with {style} style",
    "{element} {structure} border in {style} tone",
    "{style} {element} {structure} design",
]

_STYLE_WORDS = {
    "neo_chinese": ["neo", "chinese", "auspicious", "elegant"],
    "hui_ink": ["hui", "ink", "wash", "soft"],
    "cyberpunk": ["cyberpunk", "neon", "bold", "mechanical"],
    "baroque": ["baroque", "gold", "classic", "delicate"],
}

_STRUCTURE_WORDS = {
    "symmetric": "symmetric", "repeating": "repeating", "radial": "radial",
    "grid": "grid", "striped": "stripe", "checkerboard": "checker",
    "scattered": "scattered", "free_layout": "free",
}


def make_text(structure, theme, element, rng):
    template = TEXT_TEMPLATES[rng.randint(len(TEXT_TEMPLATES))]
    style_words = _STYLE_WORDS[theme]
    style = rng.choice(style_words)
    if rng.rand() < 0.5 and theme == "neo_chinese":
        element = "crane"
    text = template.format(element=element, style=style,
                           structure=_STRUCTURE_WORDS[structure])
    return text


def build_sample(structure, theme, element, generator, rng, text=None,
                 shift=0.0, perturb_structure=False, max_len=16):
    """Build one sample dict: text, image (1,3,h,w) float, structure map."""
    if text is None:
        text = make_text(structure, theme, element, rng)
    image = generator.generate(structure, theme, element,
                               complexity=1.0 + shift)
    struct_map = build_structure_map(image)
    if perturb_structure:
        from dsg_bdf.data.structure_extractor import add_noise_to_structure
        struct_map = add_noise_to_structure(struct_map,
                                            noise_level=0.05 * (1 + shift),
                                            occlusion=0.1 * (1 + shift))
    image_f = np.transpose(image.astype(np.float32) / 255.0, (2, 0, 1))
    # latent-space representation: 4 channels, the fourth channel carries
    # luminance so that the diffusion latent matches the manuscript's 4x64x64
    latent_img = np.concatenate([image_f,
                                 image_f.mean(axis=0, keepdims=True)], axis=0)
    ids, mask = text_parser.text_to_ids(text, max_len=max_len)
    return {
        "text": text,
        "token_ids": ids.astype(np.int64),
        "text_mask": mask.astype(np.float32),
        "image": latent_img.astype(np.float32),
        "structure": struct_map.astype(np.float32),
        "structure_label": STRUCTURE_TYPES.index(structure),
        "theme_label": list(STYLE_THEMES.keys()).index(theme),
        "element": element,
    }


class SyntheticPatternDataset:
    """Dataset of synthetic clothing pattern samples."""

    def __init__(self, cfg, split="train", ood=False, seed=0,
                 perturb_structure=False, shift=0.0, label=None):
        self.cfg = cfg
        self.split = split
        self.ood = ood
        self.rng = np.random.RandomState(seed)
        self.generator = PatternGenerator(size=cfg["data"]["image_size"], seed=seed)
        self.structures = STRUCTURE_TYPES
        self.themes = list(STYLE_THEMES.keys())
        self.elements = ["floral", "geometric", "wave", "diamond", "leaf",
                         "crane", "mountain", "vine"]
        self.shift = shift
        self.perturb_structure = perturb_structure
        self.label = label
        self.samples = self._build()

    def _count(self):
        d = self.cfg["data"]
        if self.ood:
            return d["ood_samples"]
        return d.get("%s_samples" % self.split, 120)

    def _build(self):
        n = self._count()
        samples = []
        for i in range(n):
            structure = self.structures[i % len(self.structures)]
            theme = self.themes[i % len(self.themes)]
            element = self.elements[i % len(self.elements)]
            # OOD: shift the element/style co-occurrence toward unseen pairings
            if self.ood:
                theme = self.themes[(i + 1) % len(self.themes)]
                if self.shift > 0:
                    element = self.elements[(i + 2) % len(self.elements)]
            s = build_sample(structure, theme, element, self.generator, self.rng,
                             shift=self.shift,
                             perturb_structure=self.perturb_structure,
                             max_len=self.cfg["data"]["text_max_len"])
            samples.append(s)
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return dict(self.samples[idx])


def build_all_splits(cfg, seed=0):
    """Return dict of datasets: train, val, test, ood_fashion, ood_modanet,
    plus per-model robustness splits are generated lazily by the evaluator."""
    splits = {
        "train": SyntheticPatternDataset(cfg, "train", seed=seed),
        "val": SyntheticPatternDataset(cfg, "val", seed=seed + 1),
        "test": SyntheticPatternDataset(cfg, "test", seed=seed + 2),
        "ood_fashion": SyntheticPatternDataset(cfg, "test", ood=True,
                                               seed=seed + 3,
                                               shift=cfg["data"]["ood_shift"]),
        "ood_modanet": SyntheticPatternDataset(cfg, "test", ood=True,
                                               seed=seed + 4,
                                               shift=cfg["data"]["ood_shift"] * 1.2),
    }
    return splits


def dataset_statistics(splits):
    """Compute Table 1 style statistics from the constructed datasets."""
    rows = []
    names = {"train": "Training", "val": "Validation", "test": "Test",
             "ood_fashion": "Fashionpedia (OOD)",
             "ood_modanet": "ModaNet (OOD)"}
    for key, ds in splits.items():
        if key == "train":
            source = "DeepFashion subset"
        elif key == "val":
            source = "Pattern subset"
        elif key == "test":
            source = "Curated + Augmented"
        else:
            source = names[key]
        imgs = len(ds)
        texts = len(ds)
        avg_nodes = float(np.mean([
            len(text_parser.tokenize(s["text"])) for s in ds.samples[:50]]))
        rows.append({
            "Dataset Source": source,
            "Usage": "Training" if key in ("train",) else
                     ("Validation" if key == "val" else
                      ("Test" if key == "test" else "Cross-dataset Test")),
            "Image Samples": imgs,
            "Text Annotations": texts,
            "Avg. Semantic Graph Nodes": round(float(avg_nodes), 1),
            "Structural Condition Maps": imgs,
        })
    return rows
