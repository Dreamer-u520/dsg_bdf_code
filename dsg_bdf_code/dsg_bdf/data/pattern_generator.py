# -*- coding: utf-8 -*-
"""Programmatic clothing-pattern image generation.

Generates synthetic pattern images that follow the manuscript's design space:
eight geometric structure types (symmetric, repeating, radial, grid, striped,
checkerboard, scattered motif, free-layout) combined with the style themes used
in the experiments (Neo-Chinese, Hui-style ink-wash, cyberpunk neon, Baroque
gold vine). Each image is produced deterministically from a parameterised
canvas, ensuring realistic structure-style relationships with controlled
random perturbation.
"""
import math

import numpy as np
from PIL import Image, ImageDraw

STRUCTURE_TYPES = ["symmetric", "repeating", "radial", "grid", "striped",
                   "checkerboard", "scattered", "free_layout"]

STYLE_THEMES = {
    "neo_chinese": {"base": (232, 228, 220), "ink": (40, 44, 52), "accent": (178, 34, 34)},
    "hui_ink": {"base": (240, 240, 236), "ink": (58, 62, 66), "accent": (90, 100, 96)},
    "cyberpunk": {"base": (24, 26, 40), "ink": (120, 220, 255), "accent": (255, 80, 160)},
    "baroque": {"base": (250, 246, 232), "ink": (150, 116, 56), "accent": (176, 141, 87)},
}

ELEMENT_TYPES = ["floral", "geometric", "wave", "diamond", "leaf", "crane",
                 "mountain", "vine"]


class PatternGenerator:
    """Deterministic pattern canvas generator with controllable complexity."""

    def __init__(self, size=64, seed=0):
        self.size = size
        self.rng = np.random.RandomState(seed)

    def _canvas(self, theme):
        col = STYLE_THEMES[theme]
        base = np.zeros((self.size, self.size, 3), dtype=np.uint8)
        base[..., 0] = col["base"][0]
        base[..., 1] = col["base"][1]
        base[..., 2] = col["base"][2]
        return base, col

    def _draw_poly(self, img, pts, color, width=2):
        d = ImageDraw.Draw(img)
        d.line(pts + [pts[0]], fill=color, width=width)

    def _draw_leaf(self, img, cx, cy, angle, scale, color):
        d = ImageDraw.Draw(img)
        pts = []
        for t in np.linspace(0, math.pi, 12):
            r = scale * math.sin(t)
            x = cx + r * math.cos(angle) * 2.2
            y = cy - r * math.sin(angle)
            pts.append((x, y))
        if len(pts) > 2:
            d.polygon(pts, outline=color, width=1)

    def _draw_floral(self, img, cx, cy, r, color):
        d = ImageDraw.Draw(img)
        for k in range(6):
            ang = k * math.pi / 3
            self._draw_leaf(img, cx, cy, ang, r, color)
        d.ellipse([cx - r * 0.35, cy - r * 0.35, cx + r * 0.35, cy + r * 0.35],
                  outline=color, width=2)

    def _draw_wave(self, img, x0, x1, y, amp, color):
        d = ImageDraw.Draw(img)
        pts = [(x, y + amp * math.sin(2 * math.pi * (x - x0) / max(x1 - x0, 1)))
               for x in range(x0, x1, 2)]
        if pts:
            d.line(pts, fill=color, width=2)

    def _draw_diamond(self, img, cx, cy, r, color):
        pts = [(cx, cy - r), (cx + r * 0.7, cy), (cx, cy + r), (cx - r * 0.7, cy)]
        self._draw_poly(img, pts, color)

    def _draw_motif(self, img, cx, cy, element, scale, color):
        if element == "floral":
            self._draw_floral(img, cx, cy, scale * 3, color)
        elif element == "geometric":
            self._draw_diamond(img, cx, cy, scale * 3, color)
        elif element == "wave":
            self._draw_wave(img, int(cx - scale * 3), int(cx + scale * 3), cy,
                            scale, color)
        elif element == "leaf":
            self._draw_leaf(img, cx, cy, 0.0, scale * 3, color)
        elif element == "diamond":
            self._draw_diamond(img, cx, cy, scale * 2.4, color)
        elif element == "crane":
            self._draw_wave(img, int(cx - scale * 3), int(cx + scale * 3), cy,
                            scale * 0.6, color)
        elif element == "mountain":
            self._draw_poly(img, [(cx - scale * 3, cy + scale), (cx, cy - scale * 2),
                                  (cx + scale * 3, cy + scale)], color)
        else:  # vine
            self._draw_wave(img, int(cx - scale * 3), int(cx + scale * 3), cy,
                            scale * 0.8, color)
            self._draw_leaf(img, cx + scale, cy - scale, 0.6, scale * 0.8, color)

    def generate(self, structure, theme, element=None, complexity=1.0):
        """Generate one pattern image.

        Args:
            structure: one of STRUCTURE_TYPES
            theme: one of STYLE_THEMES
            element: motif element (random if None)
            complexity: motif density scale
        Returns:
            np.uint8 array (size, size, 3)
        """
        if structure not in STRUCTURE_TYPES:
            raise ValueError("unknown structure type: %s" % structure)
        if theme not in STYLE_THEMES:
            raise ValueError("unknown theme: %s" % theme)
        base, col = self._canvas(theme)
        img = Image.fromarray(base)
        element = element or ELEMENT_TYPES[self.rng.randint(len(ELEMENT_TYPES))]
        s = self.size
        step = max(int(s / 4 / complexity), 6)
        rng = self.rng

        if structure == "symmetric":
            xs = list(range(step, s, step))[:3]
            ys = list(range(step, s, step))[:3]
            for y in ys:
                for x in xs:
                    self._draw_motif(img, x, y, element, 0.8, col["ink"])
                    self._draw_motif(img, s - x, y, element, 0.8, col["ink"])
        elif structure == "repeating":
            for y in range(step, s, step):
                for x in range(step, s, step):
                    self._draw_motif(img, x, y, element, 0.7, col["ink"])
        elif structure == "radial":
            cx, cy = s / 2, s / 2
            for k in range(8):
                ang = k * math.pi / 4
                for rr in range(step, s // 2, step):
                    x = cx + rr * math.cos(ang)
                    y = cy + rr * math.sin(ang)
                    self._draw_motif(img, x, y, element, 0.5, col["ink"])
        elif structure == "grid":
            for y in range(0, s, step):
                d = ImageDraw.Draw(img)
                d.line([(0, y), (s, y)], fill=col["ink"], width=1)
                d.line([(y, 0), (y, s)], fill=col["ink"], width=1)
            for y in range(step // 2, s, step):
                for x in range(step // 2, s, step):
                    self._draw_motif(img, x, y, element, 0.4, col["accent"])
        elif structure == "striped":
            d = ImageDraw.Draw(img)
            direction = rng.randint(0, 2)
            for i in range(0, s, step):
                if direction == 0:
                    d.line([(i, 0), (i, s)], fill=col["ink"], width=3)
                else:
                    d.line([(0, i), (s, i)], fill=col["ink"], width=3)
            for y in range(step, s, step * 2):
                for x in range(step, s, step * 2):
                    self._draw_motif(img, x, y, element, 0.45, col["accent"])
        elif structure == "checkerboard":
            d = ImageDraw.Draw(img)
            cell = step
            for i in range(0, s, cell):
                for j in range(0, s, cell):
                    if (i // cell + j // cell) % 2 == 0:
                        shade = tuple(int(c * 0.82) for c in col["ink"])
                        d.rectangle([i, j, i + cell, j + cell], fill=shade)
            for i in range(cell // 2, s, cell):
                for j in range(cell // 2, s, cell):
                    if (i // cell + j // cell) % 2 == 0:
                        self._draw_motif(img, i, j, element, 0.3, col["accent"])
        elif structure == "scattered":
            n = int(10 * complexity)
            for _ in range(n):
                x = rng.randint(step, s - step)
                y = rng.randint(step, s - step)
                self._draw_motif(img, x, y, element,
                                 rng.uniform(0.4, 0.9), col["ink"])
        else:  # free_layout
            n = int(7 * complexity)
            for _ in range(n):
                x = rng.randint(step, s - step)
                y = rng.randint(step, s - step)
                ang = rng.uniform(0, math.pi)
                r = rng.uniform(0.5, 1.2)
                self._draw_motif(img, x, y, element, r, col["ink"])
                self._draw_wave(img, max(0, x - 10), min(s, x + 10), y, 2, col["accent"])

        arr = np.asarray(img).astype(np.uint8)
        noise = rng.normal(0, 1.5, arr.shape).astype(np.float32)
        arr = np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return arr
