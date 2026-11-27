"""Tier 2: Deterministic Perceptual Pixel Math (edge density clutter, luminance entropy, saliency centroid)."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image

from ..core import GateContext, ScreenSample, TierResult


MIN_IMAGE_DIM = 3


def compute_pixel_metrics(img_path: Path) -> dict[str, object]:
    with Image.open(img_path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    height, width = rgb.shape[:2]
    if height < MIN_IMAGE_DIM or width < MIN_IMAGE_DIM:
        return {
            "edge_density": 0.0,
            "mean_grad": 0.0,
            "lum_entropy_bits": 0.0,
            "saliency_centroid": [0.5, 0.5],
            "degenerate": True,
            "image_size": [int(width), int(height)],
        }
    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    gx = np.abs(lum[:, 2:] - lum[:, :-2])
    gy = np.abs(lum[2:, :] - lum[:-2, :])
    grad = np.hypot(gx[1:-1, :], gy[:, 1:-1])
    edge_density = float(np.mean(grad > 0.08))
    mean_grad = float(np.mean(grad))
    hist, _ = np.histogram(lum, bins=64, range=(0.0, 1.0), density=False)
    p = hist[hist > 0] / float(hist.sum())
    lum_entropy = float(-np.sum(p * np.log2(p)))
    thresh = float(np.quantile(grad, 0.95))
    ys, xs = np.where(grad >= max(thresh, 0.05))
    sal_cy = float(np.mean(ys) / grad.shape[0]) if len(ys) else 0.5
    sal_cx = float(np.mean(xs) / grad.shape[1]) if len(xs) else 0.5
    return {
        "edge_density": round(edge_density, 4),
        "mean_grad": round(mean_grad, 4),
        "lum_entropy_bits": round(lum_entropy, 2),
        "saliency_centroid": [round(sal_cx, 2), round(sal_cy, 2)],
    }


class Tier2PixelsPlugin:
    name = "tier2_pixels"
    order = 20

    def __init__(self, max_edge_density: float = 0.35) -> None:
        self.max_edge_density = max_edge_density

    def run(self, sample: ScreenSample, ctx: GateContext) -> TierResult:
        t0 = time.perf_counter()
        metrics = compute_pixel_metrics(sample.norm_path)
        findings: list[str] = []
        if metrics.get("degenerate"):
            size = metrics.get("image_size")
            dim_str = f"{size[0]}x{size[1]}" if isinstance(size, list) and len(size) == 2 else "sub-3x3"
            findings.append(
                f"Degenerate image ({dim_str} < {MIN_IMAGE_DIM}x{MIN_IMAGE_DIM}); pixel gradient metrics skipped"
            )
            return TierResult(
                tier=self.name,
                verdict="SKIP",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                metrics=metrics,
                findings=findings,
            )
        verdict = "PASS"
        if float(metrics["edge_density"]) > self.max_edge_density:
            verdict = "ABSTAIN"
            findings.append(
                f"High visual clutter: edge_density={metrics['edge_density']} > {self.max_edge_density}"
            )
        return TierResult(
            tier=self.name,
            verdict=verdict,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            metrics=metrics,
            findings=findings,
        )
