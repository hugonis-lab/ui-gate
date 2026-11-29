"""Direct unit tests for ui_gate.tiers.tier2_pixels (zero external network or GPU required)."""
from __future__ import annotations

import math
import unittest
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np
from PIL import Image

from ui_gate.config import GateConfig
from ui_gate.core import GateContext, ScreenSample, TierRegistry, run_pipeline
from ui_gate.tiers.tier2_pixels import MIN_IMAGE_DIM, Tier2PixelsPlugin, compute_pixel_metrics


def _make_png(path: Path, noisy: bool = False) -> Path:
    rng = np.random.default_rng(42)
    if noisy:
        arr = (rng.integers(0, 2, size=(128, 128, 3)) * 255).astype(np.uint8)
    else:
        arr = np.full((128, 128, 3), 20, dtype=np.uint8)
        arr[40:88, 32:96] = [180, 200, 230]
    Image.fromarray(arr).save(path, format="PNG")
    return path


def _save_rgb(path: Path, arr: np.ndarray) -> Path:
    Image.fromarray(arr.astype(np.uint8)).save(path, format="PNG")
    return path


def _make_sample(
    norm_path: Path,
    viewport: tuple[int, int] = (128, 128),
    *,
    raw_path: Path | None = None,
    slug: str = "screen",
    label: str = "screen",
) -> ScreenSample:
    return ScreenSample(
        slug=slug,
        label=label,
        viewport=viewport,
        raw_path=raw_path if raw_path is not None else norm_path,
        norm_path=norm_path,
    )


class TestComputePixelMetrics(unittest.TestCase):
    def test_clean_vs_noisy_clutter_metrics(self) -> None:
        with TemporaryDirectory() as td:
            clean = _make_png(Path(td) / "clean.png", noisy=False)
            noisy = _make_png(Path(td) / "noisy.png", noisy=True)

            m_clean = compute_pixel_metrics(clean)
            m_noisy = compute_pixel_metrics(noisy)

            expected_keys = {"edge_density", "mean_grad", "lum_entropy_bits", "saliency_centroid"}
            self.assertEqual(set(m_clean.keys()), expected_keys)
            self.assertEqual(set(m_noisy.keys()), expected_keys)
            self.assertNotIn("degenerate", m_clean)
            self.assertNotIn("degenerate", m_noisy)

            self.assertLess(float(m_clean["edge_density"]), 0.1)
            self.assertGreater(float(m_noisy["edge_density"]), 0.5)
            self.assertLess(float(m_clean["mean_grad"]), float(m_noisy["mean_grad"]))

            for metrics in (m_clean, m_noisy):
                for key in ("edge_density", "mean_grad", "lum_entropy_bits"):
                    self.assertTrue(math.isfinite(float(metrics[key])))
                centroid = metrics["saliency_centroid"]
                self.assertIsInstance(centroid, list)
                assert isinstance(centroid, list)
                self.assertEqual(len(centroid), 2)
                for coord in centroid:
                    self.assertTrue(0.0 <= float(coord) <= 1.0)

    def test_sub_3x3_degenerate_images_short_circuit_cleanly(self) -> None:
        self.assertEqual(MIN_IMAGE_DIM, 3)
        with TemporaryDirectory() as td:
            # All images with width < 3 or height < 3 must short-circuit cleanly
            # with zeroed finite metrics (no NaN, no RuntimeWarning, no IndexError).
            sub_3x3_dims = (
                (1, 1),
                (2, 2),
                (2, 3),
                (3, 2),
                (2, 16),
                (16, 2),
                (1, 16),
                (16, 1),
            )
            for width, height in sub_3x3_dims:
                p = _save_rgb(
                    Path(td) / f"tiny_{width}x{height}.png",
                    np.full((height, width, 3), 128, dtype=np.uint8),
                )
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    metrics = compute_pixel_metrics(p)

                self.assertEqual(caught, [], f"Unexpected warnings for {width}x{height}: {caught}")
                self.assertEqual(metrics["edge_density"], 0.0)
                self.assertEqual(metrics["mean_grad"], 0.0)
                self.assertEqual(metrics["lum_entropy_bits"], 0.0)
                self.assertEqual(metrics["saliency_centroid"], [0.5, 0.5])
                self.assertIs(metrics.get("degenerate"), True)
                self.assertEqual(metrics.get("image_size"), [width, height])
                for key in ("edge_density", "mean_grad", "lum_entropy_bits"):
                    self.assertTrue(math.isfinite(float(metrics[key])), f"{key} not finite for {width}x{height}")
                centroid = metrics["saliency_centroid"]
                assert isinstance(centroid, list)
                for coord in centroid:
                    self.assertTrue(math.isfinite(float(coord)))

    def test_sub_3x3_high_contrast_2x2_still_triggers_guard(self) -> None:
        """Even a maximally contrasting 2x2 image must hit the sub-3x3 guard before gradient slicing."""
        with TemporaryDirectory() as td:
            arr = np.array(
                [
                    [[0, 0, 0], [255, 255, 255]],
                    [[255, 255, 255], [0, 0, 0]],
                ],
                dtype=np.uint8,
            )
            p = _save_rgb(Path(td) / "checker_2x2.png", arr)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                metrics = compute_pixel_metrics(p)

            self.assertEqual(caught, [])
            self.assertEqual(
                metrics,
                {
                    "edge_density": 0.0,
                    "mean_grad": 0.0,
                    "lum_entropy_bits": 0.0,
                    "saliency_centroid": [0.5, 0.5],
                    "degenerate": True,
                    "image_size": [2, 2],
                },
            )

    def test_exact_3x3_boundary_scores_normally(self) -> None:
        with TemporaryDirectory() as td:
            arr3 = np.zeros((3, 3, 3), dtype=np.uint8)
            arr3[:, 2] = 255  # strong horizontal gradient across the single interior pixel
            p3 = _save_rgb(Path(td) / "boundary_3x3.png", arr3)

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                m3 = compute_pixel_metrics(p3)

            self.assertEqual(caught, [])
            self.assertNotIn("degenerate", m3)
            self.assertEqual(m3["edge_density"], 1.0)
            self.assertEqual(m3["mean_grad"], 1.0)
            self.assertEqual(m3["lum_entropy_bits"], 0.92)
            self.assertEqual(m3["saliency_centroid"], [0.0, 0.0])

    def test_zero_variance_uniform_image_empty_saliency_slice(self) -> None:
        """Uniform zero-variance images produce an empty saliency mask and deterministic fallback centroid."""
        with TemporaryDirectory() as td:
            for label, dims, value in (
                ("black_32x32", (32, 32), 0),
                ("gray_32x32", (32, 32), 128),
                ("white_32x32", (32, 32), 255),
                ("gray_3x3", (3, 3), 64),
            ):
                height, width = dims
                p = _save_rgb(
                    Path(td) / f"flat_{label}.png",
                    np.full((height, width, 3), value, dtype=np.uint8),
                )
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    metrics = compute_pixel_metrics(p)

                self.assertEqual(caught, [], f"Unexpected warnings for {label}: {caught}")
                self.assertNotIn("degenerate", metrics)
                self.assertEqual(metrics["edge_density"], 0.0)
                self.assertEqual(metrics["mean_grad"], 0.0)
                self.assertEqual(metrics["lum_entropy_bits"], 0.0)
                self.assertEqual(metrics["saliency_centroid"], [0.5, 0.5])
                for key in ("edge_density", "mean_grad", "lum_entropy_bits"):
                    self.assertTrue(math.isfinite(float(metrics[key])))

    def test_sub_threshold_low_contrast_slice_uses_center_saliency_fallback(self) -> None:
        """Non-zero gradient below the 0.05 saliency floor still yields an empty saliency slice."""
        with TemporaryDirectory() as td:
            arr = np.full((32, 32, 3), 120, dtype=np.uint8)
            arr[:, 16:] = 125  # delta lum = 5/255 (~0.0196) < 0.05 saliency floor and < 0.08 edge threshold
            p = _save_rgb(Path(td) / "subtle_step.png", arr)

            metrics = compute_pixel_metrics(p)

            self.assertNotIn("degenerate", metrics)
            self.assertEqual(metrics["edge_density"], 0.0)
            self.assertGreater(float(metrics["mean_grad"]), 0.0)
            self.assertEqual(metrics["lum_entropy_bits"], 1.0)
            self.assertEqual(metrics["saliency_centroid"], [0.5, 0.5])

    def test_saliency_centroid_tracks_high_contrast_quadrant(self) -> None:
        with TemporaryDirectory() as td:
            tl = np.full((100, 100, 3), 16, dtype=np.uint8)
            tl[10:26, 10:26] = 240
            p_tl = _save_rgb(Path(td) / "top_left.png", tl)

            br = np.full((100, 100, 3), 16, dtype=np.uint8)
            br[74:90, 74:90] = 240
            p_br = _save_rgb(Path(td) / "bottom_right.png", br)

            c_tl = compute_pixel_metrics(p_tl)["saliency_centroid"]
            c_br = compute_pixel_metrics(p_br)["saliency_centroid"]
            assert isinstance(c_tl, list) and isinstance(c_br, list)

            self.assertLess(float(c_tl[0]), 0.35)
            self.assertLess(float(c_tl[1]), 0.35)
            self.assertGreater(float(c_br[0]), 0.65)
            self.assertGreater(float(c_br[1]), 0.65)

    def test_luminance_entropy_increases_with_tonal_spread_and_converts_modes(self) -> None:
        with TemporaryDirectory() as td:
            flat = _save_rgb(Path(td) / "flat.png", np.full((64, 64, 3), 90, dtype=np.uint8))

            half = np.zeros((64, 64, 3), dtype=np.uint8)
            half[:, 32:] = 255
            binary = _save_rgb(Path(td) / "binary.png", half)

            ramp_row = np.linspace(0, 255, 64, dtype=np.uint8)
            ramp_rgb = np.repeat(ramp_row[None, :, None], 64, axis=0).repeat(3, axis=2)
            ramp = _save_rgb(Path(td) / "ramp.png", ramp_rgb)

            m_flat = compute_pixel_metrics(flat)
            m_binary = compute_pixel_metrics(binary)
            m_ramp = compute_pixel_metrics(ramp)

            self.assertEqual(m_flat["lum_entropy_bits"], 0.0)
            self.assertEqual(m_binary["lum_entropy_bits"], 1.0)
            self.assertGreater(float(m_ramp["lum_entropy_bits"]), 5.5)

            # Non-RGB modes (RGBA, grayscale L) convert cleanly to identical metrics.
            rgba_path = Path(td) / "binary_rgba.png"
            gray_path = Path(td) / "binary_gray.png"
            with Image.open(binary) as im:
                im.convert("RGBA").save(rgba_path, format="PNG")
                im.convert("L").save(gray_path, format="PNG")
            self.assertEqual(compute_pixel_metrics(rgba_path), m_binary)
            self.assertEqual(compute_pixel_metrics(gray_path), m_binary)


class TestTier2PixelsPlugin(unittest.TestCase):
    def test_plugin_metadata_and_verdicts(self) -> None:
        plug = Tier2PixelsPlugin(max_edge_density=0.35)
        self.assertEqual(plug.name, "tier2_pixels")
        self.assertEqual(plug.order, 20)
        self.assertEqual(plug.max_edge_density, 0.35)
        self.assertEqual(Tier2PixelsPlugin().max_edge_density, 0.35)

        ctx = GateContext(config=GateConfig())
        with TemporaryDirectory() as td:
            clean = _make_png(Path(td) / "clean.png", noisy=False)
            noisy = _make_png(Path(td) / "noisy.png", noisy=True)

            res_clean = plug.run(_make_sample(clean, slug="c", label="c"), ctx)
            self.assertEqual(res_clean.tier, "tier2_pixels")
            self.assertEqual(res_clean.verdict, "PASS")
            self.assertEqual(res_clean.findings, [])
            self.assertGreaterEqual(res_clean.elapsed_ms, 0.0)

            res_noisy = plug.run(_make_sample(noisy, slug="n", label="n"), ctx)
            self.assertEqual(res_noisy.tier, "tier2_pixels")
            self.assertEqual(res_noisy.verdict, "ABSTAIN")
            self.assertEqual(len(res_noisy.findings), 1)
            self.assertIn("High visual clutter", res_noisy.findings[0])
            self.assertIn("0.35", res_noisy.findings[0])

    def test_strict_greater_than_max_edge_density_threshold(self) -> None:
        ctx = GateContext(config=GateConfig())
        with TemporaryDirectory() as td:
            arr3 = np.zeros((3, 3, 3), dtype=np.uint8)
            arr3[:, 2] = 255  # deterministic edge_density == 1.0
            p3 = _save_rgb(Path(td) / "edge_one.png", arr3)
            sample = _make_sample(p3, viewport=(3, 3), slug="b3", label="b3")

            self.assertEqual(Tier2PixelsPlugin(max_edge_density=0.35).run(sample, ctx).verdict, "ABSTAIN")
            self.assertEqual(Tier2PixelsPlugin(max_edge_density=0.9999).run(sample, ctx).verdict, "ABSTAIN")
            res_eq = Tier2PixelsPlugin(max_edge_density=1.0).run(sample, ctx)
            self.assertEqual(res_eq.verdict, "PASS")
            self.assertEqual(res_eq.findings, [])

    def test_zero_variance_image_returns_pass(self) -> None:
        plug = Tier2PixelsPlugin(max_edge_density=0.35)
        ctx = GateContext(config=GateConfig())
        with TemporaryDirectory() as td:
            flat = _save_rgb(Path(td) / "flat.png", np.full((32, 32, 3), 24, dtype=np.uint8))
            res = plug.run(_make_sample(flat, viewport=(32, 32), slug="flat", label="flat"), ctx)
            self.assertEqual(res.verdict, "PASS")
            self.assertEqual(res.findings, [])
            self.assertEqual(res.metrics["edge_density"], 0.0)
            self.assertEqual(res.metrics["saliency_centroid"], [0.5, 0.5])

    def test_sub_3x3_images_return_explicit_skip(self) -> None:
        plug = Tier2PixelsPlugin(max_edge_density=0.35)
        ctx = GateContext(config=GateConfig())
        with TemporaryDirectory() as td:
            for width, height in ((1, 1), (2, 2), (2, 16), (16, 2), (1, 16), (16, 1)):
                p = _save_rgb(
                    Path(td) / f"tiny_{width}x{height}.png",
                    np.full((height, width, 3), 128, dtype=np.uint8),
                )
                res = plug.run(_make_sample(p, viewport=(width, height), slug="tiny", label="tiny"), ctx)
                self.assertEqual(res.tier, "tier2_pixels")
                self.assertEqual(res.verdict, "SKIP", f"Expected SKIP for {width}x{height}, got {res}")
                self.assertIs(res.metrics.get("degenerate"), True)
                self.assertEqual(res.metrics.get("image_size"), [width, height])
                self.assertTrue(
                    any(f"{width}x{height}" in f and "Degenerate image" in f for f in res.findings),
                    res.findings,
                )

    def test_degenerate_finding_falls_back_to_sub_3x3_label_without_image_size(self) -> None:
        plug = Tier2PixelsPlugin()
        ctx = GateContext(config=GateConfig())
        with TemporaryDirectory() as td:
            p = _make_png(Path(td) / "placeholder.png", noisy=False)
            with mock.patch(
                "ui_gate.tiers.tier2_pixels.compute_pixel_metrics",
                return_value={"degenerate": True, "edge_density": 0.0},
            ):
                res = plug.run(_make_sample(p), ctx)
            self.assertEqual(res.verdict, "SKIP")
            self.assertTrue(any("sub-3x3" in f for f in res.findings), res.findings)

    def test_plugin_reads_norm_path_not_raw_path(self) -> None:
        plug = Tier2PixelsPlugin(max_edge_density=0.35)
        ctx = GateContext(config=GateConfig())
        with TemporaryDirectory() as td:
            clean = _make_png(Path(td) / "norm_clean.png", noisy=False)
            missing_raw = Path(td) / "does_not_exist_raw.png"
            sample = _make_sample(clean, raw_path=missing_raw)

            res = plug.run(sample, ctx)
            self.assertEqual(res.verdict, "PASS")

    def test_pipeline_integration_pass_abstain_and_skip(self) -> None:
        with TemporaryDirectory() as td:
            clean = _make_png(Path(td) / "clean.png", noisy=False)
            noisy = _make_png(Path(td) / "noisy.png", noisy=True)
            tiny = _save_rgb(Path(td) / "tiny.png", np.full((2, 2, 3), 200, dtype=np.uint8))

            reg = TierRegistry().register(Tier2PixelsPlugin(max_edge_density=0.35))
            ctx = GateContext(config=GateConfig())

            rep_clean = run_pipeline([_make_sample(clean, slug="clean")], reg, ctx)
            self.assertEqual(rep_clean.overall_verdict, "PASS")
            self.assertEqual(rep_clean.samples[0].tier_results["tier2_pixels"].verdict, "PASS")

            rep_noisy = run_pipeline([_make_sample(noisy, slug="noisy")], reg, ctx)
            self.assertEqual(rep_noisy.overall_verdict, "ABSTAIN")
            self.assertEqual(rep_noisy.samples[0].tier_results["tier2_pixels"].verdict, "ABSTAIN")

            rep_tiny = run_pipeline([_make_sample(tiny, viewport=(2, 2), slug="tiny")], reg, ctx)
            self.assertEqual(rep_tiny.samples[0].tier_results["tier2_pixels"].verdict, "SKIP")
            self.assertEqual(rep_tiny.overall_verdict, "SKIP")


if __name__ == "__main__":
    unittest.main()
