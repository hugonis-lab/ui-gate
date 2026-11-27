"""Unit & integration tests for ui-gate (zero external network or GPU required)."""
from __future__ import annotations

import http.server
import json
import math
import threading
import unittest
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from ui_gate.capture import (
    StateSweepConfig,
    _apply_auth_query,
    load_states_file,
    parse_key_chord,
    parse_viewports,
    redact_url,
)
from ui_gate.config import GateConfig
from ui_gate.core import GateContext, ScreenSample, TierRegistry, TierResult, aggregate_verdict, run_pipeline
from ui_gate.tiers.tier1_dom import Tier1DomPlugin, apca_lc, build_emoji_probe_js, build_tier1_dom_probe_js
from ui_gate.tiers.tier2_pixels import Tier2PixelsPlugin, compute_pixel_metrics
from ui_gate.tiers.tier3_systemone import Tier3SystemOnePlugin, classify_verdict
from ui_gate.tiers.tier4_vlm import Tier4VlmPlugin, judge_pairwise

try:
    from _chromium_gate import require_chromium
except ImportError:  # pragma: no cover - when invoked as tests.test_ui_gate
    from tests._chromium_gate import require_chromium


class _MockHTTPServer:
    def __init__(self, handler_fn):
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                code, resp = handler_fn(self.path, body)
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.srv.server_address[1]
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return f"http://127.0.0.1:{self.port}"

    def __exit__(self, *args):
        self.srv.shutdown()
        self.srv.server_close()


def _make_png(path: Path, noisy: bool = False) -> Path:
    rng = np.random.default_rng(42)
    if noisy:
        arr = (rng.integers(0, 2, size=(128, 128, 3)) * 255).astype(np.uint8)
    else:
        arr = np.full((128, 128, 3), 20, dtype=np.uint8)
        arr[40:88, 32:96] = [180, 200, 230]
    Image.fromarray(arr).save(path, format="PNG")
    return path


class TestUiGate(unittest.TestCase):
    def test_apca_lc_ordering(self):
        bg = (19, 26, 41)
        dim_lc = apca_lc((118, 136, 168), bg)
        lifted_lc = apca_lc((166, 183, 212), bg)
        bright_lc = apca_lc((238, 244, 255), bg)
        self.assertLess(dim_lc, 45.0)
        self.assertGreaterEqual(lifted_lc, 60.0)
        self.assertGreater(bright_lc, lifted_lc)

    def test_parse_viewports_and_auth_query(self):
        vps = parse_viewports("390x844,1280x800")
        self.assertEqual(vps, [(390, 844, True), (1280, 800, False)])
        u = _apply_auth_query("http://localhost:8080/app?foo=1", "token", "abc")
        self.assertIn("token=abc", u)
        self.assertIn("foo=1", u)

    def test_tier1_dom_verdicts(self):
        with TemporaryDirectory() as td:
            p = _make_png(Path(td) / "s.png")
            ctx = GateContext(config=GateConfig())
            plug = Tier1DomPlugin()

            s_ok = ScreenSample("ok", "ok", (390, 844), p, p, {"docOverflowX": 0, "overlapCount": 0, "clippedCount": 0, "sub24Count": 0, "lowApcaCount": 2})
            self.assertEqual(plug.run(s_ok, ctx).verdict, "PASS")

            s_warn = ScreenSample("warn", "warn", (390, 844), p, p, {"docOverflowX": 0, "overlapCount": 0, "clippedCount": 0, "sub24Count": 2, "lowApcaCount": 8})
            self.assertEqual(plug.run(s_warn, ctx).verdict, "ABSTAIN")

            s_fail = ScreenSample("fail", "fail", (390, 844), p, p, {"docOverflowX": 0, "overlapCount": 1, "clippedCount": 0, "sub24Count": 0, "lowApcaCount": 0})
            self.assertEqual(plug.run(s_fail, ctx).verdict, "FAIL")

            s_emoji = ScreenSample(
                "emoji",
                "emoji",
                (390, 844),
                p,
                p,
                {
                    "docOverflowX": 0,
                    "overlapCount": 0,
                    "clippedCount": 0,
                    "sub24Count": 0,
                    "lowApcaCount": 0,
                    "emojiCount": 2,
                    "emojiSample": [
                        {"codepoints": "U+1F680", "source": "text", "el": 'button.cta("Deploy")'},
                        {"codepoints": "U+26A1", "source": "::before", "el": "span.badge"},
                    ],
                },
            )
            res_emoji = plug.run(s_emoji, ctx)
            self.assertEqual(res_emoji.verdict, "FAIL")
            self.assertTrue(any("U+1F680" in f and "emoji" in f.lower() for f in res_emoji.findings))

            # Explicit config opt-out allows emojis only when UI_GATE_ALLOW_EMOJIS=1.
            ctx_allow = GateContext(config=GateConfig(allow_emojis=True))
            self.assertEqual(plug.run(s_emoji, ctx_allow).verdict, "PASS")

    def test_live_chromium_tier1_emoji_guard(self):
        from ui_gate.capture import capture_screens

        cfg = GateConfig()
        require_chromium(self, cfg, category="tier1-dom-cdp")

        rocket = chr(0x1F680)
        bolt = chr(0x26A1)
        chat = chr(0x1F4AC)
        warn_vs16 = chr(0x26A0) + chr(0xFE0F)
        clean_html = (
            "<!doctype html><html><head><title>Clean Observatory UI</title>"
            "<style>body{background:#111;color:#eee;font-family:sans-serif;}"
            "button,input{min-width:48px;min-height:48px;background:#222;color:#fff;border:1px solid #444;}"
            ".bullet::before{content:'\\2022 ';}</style></head>"
            "<body><h1>Status ✓</h1><p class='bullet'>Monochrome glyphs: ✗ ✕ ✦ ▸ ▶ ○ ● ★ → ↗ © ® ™</p>"
            "<button aria-label='Deploy release'>Deploy</button>"
            "<input placeholder='Search logs...' />"
            "</body></html>"
        )
        dirty_html = (
            f"<!doctype html><html><head><title>{rocket} Dirty UI</title>"
            "<style>body{background:#111;color:#eee;font-family:sans-serif;}"
            "button,input{min-width:48px;min-height:48px;background:#222;color:#fff;border:1px solid #444;}"
            ".tag::before{content:'\\1F525 ';}</style></head>"
            f"<body><button><span aria-hidden='true'>{bolt}</span> Fast Deploy</button>"
            f"<span class='tag'>Hot</span>"
            f"<input placeholder='{chat} Type message' title='{warn_vs16} Caution' />"
            f"<div class='user-msg'>{rocket} user authored</div>"
            "</body></html>"
        )

        class HtmlHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                body = (clean_html if self.path == "/clean" else dirty_html).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), HtmlHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with TemporaryDirectory() as td:
                plug = Tier1DomPlugin()
                clean_samples = capture_screens(
                    f"http://127.0.0.1:{port}/clean",
                    Path(td) / "clean",
                    cfg,
                    [(1280, 800, False)],
                    settle_s=0.3,
                )
                clean_res = plug.run(clean_samples[0], GateContext(config=cfg))
                self.assertEqual(clean_samples[0].dom_metrics.get("emojiCount"), 0, clean_samples[0].dom_metrics)
                self.assertEqual(clean_res.verdict, "PASS", clean_res.findings)

                dirty_samples = capture_screens(
                    f"http://127.0.0.1:{port}/dirty",
                    Path(td) / "dirty",
                    cfg,
                    [(1280, 800, False)],
                    settle_s=0.3,
                )
                dirty_m = dirty_samples[0].dom_metrics
                # Catches title, aria-hidden span, CSS ::before, placeholder, title attr, and div text
                self.assertGreaterEqual(dirty_m.get("emojiCount", 0), 5, dirty_m)
                sources = {item.get("source") for item in (dirty_m.get("emojiSample") or [])}
                self.assertIn("document.title", sources)
                self.assertIn("text", sources)
                self.assertIn("::before", sources)
                dirty_res = plug.run(dirty_samples[0], GateContext(config=cfg))
                self.assertEqual(dirty_res.verdict, "FAIL")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_tier2_pixel_clutter(self):
        with TemporaryDirectory() as td:
            clean = _make_png(Path(td) / "clean.png", noisy=False)
            noisy = _make_png(Path(td) / "noisy.png", noisy=True)
            m_clean = compute_pixel_metrics(clean)
            m_noisy = compute_pixel_metrics(noisy)
            self.assertLess(m_clean["edge_density"], 0.1)
            self.assertGreater(m_noisy["edge_density"], 0.5)

            plug = Tier2PixelsPlugin(max_edge_density=0.35)
            ctx = GateContext(config=GateConfig())
            self.assertEqual(plug.run(ScreenSample("c", "c", (128, 128), clean, clean), ctx).verdict, "PASS")
            self.assertEqual(plug.run(ScreenSample("n", "n", (128, 128), noisy, noisy), ctx).verdict, "ABSTAIN")

    def test_tier2_degenerate_tiny_images(self):
        plug = Tier2PixelsPlugin(max_edge_density=0.35)
        ctx = GateContext(config=GateConfig())
        with TemporaryDirectory() as td:
            # All images with width < 3 or height < 3 must short-circuit cleanly
            # with zeroed finite metrics (no NaN, no RuntimeWarning, no IndexError)
            # and return explicit SKIP instead of a silent PASS.
            for width, height in ((1, 1), (2, 2), (2, 16), (16, 2), (1, 16), (16, 1)):
                p = Path(td) / f"tiny_{width}x{height}.png"
                arr = np.full((height, width, 3), 128, dtype=np.uint8)
                Image.fromarray(arr).save(p, format="PNG")

                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    metrics = compute_pixel_metrics(p)
                self.assertEqual(caught, [], f"Unexpected warnings for {width}x{height}: {caught}")
                self.assertEqual(metrics["edge_density"], 0.0)
                self.assertEqual(metrics["mean_grad"], 0.0)
                self.assertEqual(metrics["lum_entropy_bits"], 0.0)
                self.assertEqual(metrics["saliency_centroid"], [0.5, 0.5])
                self.assertTrue(metrics.get("degenerate"))
                self.assertEqual(metrics.get("image_size"), [width, height])
                for key in ("edge_density", "mean_grad", "lum_entropy_bits"):
                    self.assertTrue(math.isfinite(float(metrics[key])), f"{key} not finite for {width}x{height}")
                for coord in metrics["saliency_centroid"]:
                    self.assertTrue(math.isfinite(float(coord)))

                res = plug.run(ScreenSample("tiny", "tiny", (width, height), p, p), ctx)
                self.assertEqual(res.verdict, "SKIP", f"Expected SKIP for {width}x{height}, got {res}")
                self.assertTrue(any(f"{width}x{height}" in f for f in res.findings), res.findings)

            # 3x3 is the exact minimum non-degenerate boundary and must score normally.
            p3 = Path(td) / "boundary_3x3.png"
            arr3 = np.zeros((3, 3, 3), dtype=np.uint8)
            arr3[:, 2] = 255  # strong horizontal gradient across center pixel
            Image.fromarray(arr3).save(p3, format="PNG")
            with warnings.catch_warnings(record=True) as caught3:
                warnings.simplefilter("always")
                m3 = compute_pixel_metrics(p3)
            self.assertEqual(caught3, [])
            self.assertNotIn("degenerate", m3)
            self.assertEqual(m3["edge_density"], 1.0)
            self.assertTrue(math.isfinite(float(m3["mean_grad"])))
            self.assertEqual(plug.run(ScreenSample("b3", "b3", (3, 3), p3, p3), ctx).verdict, "ABSTAIN")

    def test_tier3_abstention_policy(self):
        self.assertEqual(classify_verdict(0.70, 0.65, "none"), "PASS")
        self.assertEqual(classify_verdict(0.55, 0.54, "none"), "ABSTAIN")
        self.assertEqual(classify_verdict(0.35, 0.30, "none"), "FAIL")
        self.assertEqual(classify_verdict(0.80, 0.80, "overlap_overflow"), "FAIL")

    def test_end_to_end_pipeline_with_mock_tier3_and_tier4(self):
        vlm_calls = []

        def mock_s1(_path, _body):
            return 200, {
                "answers": {
                    "clear_hierarchy": {"noul": 0.55},
                    "legible_contrast": {"noul": 0.55},
                    "clean_layout": {"noul": 0.55},
                    "low_clutter": {"noul": 0.55},
                    "touch_ergonomics": {"noul": 0.55},
                    "ship_ready": {"noul": 0.50},
                    "primary_defect": {"choice": "none", "probabilities": {"none": 0.8}},
                    "design_quality": {"score": 2.6},
                }
            }

        def mock_vlm(_path, body):
            vlm_calls.append(body)
            return 200, {
                "choices": [{
                    "message": {
                        "content": json.dumps({
                            "signoff": "APPROVE_WITH_NITS",
                            "score_10": 7.5,
                            "strengths": ["Clean dark palette"],
                            "issues": ["Raise muted label contrast"],
                        })
                    }
                }]
            }

        with TemporaryDirectory() as td, _MockHTTPServer(mock_s1) as s1_url, _MockHTTPServer(mock_vlm) as vlm_url:
            p = _make_png(Path(td) / "screen.png")
            cfg = GateConfig(systemone_url=s1_url, vlm_url=vlm_url, vlm_model="mock-vlm")
            ctx = GateContext(config=cfg, mode="fast")
            reg = (
                TierRegistry()
                .register(Tier1DomPlugin())
                .register(Tier2PixelsPlugin())
                .register(Tier3SystemOnePlugin())
                .register(Tier4VlmPlugin())
            )
            sample = ScreenSample("home", "home", (390, 844), p, p, {"docOverflowX": 0, "overlapCount": 0, "clippedCount": 0, "sub24Count": 0, "lowApcaCount": 0})
            report = run_pipeline([sample], reg, ctx, target_url="http://localhost:3000")
            self.assertEqual(sample.tier_results["tier3_systemone"].verdict, "ABSTAIN")
            # Because Tier 3 abstained, Tier 4 must escalate automatically even in fast mode!
            self.assertEqual(len(vlm_calls), 1)
            self.assertEqual(sample.tier_results["tier4_vlm"].verdict, "PASS")
            self.assertEqual(report.overall_verdict, "ABSTAIN")

    def test_tier4_position_swapped_pairwise(self):
        # Always picks whichever image is AFTER (pass 1 -> B, pass 2 -> A)
        call_n = {"n": 0}

        def mock_vlm(_path, _body):
            call_n["n"] += 1
            winner = "B" if call_n["n"] == 1 else "A"
            return 200, {"choices": [{"message": {"content": json.dumps({"winner": winner, "reason": "Higher contrast"})}}]}

        with TemporaryDirectory() as td, _MockHTTPServer(mock_vlm) as vlm_url:
            b = _make_png(Path(td) / "b.png")
            a = _make_png(Path(td) / "a.png")
            cfg = GateConfig(vlm_url=vlm_url, vlm_model="mock-vlm")
            res = judge_pairwise(cfg, "chat", b, a)
            self.assertEqual(res["consensus"], "AFTER")
            self.assertEqual(res["pass1_before_after"], "AFTER")
            self.assertEqual(res["pass2_after_before"], "AFTER")

    def test_custom_plugin_composability(self):
        class CustomBudgetPlugin:
            name = "custom_budget"
            order = 15

            def run(self, sample: ScreenSample, ctx: GateContext) -> TierResult:
                return TierResult(tier=self.name, verdict="PASS", elapsed_ms=0.1, metrics={"ok": True})

        with TemporaryDirectory() as td:
            p = _make_png(Path(td) / "s.png")
            reg = TierRegistry().register(Tier2PixelsPlugin()).register(CustomBudgetPlugin())
            self.assertEqual([pl.name for pl in reg.ordered()], ["custom_budget", "tier2_pixels"])
            rep = run_pipeline([ScreenSample("s", "s", (128, 128), p, p)], reg, GateContext(config=GateConfig()))
            self.assertEqual(rep.overall_verdict, "PASS")
            self.assertEqual(aggregate_verdict(["PASS", "SKIP"]), "PASS")

    def test_init_ci_templates(self):
        from ui_gate.cli import main as cli_main

        with TemporaryDirectory() as td:
            root = Path(td)
            rc1 = cli_main(["init-ci", "--target", "forgejo", "--dir", str(root), "--build-cmd", "make build"])
            self.assertEqual(rc1, 0)
            wf = root / ".forgejo/workflows/ui-gate.yaml"
            self.assertTrue(wf.is_file())
            txt = wf.read_text()
            self.assertIn("make build", txt)
            self.assertIn("ui-gate run", txt)

            # Refuses overwrite without --force
            rc_dup = cli_main(["init-ci", "--target", "forgejo", "--dir", str(root)])
            self.assertEqual(rc_dup, 1)

            rc2 = cli_main(["init-ci", "--target", "github", "--dir", str(root)])
            self.assertEqual(rc2, 0)
            self.assertTrue((root / ".github/workflows/ui-gate.yaml").is_file())

            rc3 = cli_main(["init-ci", "--target", "hook", "--dir", str(root)])
            self.assertEqual(rc3, 0)
            hook = root / ".githooks/pre-push-ui-gate.sh"
            self.assertTrue(hook.is_file())
            self.assertTrue(bool(hook.stat().st_mode & 0o111))

    def test_tier1_dom_probe_clips_scroll_container_overlaps(self):
        js = build_tier1_dom_probe_js()
        self.assertIn("visibleClipRect", js)
        self.assertIn("isClippedOverflow", js)
        self.assertIn("a.vr.right", js)

    def test_tier1_dom_probe_builders_and_apca_edge_cases(self):
        """Always-on fallback Tier-1 DOM/APCA checks (runs even without Chromium)."""
        # Verify APCA edge cases: identity, light-on-dark vs dark-on-light polarity, soft-clamp
        self.assertEqual(apca_lc((120, 120, 120), (120, 120, 120)), 0.0)
        self.assertEqual(apca_lc((0, 0, 0), (1, 1, 1)), 0.0)
        dark_on_light = apca_lc((15, 23, 42), (248, 250, 252))
        light_on_dark = apca_lc((248, 250, 252), (15, 23, 42))
        self.assertGreater(dark_on_light, 90.0)
        self.assertGreater(light_on_dark, 90.0)

        # Verify DOM probe JS embeds custom thresholds and required check hooks
        js = build_tier1_dom_probe_js(
            emoji_ignore_selector=".user-msg",
            min_apca_body_lc=62,
            min_apca_large_lc=48,
            min_modal_apca_body_lc=50,
            min_modal_apca_large_lc=38,
            min_modal_opacity=0.92,
            min_modal_bg_alpha=0.89,
            min_modal_backdrop_alpha=0.40,
            vertical_clip_tolerance_px=2,
            horizontal_clip_tolerance_px=3,
            max_overlap_area_px=20,
            viewport_width=374,
            viewport_height=844,
        )
        self.assertIn('"minApcaBodyLc": 62', js)
        self.assertIn('"minModalOpacity": 0.92', js)
        self.assertIn('"verticalClipTolerancePx": 2', js)
        self.assertIn('"viewportWidth": 374', js)
        self.assertIn('const emojiIgnoreSelector = ".user-msg";', js)
        self.assertIn("elementFromPoint", js)
        self.assertIn("flexShrink", js)
        self.assertIn("findObscuringBackdrop", js)

        emoji_js = build_emoji_probe_js(emoji_ignore_selector='[data-user="1"]')
        self.assertIn('const emojiIgnoreSelector = "[data-user=\\"1\\"]";', emoji_js)
        self.assertIn("scanUiEmojis", emoji_js)

        # Empty dom_metrics must return explicit SKIP, never silent PASS
        with TemporaryDirectory() as td:
            p = _make_png(Path(td) / "s.png")
            res_empty = Tier1DomPlugin().run(ScreenSample("e", "e", (390, 844), p, p, {}), GateContext(config=GateConfig()))
            self.assertEqual(res_empty.verdict, "SKIP")
            self.assertTrue(any("No DOM metrics captured" in f for f in res_empty.findings))

    def test_tier1_console_error_gate(self):
        # Deterministic unit verdict on consoleErrorCount (never skipped when Chromium is absent)
        with TemporaryDirectory() as td:
            p = _make_png(Path(td) / "s.png")
            plugin = Tier1DomPlugin()
            ctx = GateContext(config=GateConfig(max_console_errors=0))
            bad = ScreenSample(
                "s", "s", (390, 844), p, p,
                {
                    "docOverflowX": 0, "overlapCount": 0, "clippedCount": 0,
                    "sub24Count": 0, "lowApcaCount": 0, "emojiCount": 0,
                    "consoleErrorCount": 1,
                    "consoleErrors": [{"source": "console", "text": "ReferenceError: boom"}],
                },
            )
            res = plugin.run(bad, ctx)
            self.assertEqual(res.verdict, "FAIL")
            self.assertTrue(any("console/page error" in f and "ReferenceError: boom" in f for f in res.findings))

            # Allowed threshold honors config
            res_ok = plugin.run(bad, GateContext(config=GateConfig(max_console_errors=1)))
            self.assertEqual(res_ok.verdict, "PASS")

    def test_live_chromium_console_error_capture(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from ui_gate.capture import capture_screens

        # Live headless Chromium capture verifies real console.error & uncaught exception capture
        cfg = GateConfig()
        require_chromium(self, cfg, category="tier1-dom-cdp")

        html = (
            "<!doctype html><html><body><h1>Console Test</h1>"
            "<script>console.error('synthetic-console-boom'); throw new Error('synthetic-uncaught');</script>"
            "</body></html>"
        )

        class HtmlHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                body = html.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        srv = HTTPServer(("127.0.0.1", 0), HtmlHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_port}/"
            with TemporaryDirectory() as td:
                samples = capture_screens(
                    url=url,
                    out_dir=Path(td),
                    cfg=cfg,
                    viewports=[(390, 844, True)],
                    settle_s=0.4,
                )
                self.assertEqual(len(samples), 1)
                m = samples[0].dom_metrics
                self.assertGreaterEqual(m.get("consoleErrorCount", 0), 2)
                joined = " ".join(e.get("text", "") for e in m.get("consoleErrors", []))
                self.assertIn("synthetic-console-boom", joined)
                res = Tier1DomPlugin().run(samples[0], GateContext(config=cfg))
                self.assertEqual(res.verdict, "FAIL")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_tier1_dom_verdicts_vertical_clip_flex_shrink_and_modal(self):
        with TemporaryDirectory() as td:
            p = _make_png(Path(td) / "s.png")
            ctx = GateContext(config=GateConfig())
            plug = Tier1DomPlugin()
            base = {
                "docOverflowX": 0,
                "overlapCount": 0,
                "clippedCount": 0,
                "verticalClippedCount": 0,
                "flexShrinkCount": 0,
                "modalIssueCount": 0,
                "modalLowApcaCount": 0,
                "sub24Count": 0,
                "lowApcaCount": 0,
                "emojiCount": 0,
                "consoleErrorCount": 0,
            }

            s_vclip = ScreenSample(
                "vclip", "vclip", (390, 844), p, p,
                {**base, "verticalClippedCount": 1, "verticalClippedSample": [{"el": "div.card", "scrollH": 64, "clientH": 28, "overflowY": "hidden"}]},
            )
            r_vclip = plug.run(s_vclip, ctx)
            self.assertEqual(r_vclip.verdict, "FAIL")
            self.assertTrue(any("vertically clipped" in f for f in r_vclip.findings))

            s_flex = ScreenSample(
                "flex", "flex", (390, 844), p, p,
                {**base, "flexShrinkCount": 2, "flexShrinkSample": [{"el": "button.row", "scrollH": 52, "clientH": 22, "flexShrink": 1}]},
            )
            r_flex = plug.run(s_flex, ctx)
            self.assertEqual(r_flex.verdict, "FAIL")
            self.assertTrue(any("flex-shrink collapsed" in f for f in r_flex.findings))

            s_modal = ScreenSample(
                "modal", "modal", (390, 844), p, p,
                {**base, "modalIssueCount": 1, "modalIssueSample": [{"el": "div.drawer", "reasons": ["bgAlpha=0.55<0.88", "missing_obscuring_backdrop"]}]},
            )
            r_modal = plug.run(s_modal, ctx)
            self.assertEqual(r_modal.verdict, "FAIL")
            self.assertTrue(any("bleed-through" in f for f in r_modal.findings))

            s_modal_apca = ScreenSample(
                "mapca", "mapca", (390, 844), p, p,
                {**base, "modalLowApcaCount": 1, "modalLowApcaSample": [{"el": "p.hint", "lc": 18, "minLc": 45}]},
            )
            r_mapca = plug.run(s_modal_apca, ctx)
            self.assertEqual(r_mapca.verdict, "FAIL")
            self.assertTrue(any("low-APCA" in f for f in r_mapca.findings))

            s_act_err = ScreenSample("aerr", "aerr", (390, 844), p, p, {**base, "stateActionError": "Timed out waiting for #drawer"})
            r_aerr = plug.run(s_act_err, ctx)
            self.assertEqual(r_aerr.verdict, "FAIL")
            self.assertTrue(any("Interactive state action failed" in f for f in r_aerr.findings))

    def test_states_file_config_parsing_and_url_redaction(self):
        self.assertEqual(redact_url("http://127.0.0.1:8080/app?token=secret123&view=main"), "http://127.0.0.1:8080/app?token=REDACTED&view=main")
        mods, key, code, vk, _ = parse_key_chord("Control+k")
        self.assertEqual((mods, key, code, vk), (2, "k", "KeyK", ord("K")))

        with TemporaryDirectory() as td:
            p = Path(td) / "states.json"
            p.write_text(
                json.dumps({
                    "include_default": True,
                    "states": [
                        {
                            "name": "Quick Drawer",
                            "hotkey": "Control+k",
                            "wait_for": "#drawer:not(.hidden)",
                            "close_key": "Escape",
                        },
                        {
                            "name": "settings-tab",
                            "actions": [
                                {"action": "click", "selector": "#tab-settings"},
                                {"action": "wait_for", "selector": "#panel-settings.active", "timeout_ms": 1500},
                            ],
                            "optional": True,
                            "viewports": ["1280x800"],
                        },
                    ],
                }),
                encoding="utf-8",
            )
            sweep = load_states_file(p)
            self.assertTrue(sweep.include_default)
            self.assertEqual(len(sweep.states), 2)
            self.assertEqual(sweep.states[0].name, "quick-drawer")
            self.assertEqual([a.action for a in sweep.states[0].actions], ["hotkey", "wait_for"])
            self.assertEqual(sweep.states[0].close_key, "Escape")
            self.assertTrue(sweep.states[1].optional)
            self.assertEqual(sweep.states[1].viewports, ("1280x800",))

        from ui_gate.cli import build_parser
        ns = build_parser().parse_args(["run", "http://127.0.0.1:8080/", "--states-file", "states.json"])
        self.assertEqual(ns.states_file, "states.json")

    def test_live_chromium_vertical_clip_ellipsis_flex_shrink_modal_and_state_sweep(self):
        from ui_gate.capture import capture_screens

        cfg = GateConfig()
        require_chromium(self, cfg, category="tier1-dom-cdp")

        pages = {
            # 1. Vertical clipping TRUE POSITIVE vs intentional ellipsis & sr-only TRUE NEGATIVE
            "/vclip-bad": """<!doctype html><html><head><style>
                body { margin: 0; padding: 16px; background: #0c1220; color: #eef4ff; font: 15px/1.4 sans-serif; }
                .clipped-box { width: 220px; height: 22px; overflow-y: hidden; background: #162033; padding: 4px; }
            </style></head><body>
                <div class="clipped-box">Line one is visible while line two and line three are silently cut off vertically.</div>
            </body></html>""",
            "/vclip-ellipsis-ok": """<!doctype html><html><head><style>
                body { margin: 0; padding: 16px; background: #0c1220; color: #eef4ff; font: 14px/1.4 sans-serif; }
                .ellipsis-row { width: 160px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; background: #162033; padding: 6px 8px; }
                .clamp-row { width: 160px; font-size: 12px; line-height: 1.35; display: -webkit-box; -webkit-line-clamp: 1; -webkit-box-orient: vertical; overflow: hidden; background: #162033; margin-top: 8px; }
                .sr-only { position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px; overflow: hidden; clip: rect(0, 0, 0, 0); white-space: nowrap; border: 0; }
            </style></head><body>
                <div class="ellipsis-row">This is a very long intentional single-line ellipsis string that truncates horizontally.</div>
                <div class="clamp-row">Intentional CSS line-clamp preview line that wraps onto additional clamped lines cleanly.</div>
                <span class="sr-only">Screen reader only hidden label with lots of text that must not false-trigger clipping</span>
            </body></html>""",
            # 2. Flex-shrink collapse TRUE POSITIVE vs flex-shrink: 0 TRUE NEGATIVE
            "/flex-bad": """<!doctype html><html><head><style>
                body { margin: 0; padding: 16px; background: #0c1220; color: #eef4ff; font: 14px/1.35 sans-serif; }
                .list { display: flex; flex-direction: column; height: 120px; width: 320px; overflow-y: auto; gap: 6px; background: #11192a; padding: 8px; }
                .row { display: flex; flex-direction: column; flex-shrink: 1; min-height: 0; overflow: hidden; padding: 8px; background: #1a2438; border: 1px solid #2b3a55; }
            </style></head><body><div class="list">"""
            + "".join(f'<div class="row"><strong>Session Row {i}</strong><span>Subtitle line {i} that gets squished vertically</span></div>' for i in range(8))
            + "</div></body></html>",
            "/flex-ok": """<!doctype html><html><head><style>
                body { margin: 0; padding: 16px; background: #0c1220; color: #eef4ff; font: 14px/1.35 sans-serif; }
                .list { display: flex; flex-direction: column; height: 120px; width: 320px; overflow-y: auto; gap: 6px; background: #11192a; padding: 8px; }
                .row { display: flex; flex-direction: column; flex-shrink: 0; padding: 8px; background: #1a2438; border: 1px solid #2b3a55; }
            </style></head><body><div class="list">"""
            + "".join(f'<div class="row"><strong>Session Row {i}</strong><span>Subtitle line {i} stays intact</span></div>' for i in range(8))
            + "</div></body></html>",
            # 3. Modal bleed-through TRUE POSITIVE vs opaque modal + backdrop TRUE NEGATIVE
            "/modal-bad": """<!doctype html><html><head><style>
                body { margin: 0; padding: 24px; background: #0c1220; color: #eef4ff; font: 15px/1.4 sans-serif; }
                .modal { position: fixed; top: 80px; left: 80px; width: 320px; padding: 16px; background: rgba(15, 22, 36, 0.55); opacity: 0.82; border-radius: 12px; }
                .dim-text { color: #2b3445; font-size: 13px; }
            </style></head><body>
                <p>Underlying page content that bleeds right through translucent modals.</p>
                <div class="modal" role="dialog" aria-modal="true">
                    <h2>Translucent Modal</h2>
                    <p class="dim-text">Unreadable low contrast text inside modal</p>
                </div>
            </body></html>""",
            "/modal-ok": """<!doctype html><html><head><style>
                body { margin: 0; padding: 24px; background: #0c1220; color: #eef4ff; font: 15px/1.4 sans-serif; }
                .backdrop { position: fixed; inset: 0; background: rgba(4, 7, 14, 0.78); backdrop-filter: blur(6px); display: flex; align-items: center; justify-content: center; }
                .sheet { width: 340px; padding: 18px; background: #0c1220; border: 1px solid #2b3a55; border-radius: 14px; color: #eef4ff; }
                .sheet button { min-width: 48px; min-height: 44px; background: #1c2d4d; color: #eef4ff; border: 1px solid #4c6fa8; border-radius: 8px; }
            </style></head><body>
                <p>Underlying page content obscured by backdrop.</p>
                <div class="backdrop" role="dialog" aria-modal="true">
                    <div class="sheet">
                        <h2>Opaque Modal</h2>
                        <p>Clear high-contrast text on solid surface.</p>
                        <button type="button">Confirm</button>
                    </div>
                </div>
            </body></html>""",
            # 4. Interactive state sweep (clean default -> Cmd/Ctrl+K broken drawer -> Esc -> clean tab)
            "/sweep": """<!doctype html><html><head><style>
                body { margin: 0; padding: 20px; background: #0c1220; color: #eef4ff; font: 15px/1.4 sans-serif; }
                .hidden { display: none !important; }
                button { min-width: 48px; min-height: 44px; padding: 8px 14px; background: #1a2438; color: #eef4ff; border: 1px solid #35476a; border-radius: 8px; }
                .drawer { position: fixed; top: 60px; right: 20px; width: 300px; padding: 14px; background: rgba(16, 24, 40, 0.50); border-radius: 12px; }
                .drawer-clip { height: 20px; overflow-y: hidden; }
            </style></head><body>
                <header><button id="tab-info" type="button">Info Tab</button></header>
                <main id="main-view"><p>Healthy default landing view.</p></main>
                <section id="info-view" class="hidden"><p>Healthy info tab view.</p></section>
                <div id="quick-drawer" class="drawer hidden" role="dialog" aria-modal="true">
                    <h2>Broken Quick Drawer</h2>
                    <div class="drawer-clip">Line 1 visible<br>Line 2 vertically clipped<br>Line 3 gone</div>
                </div>
                <script>
                    const drawer = document.getElementById('quick-drawer');
                    document.addEventListener('keydown', (e) => {
                        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
                            e.preventDefault();
                            drawer.classList.remove('hidden');
                        } else if (e.key === 'Escape') {
                            drawer.classList.add('hidden');
                        }
                    });
                    document.getElementById('tab-info').addEventListener('click', () => {
                        document.getElementById('main-view').classList.add('hidden');
                        document.getElementById('info-view').classList.remove('hidden');
                    });
                </script>
            </body></html>""",
        }

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                body = pages.get(self.path, "<!doctype html><html><body>404</body></html>").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        base_url = f"http://127.0.0.1:{srv.server_port}"
        plug = Tier1DomPlugin()
        ctx = GateContext(config=cfg)
        try:
            with TemporaryDirectory() as td:
                root = Path(td)

                # Vertical clip: bad fails, ellipsis+sr-only passes
                s_bad = capture_screens(f"{base_url}/vclip-bad", root / "vb", cfg, [(640, 480, False)], settle_s=0.2)[0]
                self.assertGreaterEqual(s_bad.dom_metrics.get("verticalClippedCount", 0), 1, s_bad.dom_metrics)
                self.assertEqual(plug.run(s_bad, ctx).verdict, "FAIL")

                s_ell = capture_screens(f"{base_url}/vclip-ellipsis-ok", root / "ve", cfg, [(640, 480, False)], settle_s=0.2)[0]
                self.assertEqual(s_ell.dom_metrics.get("verticalClippedCount", 0), 0, s_ell.dom_metrics)
                self.assertEqual(plug.run(s_ell, ctx).verdict, "PASS")

                # Flex-shrink collapse: bad fails, flex-shrink:0 passes
                s_fbad = capture_screens(f"{base_url}/flex-bad", root / "fb", cfg, [(640, 480, False)], settle_s=0.2)[0]
                self.assertGreaterEqual(s_fbad.dom_metrics.get("flexShrinkCount", 0), 1, s_fbad.dom_metrics)
                self.assertEqual(plug.run(s_fbad, ctx).verdict, "FAIL")

                s_fok = capture_screens(f"{base_url}/flex-ok", root / "fo", cfg, [(640, 480, False)], settle_s=0.2)[0]
                self.assertEqual(s_fok.dom_metrics.get("flexShrinkCount", 0), 0, s_fok.dom_metrics)
                self.assertEqual(s_fok.dom_metrics.get("verticalClippedCount", 0), 0, s_fok.dom_metrics)
                self.assertEqual(plug.run(s_fok, ctx).verdict, "PASS")

                # Modal bleed-through: bad fails (opacity + bgAlpha + missing backdrop + modal APCA), opaque passes
                s_mbad = capture_screens(f"{base_url}/modal-bad", root / "mb", cfg, [(640, 480, False)], settle_s=0.2)[0]
                self.assertGreaterEqual(s_mbad.dom_metrics.get("modalIssueCount", 0), 1, s_mbad.dom_metrics)
                self.assertGreaterEqual(s_mbad.dom_metrics.get("modalLowApcaCount", 0), 1, s_mbad.dom_metrics)
                self.assertEqual(plug.run(s_mbad, ctx).verdict, "FAIL")

                s_mok = capture_screens(f"{base_url}/modal-ok", root / "mo", cfg, [(640, 480, False)], settle_s=0.2)[0]
                self.assertEqual(s_mok.dom_metrics.get("modalCount", 0), 1, s_mok.dom_metrics)
                self.assertEqual(s_mok.dom_metrics.get("modalIssueCount", 0), 0, s_mok.dom_metrics)
                self.assertEqual(s_mok.dom_metrics.get("modalLowApcaCount", 0), 0, s_mok.dom_metrics)
                self.assertEqual(plug.run(s_mok, ctx).verdict, "PASS")

                # Interactive state sweep + pipeline aggregation
                sweep_cfg = StateSweepConfig.from_obj({
                    "include_default": True,
                    "states": [
                        {
                            "name": "broken-drawer",
                            "hotkey": "Control+k",
                            "wait_for": "#quick-drawer:not(.hidden)",
                            "close_key": "Escape",
                            "settle_ms": 100,
                        },
                        {
                            "name": "info-tab",
                            "click": "#tab-info",
                            "wait_for": "#info-view:not(.hidden)",
                            "settle_ms": 100,
                        },
                    ],
                })
                sweep_samples = capture_screens(
                    f"{base_url}/sweep",
                    root / "sw",
                    cfg,
                    [(640, 480, False)],
                    state_sweep=sweep_cfg,
                    settle_s=0.2,
                )
                self.assertEqual(len(sweep_samples), 3)
                reg = TierRegistry().register(plug)
                rep = run_pipeline(sweep_samples, reg, ctx, target_url=f"{base_url}/sweep")
                verdicts = [s.tier_results["tier1_dom"].verdict for s in rep.samples]
                self.assertEqual(verdicts, ["PASS", "FAIL", "PASS"], [s.tier_results["tier1_dom"].findings for s in rep.samples])
                self.assertEqual(rep.overall_verdict, "FAIL")
        finally:
            srv.shutdown()
            srv.server_close()


    def test_live_chromium_overlap_hit_test_occlusion(self):
        """Tier 1 overlap detection must ignore pairs where one control is
        occluded behind an opaque drawer/modal/backdrop scrim, while still
        catching real same-layer partial overlaps."""
        from ui_gate.capture import capture_screens

        cfg = GateConfig()
        require_chromium(self, cfg, category="tier1-dom-cdp")

        drawer_html = """<!doctype html><html><head><style>
            body { margin: 0; background: #0c1220; color: #eef4ff; font: 15px/1.4 sans-serif; }
            .header { display: flex; justify-content: space-between; padding: 16px 20px; }
            .footer { position: fixed; bottom: 16px; left: 20px; }
            button { min-width: 48px; min-height: 44px; padding: 8px 14px; background: #1a2438; color: #eef4ff; border: 1px solid #35476a; border-radius: 8px; }
            .nav-scrim { position: fixed; inset: 0; z-index: 49; background: rgba(4, 7, 14, 0.85); pointer-events: auto; }
            .nav-drawer { position: fixed; top: 0; bottom: 0; left: 0; width: 300px; z-index: 50; background: #10182a; border-right: 1px solid #35476a; padding: 20px; display: flex; flex-direction: column; gap: 14px; }
        </style></head><body>
            <header class="header"><button id="hdr-left" type="button">Home</button><button id="hdr-right" type="button">Settings</button></header>
            <footer class="footer"><button id="foot-left" type="button">Footer</button></footer>
            <div class="nav-scrim"></div>
            <aside class="nav-drawer">
                <button id="drawer-close" type="button">Close</button>
                <button id="drawer-new" type="button">New</button>
            </aside>
        </body></html>"""

        modal_html = """<!doctype html><html><head><style>
            body { margin: 0; background: #0c1220; color: #eef4ff; font: 15px/1.4 sans-serif; }
            .topbar { display: flex; gap: 12px; padding: 14px 20px; }
            button { min-width: 48px; min-height: 44px; padding: 8px 14px; background: #1a2438; color: #eef4ff; border: 1px solid #35476a; border-radius: 8px; }
            .scrim-modal { position: fixed; inset: 0; z-index: 10; background: rgba(4, 7, 14, 0.78); pointer-events: auto; }
            .modal-sheet { position: fixed; top: 20px; left: 20px; right: 20px; bottom: 20px; z-index: 20; background: #10182a; border: 1px solid #35476a; border-radius: 14px; padding: 28px; display: flex; flex-direction: column; gap: 12px; }
        </style></head><body>
            <div class="topbar"><button id="topbar-home" type="button">Home</button><button id="topbar-cart" type="button">Cart</button></div>
            <div class="scrim-modal"></div>
            <div class="modal-sheet">
                <h2>Delete session?</h2>
                <button id="modal-cancel" type="button">Cancel</button>
                <button id="modal-confirm" type="button">Confirm</button>
            </div>
        </body></html>"""

        overlap_html = """<!doctype html><html><head><style>
            body { margin: 0; background: #0c1220; color: #eef4ff; font: 15px/1.4 sans-serif; position: relative; }
            button { background: #1a2438; color: #eef4ff; border: 1px solid #35476a; border-radius: 8px; padding: 10px 16px; }
            .big-btn { position: absolute; left: 40px; top: 120px; min-width: 160px; min-height: 44px; z-index: 1; }
            .pull-tab { position: absolute; left: 160px; top: 112px; min-width: 44px; min-height: 28px; z-index: 2; padding: 4px 6px; }
        </style></head><body>
            <button id="big-btn" class="big-btn" type="button">Big button</button>
            <button id="pull-tab" class="pull-tab" type="button">Tab</button>
        </body></html>"""

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                body = {
                    "/drawer": drawer_html,
                    "/modal": modal_html,
                    "/overlap": overlap_html,
                }.get(self.path, "<!doctype html><html><body>404</body></html>").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        base_url = f"http://127.0.0.1:{srv.server_port}"
        try:
            with TemporaryDirectory() as td:
                root = Path(td)

                # 1. Opaque slide-over drawer + scrim over underlying header/footer buttons
                drawer_samples = capture_screens(
                    f"{base_url}/drawer", root / "drawer", cfg, [(1280, 800, False)], settle_s=0.3,
                )
                self.assertEqual(
                    len(drawer_samples), 1,
                    [e for e in drawer_samples],
                )
                drawer_m = drawer_samples[0].dom_metrics
                self.assertEqual(
                    drawer_m.get("overlapCount", 0), 0,
                    f"drawer: expected 0 overlaps, got {drawer_m.get('overlapCount')}: {drawer_m.get('overlaps')}",
                )

                # 2. Modal + backdrop scrim over underlying header buttons
                modal_samples = capture_screens(
                    f"{base_url}/modal", root / "modal", cfg, [(1280, 800, False)], settle_s=0.3,
                )
                modal_m = modal_samples[0].dom_metrics
                self.assertEqual(
                    modal_m.get("overlapCount", 0), 0,
                    f"modal: expected 0 overlaps, got {modal_m.get('overlapCount')}: {modal_m.get('overlaps')}",
                )

                # 3. Two unoccluded same-layer buttons partially overlapping -> must still fail
                overlap_samples = capture_screens(
                    f"{base_url}/overlap", root / "overlap", cfg, [(1280, 800, False)], settle_s=0.3,
                )
                overlap_m = overlap_samples[0].dom_metrics
                self.assertGreaterEqual(
                    overlap_m.get("overlapCount", 0), 1,
                    f"expected >= 1 same-layer overlap, got {overlap_m.get('overlapCount')}: {overlap_m.get('overlaps')}",
                )
                pair_text = " ".join(
                    f"{o.get('a')}>{o.get('b')}" for o in (overlap_m.get("overlaps") or [])
                )
                self.assertIn("big-btn", pair_text)
                self.assertIn("pull-tab", pair_text)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_parse_foldable_and_tablet_viewport_presets(self):
        self.assertEqual(
            parse_viewports("fold-cover,fold-inner,tablet,tablet-landscape,desktop"),
            [
                (374, 844, True),
                (768, 720, True),
                (820, 1180, True),
                (1024, 768, False),
                (1280, 800, False),
            ],
        )
        self.assertEqual(
            parse_viewports("foldable-tablet"),
            [
                (374, 844, True),
                (768, 720, True),
                (820, 1180, True),
                (1024, 768, False),
                (1280, 800, False),
            ],
        )
        # Deduplicates overlapping presets and explicit dimensions in order
        self.assertEqual(
            parse_viewports("foldable,374x844,tablet-portrait,820x1180"),
            [(374, 844, True), (820, 1180, True)],
        )
        with self.assertRaises(ValueError):
            parse_viewports("not-a-viewport")

    def test_tier1_dom_element_level_overflow_and_clipping_reports(self):
        with TemporaryDirectory() as td:
            p = _make_png(Path(td) / "s.png")
            ctx = GateContext(config=GateConfig())
            plug = Tier1DomPlugin()
            base = {
                "docOverflowX": 0,
                "overlapCount": 0,
                "clippedCount": 0,
                "verticalClippedCount": 0,
                "flexShrinkCount": 0,
                "modalIssueCount": 0,
                "modalLowApcaCount": 0,
                "sub24Count": 0,
                "lowApcaCount": 0,
                "emojiCount": 0,
                "consoleErrorCount": 0,
            }

            s_ovf = ScreenSample(
                "ovf",
                "ovf",
                (374, 844),
                p,
                p,
                {
                    **base,
                    "docOverflowX": 126,
                    "overflowCount": 1,
                    "overflowSample": [{"el": "div#wide-card.panel", "right": 500, "vw": 374, "overflowPx": 126}],
                },
            )
            r_ovf = plug.run(s_ovf, ctx)
            self.assertEqual(r_ovf.verdict, "FAIL")
            self.assertTrue(any("div#wide-card.panel" in f and "+126px" in f for f in r_ovf.findings), r_ovf.findings)

            s_hclip = ScreenSample(
                "hclip",
                "hclip",
                (374, 844),
                p,
                p,
                {
                    **base,
                    "clippedCount": 1,
                    "clippedSample": [{"el": 'button#run-btn("Run Check")', "scrollW": 140, "clientW": 72}],
                },
            )
            r_hclip = plug.run(s_hclip, ctx)
            self.assertEqual(r_hclip.verdict, "FAIL")
            self.assertTrue(any("button#run-btn" in f and "140>72px" in f for f in r_hclip.findings), r_hclip.findings)

            s_flex_x = ScreenSample(
                "flexx",
                "flexx",
                (768, 720),
                p,
                p,
                {
                    **base,
                    "flexShrinkCount": 1,
                    "flexShrinkSample": [{"el": "button#tab-backlog", "axis": "x", "scrollW": 128, "clientW": 60, "flexShrink": 1}],
                },
            )
            r_flex_x = plug.run(s_flex_x, ctx)
            self.assertEqual(r_flex_x.verdict, "FAIL")
            self.assertTrue(any("button#tab-backlog" in f and "axis=x" in f and "128>60px" in f for f in r_flex_x.findings), r_flex_x.findings)

    def test_live_chromium_foldable_tablet_overflow_clipping_and_flex_shrink_gate(self):
        from ui_gate.capture import capture_screens

        cfg = GateConfig()
        require_chromium(self, cfg, category="tier1-dom-cdp")

        clean_html = """<!doctype html><html><head><meta name="viewport" content="width=device-width, initial-scale=1"><style>
            * { box-sizing: border-box; }
            body { margin: 0; padding: 14px; background: #0c1220; color: #eef4ff; font: 15px/1.45 sans-serif; }
            .toolbar { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
            .toolbar button { flex: 0 0 auto; min-height: 44px; padding: 8px 14px; background: #18233a; color: #eef4ff; border: 1px solid #35476a; border-radius: 8px; }
            .card { background: #131c31; border: 1px solid #2b3a55; border-radius: 10px; padding: 12px; overflow-wrap: anywhere; }
        </style></head><body>
            <div class="toolbar">
                <button id="btn-tasks" type="button">Backlog Queue</button>
                <button id="btn-audit" type="button">Audit Trail</button>
            </div>
            <div class="card">
                <h1>Responsive Panel</h1>
                <p>Clean wrapping content across foldable cover, unfolded inner, portrait tablet, and landscape tablet widths.</p>
            </div>
        </body></html>"""

        # Clean on 1280px desktop, but breaks on foldable (374px) and narrow tablet widths:
        # 1) #wide-strip overflows 374px viewport horizontally
        # 2) #vclip-summary clips vertically inside overflow:hidden
        # 3) #flex-crushed-btn flex-shrinks horizontally below its text width in a constrained flex row
        broken_html = """<!doctype html><html><head><meta name="viewport" content="width=device-width, initial-scale=1"><style>
            * { box-sizing: border-box; }
            body { margin: 0; padding: 12px; background: #0c1220; color: #eef4ff; font: 15px/1.4 sans-serif; }
            #wide-strip { width: 520px; padding: 10px; background: #18233a; margin-bottom: 10px; }
            #vclip-summary { height: 18px; overflow-y: hidden; background: #131c31; margin-bottom: 10px; }
            .row { display: flex; width: 220px; gap: 6px; }
            .row button { min-height: 44px; padding: 6px 8px; background: #18233a; color: #eef4ff; border: 1px solid #35476a; white-space: nowrap; }
            #fixed-sib { flex: 0 0 150px; }
            #flex-crushed-btn { flex: 1 1 60px; min-width: 0; overflow: hidden; }
        </style></head><body>
            <div id="wide-strip">Wide unscrollable table header exceeding narrow foldable width</div>
            <div id="vclip-summary">First line of task status<br>Second clipped line hidden below fold</div>
            <div class="row">
                <button id="fixed-sib" type="button">Primary Action</button>
                <button id="flex-crushed-btn" type="button">Configure Deployment Pipeline</button>
            </div>
        </body></html>"""

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                body = (clean_html if self.path == "/clean" else broken_html).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        base_url = f"http://127.0.0.1:{srv.server_port}"
        try:
            with TemporaryDirectory() as td:
                root = Path(td)
                plug = Tier1DomPlugin()
                ctx = GateContext(config=cfg)

                clean_vps = parse_viewports("fold-cover,fold-inner,tablet,tablet-landscape")
                clean_samples = capture_screens(
                    f"{base_url}/clean", root / "clean", cfg, clean_vps, settle_s=0.25,
                )
                self.assertEqual(len(clean_samples), 4)
                for s in clean_samples:
                    r = plug.run(s, ctx)
                    self.assertEqual(r.verdict, "PASS", f"{s.slug}: {r.findings} metrics={s.dom_metrics}")
                    self.assertEqual(s.dom_metrics.get("docOverflowX"), 0)
                    self.assertEqual(s.dom_metrics.get("clippedCount"), 0)
                    self.assertEqual(s.dom_metrics.get("verticalClippedCount"), 0)
                    self.assertEqual(s.dom_metrics.get("flexShrinkCount"), 0)

                bad_samples = capture_screens(
                    f"{base_url}/broken", root / "broken", cfg, parse_viewports("fold-cover"), settle_s=0.25,
                )
                bad_m = bad_samples[0].dom_metrics
                bad_res = plug.run(bad_samples[0], ctx)
                self.assertEqual(bad_res.verdict, "FAIL")
                self.assertGreater(bad_m.get("docOverflowX", 0), 0)
                self.assertTrue(
                    any("wide-strip" in str(item.get("el", "")) for item in (bad_m.get("overflowSample") or [])),
                    bad_m.get("overflowSample"),
                )
                self.assertGreaterEqual(bad_m.get("verticalClippedCount", 0), 1)
                self.assertGreaterEqual(bad_m.get("clippedCount", 0), 1)
                self.assertGreaterEqual(bad_m.get("flexShrinkCount", 0), 1)
                joined = " ".join(bad_res.findings)
                self.assertIn("wide-strip", joined)
                self.assertIn("vclip-summary", joined)
                self.assertIn("flex-crushed-btn", joined)
        finally:
            srv.shutdown()
            srv.server_close()



if __name__ == "__main__":
    unittest.main()
