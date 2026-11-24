"""Unit & integration tests for ui-gate (zero external network or GPU required)."""
from __future__ import annotations

import http.server
import json
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from ui_gate.capture import _apply_auth_query, parse_viewports
from ui_gate.config import GateConfig
from ui_gate.core import GateContext, ScreenSample, TierRegistry, TierResult, aggregate_verdict, run_pipeline
from ui_gate.tiers.tier1_dom import Tier1DomPlugin, apca_lc
from ui_gate.tiers.tier2_pixels import Tier2PixelsPlugin, compute_pixel_metrics
from ui_gate.tiers.tier3_systemone import Tier3SystemOnePlugin, classify_verdict
from ui_gate.tiers.tier4_vlm import Tier4VlmPlugin, judge_pairwise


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
        import shutil
        from ui_gate.capture import capture_screens

        cfg = GateConfig()
        if not shutil.which(cfg.chromium_bin):
            self.skipTest("Chromium binary not installed")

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
        from ui_gate.tiers.tier1_dom import build_tier1_dom_probe_js

        js = build_tier1_dom_probe_js()
        self.assertIn("visibleClipRect", js)
        self.assertIn("isClippedOverflow", js)
        self.assertIn("a.vr.right", js)

    def test_tier1_console_error_gate_and_live_capture(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import shutil
        from ui_gate.capture import capture_screens

        # Deterministic unit verdict on consoleErrorCount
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
            self.assertTrue(any("console/page error" in f for f in res.findings))

            # Allowed threshold honors config
            res_ok = plugin.run(bad, GateContext(config=GateConfig(max_console_errors=1)))
            self.assertEqual(res_ok.verdict, "PASS")

        # Live headless Chromium capture verifies real console.error & uncaught exception capture
        cfg = GateConfig()
        if not shutil.which(cfg.chromium_bin):
            self.skipTest("Chromium not installed")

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


if __name__ == "__main__":
    unittest.main()
