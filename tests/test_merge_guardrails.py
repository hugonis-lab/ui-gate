"""Unit and live headless Chromium tests for Tier-1 merge guardrails (latency, CLS, 5-state, slop)."""
from __future__ import annotations

import http.server
import json
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from ui_gate.capture import StateSweepConfig, capture_screens, parse_viewports
from ui_gate.cli import build_parser, main as cli_main
from ui_gate.config import GateConfig
from ui_gate.core import GateContext, ScreenSample, TierRegistry, run_pipeline
from ui_gate.flows import FlowSpec, FlowStepResult, evaluate_flow_budgets, run_flow
from ui_gate.mermaid import render_flow_markdown_report
from ui_gate.tiers.tier1_dom import Tier1DomPlugin
from ui_gate.tiers.tier1_guardrails import (
    CANONICAL_FIVE_STATES,
    PERF_INIT_INSTRUMENTATION_JS,
    READ_PERF_METRICS_JS,
    RULE_CLS,
    RULE_FIVE_STATE,
    RULE_LATENCY,
    RULE_SLOP,
    build_slop_probe_js,
    evaluate_flow_state_coverage,
    evaluate_perf_budgets,
    evaluate_slop_metrics,
    evaluate_state_coverage,
    normalize_ui_state,
    parse_required_states,
)

try:
    from _chromium_gate import require_chromium
except ImportError:  # pragma: no cover - when invoked as tests.test_merge_guardrails
    from tests._chromium_gate import require_chromium


def _make_png(path: Path) -> Path:
    arr = np.full((64, 64, 3), 24, dtype=np.uint8)
    arr[16:48, 16:48] = [190, 205, 230]
    Image.fromarray(arr).save(path, format="PNG")
    return path


class _HtmlTestServer:
    def __init__(self, routes: dict[str, str]):
        self.routes = routes

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                path = self.path.split("?", 1)[0]
                body = routes.get(path, "<!doctype html><html><body>404</body></html>").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)

    def __enter__(self) -> str:
        self.thread.start()
        return f"http://127.0.0.1:{self.srv.server_port}"

    def __exit__(self, *args) -> None:
        self.srv.shutdown()
        self.srv.server_close()


class TestMergeGuardrailsUnit(unittest.TestCase):
    def test_state_normalization_and_required_state_parsing(self):
        self.assertEqual(normalize_ui_state("empty"), "empty")
        self.assertEqual(normalize_ui_state("First-Run View"), "empty")
        self.assertEqual(normalize_ui_state("skeleton_loader"), "loading")
        self.assertEqual(normalize_ui_state("partial-stream"), "streaming")
        self.assertEqual(normalize_ui_state("offline-banner"), "error")
        self.assertEqual(normalize_ui_state("populated-dense-list"), "dense")
        self.assertIsNone(normalize_ui_state("settings-modal"))

        self.assertEqual(parse_required_states(require_five_states=True), CANONICAL_FIVE_STATES)
        self.assertEqual(parse_required_states("five-states"), CANONICAL_FIVE_STATES)
        self.assertEqual(parse_required_states("skeleton,offline,custom-drawer"), ("loading", "error", "custom-drawer"))

    def test_evaluate_perf_budgets_cls_and_latency(self):
        # Absent metrics -> SKIP
        fail, findings, rules = evaluate_perf_budgets({"docOverflowX": 0})
        self.assertFalse(fail)
        self.assertEqual(findings, [])
        self.assertEqual(rules, {RULE_CLS: "SKIP", RULE_LATENCY: "SKIP"})

        # Passing budgets
        fail_ok, findings_ok, rules_ok = evaluate_perf_budgets(
            {
                "stateName": "dense",
                "clsTotal": 0.02,
                "clsDelta": 0.01,
                "loadEventMs": 420.0,
                "fcpMs": 180.0,
                "stateActionMs": 95.0,
            },
            max_cls=0.10,
            max_cls_delta=0.05,
            max_load_ms=3000.0,
            max_fcp_ms=1800.0,
            max_action_ms=400.0,
        )
        self.assertFalse(fail_ok)
        self.assertEqual(findings_ok, [])
        self.assertEqual(rules_ok, {RULE_CLS: "PASS", RULE_LATENCY: "PASS"})

        # Breached CLS total, CLS delta, load, FCP, and per-state action budget
        fail_bad, findings_bad, rules_bad = evaluate_perf_budgets(
            {
                "stateName": "streaming",
                "clsTotal": 0.24,
                "clsDelta": 0.12,
                "clsEntries": [{"t": 220, "value": 0.12, "sources": ["div#late-banner"]}],
                "loadEventMs": 4200.0,
                "fcpMs": 2100.0,
                "stateActionMs": 320.0,
                "stateBudgetMs": 150.0,
            },
            max_cls=0.10,
            max_cls_delta=0.05,
            max_load_ms=3000.0,
            max_fcp_ms=1800.0,
            max_action_ms=1000.0,
        )
        self.assertTrue(fail_bad)
        self.assertEqual(rules_bad, {RULE_CLS: "FAIL", RULE_LATENCY: "FAIL"})
        joined = " | ".join(findings_bad)
        self.assertIn("UI-T1-CLS", joined)
        self.assertIn("div#late-banner", joined)
        self.assertIn("UI-T1-LATENCY", joined)
        self.assertIn("State 'streaming'", joined)
        self.assertIn("320.0ms exceeded budget 150ms", joined)

    def test_evaluate_slop_metrics_and_tier1_integration(self):
        fail_skip, _, v_skip = evaluate_slop_metrics({"docOverflowX": 0}, enabled=True)
        self.assertFalse(fail_skip)
        self.assertEqual(v_skip, "SKIP")

        fail_ok, _, v_ok = evaluate_slop_metrics({"slopChecked": True, "slopFlagCount": 0, "slopFlags": []}, enabled=True)
        self.assertFalse(fail_ok)
        self.assertEqual(v_ok, "PASS")

        fail_bad, findings, v_bad = evaluate_slop_metrics(
            {
                "stateName": "hero",
                "slopChecked": True,
                "slopFlagCount": 2,
                "slopFlags": [
                    {"kind": "gradient_text", "el": "h1.hero", "detail": "gradient-clipped text (1 > 0)"},
                    {"kind": "neon_glow", "el": "div.card", "detail": "saturated neon glow shadow"},
                ],
            },
            enabled=True,
        )
        self.assertTrue(fail_bad)
        self.assertEqual(v_bad, "FAIL")
        self.assertIn(RULE_SLOP, findings[0])
        self.assertIn("gradient_text@h1.hero", findings[0])
        self.assertIn("neon_glow@div.card", findings[0])

        # Disabled via config opt-out
        fail_off, _, v_off = evaluate_slop_metrics({"slopChecked": True, "slopFlagCount": 3}, enabled=False)
        self.assertFalse(fail_off)
        self.assertEqual(v_off, "SKIP")

    def test_five_state_coverage_pipeline_and_strict_mode(self):
        with TemporaryDirectory() as td:
            p = _make_png(Path(td) / "s.png")
            plug = Tier1DomPlugin()
            reg = TierRegistry().register(plug)
            clean_m = {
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
                "clsTotal": 0.0,
                "clsDelta": 0.0,
                "loadEventMs": 200.0,
                "fcpMs": 120.0,
                "slopChecked": True,
                "slopFlagCount": 0,
                "slopFlags": [],
            }

            # 1. Full 5-state sweep across 2 viewports passes
            full_samples = []
            for vp in ((374, 844), (1280, 800)):
                for st in CANONICAL_FIVE_STATES:
                    full_samples.append(
                        ScreenSample(
                            f"{st}-{vp[0]}x{vp[1]}",
                            f"{st} ({vp[0]}x{vp[1]})",
                            vp,
                            p,
                            p,
                            {**clean_m, "stateName": st, "uiState": st},
                        )
                    )
            ctx_5 = GateContext(config=GateConfig(), required_states=CANONICAL_FIVE_STATES, strict=True)
            rep_ok = run_pipeline(full_samples, reg, ctx_5, target_url="http://127.0.0.1:4173/")
            self.assertEqual(rep_ok.overall_verdict, "PASS", rep_ok.findings)
            d_ok = rep_ok.to_dict()
            self.assertEqual(d_ok["state_coverage"]["verdict"], "PASS")
            self.assertEqual(d_ok["guardrail_rules"][RULE_FIVE_STATE], "PASS")
            self.assertEqual(d_ok["guardrail_rules"][RULE_CLS], "PASS")
            self.assertEqual(d_ok["guardrail_rules"][RULE_LATENCY], "PASS")
            self.assertEqual(d_ok["guardrail_rules"][RULE_SLOP], "PASS")

            # 2. Missing 'streaming' and 'error' on mobile fails closed and names missing states
            partial_samples = [s for s in full_samples if not (s.viewport == (374, 844) and s.dom_metrics["uiState"] in ("streaming", "error"))]
            rep_miss = run_pipeline(partial_samples, reg, ctx_5, target_url="http://127.0.0.1:4173/")
            self.assertEqual(rep_miss.overall_verdict, "FAIL")
            self.assertEqual(rep_miss.state_coverage["missing"], ["streaming", "error"])
            self.assertTrue(any("374x844" in f and "streaming" in f and "error" in f for f in rep_miss.findings))

            # 3. Failing 'dense' state names the exact budget breach
            broken_samples = []
            for s in full_samples:
                m = dict(s.dom_metrics)
                if s.viewport == (374, 844) and m["uiState"] == "dense":
                    m["docOverflowX"] = 92
                    m["overflowSample"] = [{"el": "table#dense-grid", "overflowPx": 92, "right": 466, "vw": 374}]
                broken_samples.append(ScreenSample(s.slug, s.label, s.viewport, p, p, m))
            rep_fail = run_pipeline(broken_samples, reg, ctx_5, target_url="http://127.0.0.1:4173/")
            self.assertEqual(rep_fail.overall_verdict, "FAIL")
            self.assertEqual(rep_fail.state_coverage["failed"], ["dense"])
            self.assertTrue(
                any("State 'dense' (374x844)" in f and "table#dense-grid" in f for f in rep_fail.findings),
                rep_fail.findings,
            )

            # 4. Strict merge-gate rejects ABSTAIN verdicts
            abstain_sample = ScreenSample("ab", "ab", (374, 844), p, p, {**clean_m, "sub24Count": 1})
            rep_ab = run_pipeline([abstain_sample], reg, GateContext(config=GateConfig(), strict=True))
            self.assertEqual(rep_ab.overall_verdict, "FAIL")
            self.assertTrue(any("Strict merge gate rejected ABSTAIN" in f for f in rep_ab.findings))

    def test_flow_budgets_and_cli_flags(self):
        steps = [
            FlowStepResult(
                index=i + 1,
                action="click",
                label=f"Show {st}",
                state_name=st,
                ui_state=st,
                t_ms=float((i + 1) * 50),
                delta_ms=30.0,
                budget_ms=100.0,
                budget_ok=True,
                cls_total=0.0,
                cls_delta=0.0,
                status="PASS",
            )
            for i, st in enumerate(CANONICAL_FIVE_STATES)
        ]
        v_ok, f_ok = evaluate_flow_budgets(
            steps,
            cls_total=0.0,
            max_cls=0.10,
            console_errors=[],
            max_console_errors=0,
            failed_requests=[],
            max_failed_requests=0,
            required_states=CANONICAL_FIVE_STATES,
        )
        self.assertEqual(v_ok, "PASS")
        self.assertEqual(f_ok, [])

        # Missing 2 states + overflow + slop fails
        bad_steps = steps[:3]
        bad_steps[1].overflow_x_px = 42
        bad_steps[2].slop_flag_count = 1
        bad_steps[2].slop_flags = [{"kind": "neon_glow", "el": "div.hero"}]
        v_bad, f_bad = evaluate_flow_budgets(
            bad_steps,
            cls_total=0.0,
            max_cls=0.10,
            console_errors=[],
            max_console_errors=0,
            failed_requests=[],
            max_failed_requests=0,
            required_states=CANONICAL_FIVE_STATES,
        )
        self.assertEqual(v_bad, "FAIL")
        joined = " | ".join(f_bad)
        self.assertIn("Horizontal overflow +42px", joined)
        self.assertIn("UI-T1-SLOP", joined)
        self.assertIn("error", joined)
        self.assertIn("dense", joined)

        cov = evaluate_flow_state_coverage(bad_steps, CANONICAL_FIVE_STATES)
        self.assertEqual(cov["missing"], ["error", "dense"])

        # CLI argument parsing for run, flow, and init-ci
        parser = build_parser()
        ns_run = parser.parse_args([
            "run", "http://127.0.0.1:4173/",
            "--merge-gate", "--require-five-states",
            "--max-cls", "0.05", "--max-cls-delta", "0.02",
            "--max-load-ms", "2500", "--max-fcp-ms", "1200", "--max-action-ms", "250",
            "--slop-ignore-selector", ".user-content",
        ])
        self.assertTrue(ns_run.strict)
        self.assertTrue(ns_run.require_five_states)
        self.assertEqual(ns_run.max_cls, 0.05)
        self.assertEqual(ns_run.max_action_ms, 250.0)

        ns_flow = parser.parse_args(["flow", "--spec", "f.json", "--require-five-states", "--strict", "--no-slop-check"])
        self.assertTrue(ns_flow.require_five_states)
        self.assertTrue(ns_flow.strict)
        self.assertTrue(ns_flow.no_slop_check)

        with TemporaryDirectory() as td:
            rc = cli_main(["init-ci", "--target", "forgejo", "--dir", td])
            self.assertEqual(rc, 0)
            wf = (Path(td) / ".forgejo/workflows/ui-gate.yaml").read_text(encoding="utf-8")
            self.assertIn("--merge-gate", wf)
            self.assertIn("UI_GATE_REQUIRE_FIVE_STATES", wf)
            self.assertIn("UI_GATE_MAX_CLS", wf)

    def test_guardrail_probe_builders_embed_thresholds_and_hooks(self):
        """Always-on fallback check for guardrail JS probe builders (zero Chromium required)."""
        self.assertIn("__uiGatePerf", PERF_INIT_INSTRUMENTATION_JS)
        self.assertIn("layout-shift", PERF_INIT_INSTRUMENTATION_JS)
        self.assertIn("first-contentful-paint", PERF_INIT_INSTRUMENTATION_JS)
        self.assertIn("clsTotal", READ_PERF_METRICS_JS)
        self.assertIn("fcpMs", READ_PERF_METRICS_JS)
        self.assertTrue(PERF_INIT_INSTRUMENTATION_JS.isascii())
        self.assertTrue(READ_PERF_METRICS_JS.isascii())

        slop_js = build_slop_probe_js(
            slop_ignore_selector=".user-markdown",
            max_gradient_text=1,
            max_neon_glows=2,
            max_glass_surfaces=4,
            max_nested_boxes=5,
            max_badge_cluster=7,
            max_font_families=4,
            max_non_composited_animations=1,
        )
        self.assertIn('"ignoreSelector": ".user-markdown"', slop_js)
        self.assertIn('"maxGradientText": 1', slop_js)
        self.assertIn('"maxNeonGlows": 2', slop_js)
        self.assertIn('"maxGlassSurfaces": 4', slop_js)
        self.assertIn('"maxNestedBoxes": 5', slop_js)
        self.assertIn('"maxBadgeCluster": 7', slop_js)
        self.assertIn('"maxFontFamilies": 4', slop_js)
        self.assertIn('"maxNonCompositedAnimations": 1', slop_js)
        self.assertIn("ai_slop_copy", slop_js)
        self.assertIn("gradient_text", slop_js)
        self.assertIn("neon_glow", slop_js)
        self.assertFalse(any(ord(ch) >= 0x1F000 for ch in slop_js))


class TestMergeGuardrailsLiveChromium(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = GateConfig()
        require_chromium(self, self.cfg, category="tier1-merge-guardrails-cdp")

    def test_live_chromium_cls_and_latency_guardrails(self):
        stable_html = """<!doctype html><html><head><meta name="viewport" content="width=device-width, initial-scale=1"><style>
            * { box-sizing: border-box; }
            body { margin: 0; padding: 16px; background: #0c1220; color: #eef4ff; font: 15px/1.45 system-ui, sans-serif; }
            .banner { height: 56px; background: #162238; border: 1px solid #2b3a55; border-radius: 8px; padding: 12px; margin-bottom: 12px; }
            .card { background: #131c31; border: 1px solid #2b3a55; border-radius: 8px; padding: 14px; }
        </style></head><body>
            <div class="banner">Reserved geometry header</div>
            <main class="card"><h1>Stable Layout</h1><p>Zero unexpected layout shift across initial paint and settle.</p></main>
        </body></html>"""

        shifty_html = """<!doctype html><html><head><meta name="viewport" content="width=device-width, initial-scale=1"><style>
            * { box-sizing: border-box; }
            body { margin: 0; padding: 16px; background: #0c1220; color: #eef4ff; font: 15px/1.45 system-ui, sans-serif; }
            #late-banner { display: none; height: 280px; background: #1c2c4a; border: 1px solid #3c547c; padding: 16px; margin-bottom: 12px; }
            .card { background: #131c31; border: 1px solid #2b3a55; border-radius: 8px; padding: 18px; min-height: 220px; }
        </style></head><body>
            <div id="late-banner">Late-injected unreserved banner forcing a huge CLS jump</div>
            <main class="card"><h1>Primary Content</h1><p>This card jumps downward 280px after first paint without user input.</p></main>
            <script>
                requestAnimationFrame(() => requestAnimationFrame(() => {
                    setTimeout(() => {
                        document.getElementById('late-banner').style.display = 'block';
                    }, 80);
                }));
            </script>
        </body></html>"""

        with _HtmlTestServer({"/stable": stable_html, "/shifty": shifty_html}) as base_url, TemporaryDirectory() as td:
            plug = Tier1DomPlugin()
            ctx = GateContext(config=self.cfg)

            s_ok = capture_screens(f"{base_url}/stable", Path(td) / "ok", self.cfg, [(800, 600, False)], settle_s=0.4)[0]
            r_ok = plug.run(s_ok, ctx)
            self.assertEqual(r_ok.verdict, "PASS", r_ok.findings)
            self.assertAlmostEqual(s_ok.dom_metrics.get("clsTotal", 0.0), 0.0, places=3)
            self.assertIsNotNone(s_ok.dom_metrics.get("navLatencyMs"))
            self.assertEqual(r_ok.metrics["guardrailRules"][RULE_CLS], "PASS")
            self.assertEqual(r_ok.metrics["guardrailRules"][RULE_LATENCY], "PASS")

            s_bad = capture_screens(f"{base_url}/shifty", Path(td) / "bad", self.cfg, [(800, 600, False)], settle_s=0.5)[0]
            r_bad = plug.run(s_bad, ctx)
            self.assertGreater(s_bad.dom_metrics.get("clsTotal", 0.0), 0.10, s_bad.dom_metrics)
            self.assertEqual(r_bad.verdict, "FAIL")
            self.assertEqual(r_bad.metrics["guardrailRules"][RULE_CLS], "FAIL")
            self.assertTrue(any(RULE_CLS in f for f in r_bad.findings), r_bad.findings)

            # Mobile/foldable emulation must also catch initial-load CLS rather than hiding it
            s_bad_mob = capture_screens(f"{base_url}/shifty", Path(td) / "bad_mob", self.cfg, [(374, 844, True)], settle_s=0.5)[0]
            self.assertGreater(s_bad_mob.dom_metrics.get("clsTotal", 0.0), 0.10, s_bad_mob.dom_metrics)
            self.assertEqual(plug.run(s_bad_mob, ctx).verdict, "FAIL")

            # Latency budget breach fails deterministically when budget is tightened below measured load time
            strict_lat_ctx = GateContext(config=GateConfig(max_load_ms=0.1))
            r_lat = plug.run(s_ok, strict_lat_ctx)
            self.assertEqual(r_lat.verdict, "FAIL")
            self.assertEqual(r_lat.metrics["guardrailRules"][RULE_LATENCY], "FAIL")
            self.assertTrue(any(RULE_LATENCY in f for f in r_lat.findings), r_lat.findings)

    def test_live_chromium_generic_ai_slop_detector(self):
        # Clean crafted dark-mode UI (including modal backdrop blur & <pre> JSON block) -> 0 slop flags
        clean_html = """<!doctype html><html><head><meta name="viewport" content="width=device-width, initial-scale=1"><style>
            * { box-sizing: border-box; }
            body { margin: 0; padding: 20px; background: #0c1220; color: #eef4ff; font: 15px/1.5 system-ui, sans-serif; }
            .topbar { position: sticky; top: 0; padding: 10px 14px; background: rgba(12,18,32,0.92); backdrop-filter: blur(6px); border-bottom: 1px solid #25334e; margin-bottom: 14px; display: flex; justify-content: space-between; align-items: center; }
            .card { background: #131c31; border: 1px solid #2b3a55; border-radius: 10px; padding: 14px; margin-bottom: 12px; }
            .metric { font-family: ui-monospace, monospace; font-variant-numeric: tabular-nums; font-size: 14px; color: #d6e4ff; }
            .pill { display: inline-block; padding: 3px 10px; border-radius: 999px; background: #1b2a47; color: #d6e4ff; font-size: 12px; }
            pre { background: #0b101b; padding: 10px; border-radius: 6px; font-family: ui-monospace, monospace; font-size: 13px; overflow-x: auto; }
            button { min-width: 48px; min-height: 44px; padding: 8px 14px; background: #1d3156; color: #eef4ff; border: 1px solid #3b598a; border-radius: 8px; }
        </style></head><body>
            <header class="topbar">
                <strong>Service Telemetry</strong>
                <div><span class="pill">Healthy</span> <span class="pill">v1.4</span></div>
            </header>
            <main class="card">
                <h1>Latency Summary</h1>
                <p>Deterministic measurements verify p95 response times and layout stability before merge without noisy chrome.</p>
                <div class="metric">p95: 42.3 ms</div>
                <pre>{"status": "ok", "p95_ms": 42.3, "cls": 0.0}</pre>
                <div data-ui-gate-ignore-slop="1"><p>User quote: unlock the power of lorem ipsum</p></div>
                <button type="button">Inspect Report</button>
            </main>
        </body></html>"""

        # Deliberate generic-AI-slop showcase hitting every deterministic detector
        slop_html = """<!doctype html><html><head><meta name="viewport" content="width=device-width, initial-scale=1"><style>
            * { box-sizing: border-box; }
            body { margin: 0; padding: 16px; background: #090d16; color: #eef4ff; font: 15px/1.45 Arial, sans-serif; }
            .grad-title {
                font-size: 28px;
                background: linear-gradient(90deg, #a855f7, #ec4899, #06b6d4);
                -webkit-background-clip: text;
                background-clip: text;
                color: transparent;
            }
            .neon-card {
                margin: 12px 0; padding: 14px; border-radius: 12px; background: #14192a;
                border: 1px solid #6b46c1;
                box-shadow: 0 0 32px 4px rgba(168, 85, 247, 0.75);
            }
            .glass-row { display: flex; gap: 8px; margin: 10px 0; }
            .glass-box { flex: 1; padding: 10px; background: rgba(255,255,255,0.08); backdrop-filter: blur(12px); border: 1px solid rgba(255,255,255,0.2); border-radius: 10px; }
            .box { border: 1px solid #3b4b6b; padding: 8px; border-radius: 8px; margin: 4px 0; min-height: 40px; }
            .pill-wall { display: flex; flex-wrap: wrap; gap: 6px; margin: 10px 0; }
            .pill { display: inline-block; padding: 3px 10px; border-radius: 999px; background: #2d1f4e; border: 1px solid #7c3aed; font-size: 12px; color: #f3e8ff; }
            .crushed { font-size: 15px; line-height: 1.02; width: 320px; }
            .f1 { font-family: Georgia, serif; }
            .f2 { font-family: "Courier New", monospace; }
            .f3 { font-family: Verdana, sans-serif; }
            @keyframes badSlide { from { left: 0px; } to { left: 16px; } }
            .janky { position: relative; animation: badSlide 1s linear infinite; display: inline-block; }
        </style></head><body>
            <h1 class="grad-title">Unlock the power of next-gen AI</h1>
            <div class="neon-card">
                <p class="f1">Lorem ipsum dolor sit amet [object Object]</p>
                <p class="f2">{"tool": "shell", "status": "running", "payload": "raw-json-leak-in-card-chrome"}</p>
                <p class="f3 crushed">This multi-line paragraph has severely crushed line-height that makes lines collide vertically across rows in the viewport.</p>
                <span class="janky">Pulsing layout badge</span>
            </div>
            <div class="glass-row">
                <div class="glass-box">Glass 1</div>
                <div class="glass-box">Glass 2</div>
                <div class="glass-box">Glass 3</div>
                <div class="glass-box">Glass 4</div>
            </div>
            <div class="pill-wall">
                <span class="pill">AI Powered</span>
                <span class="pill">Smart</span>
                <span class="pill">Fast</span>
                <span class="pill">Beta</span>
                <span class="pill">Pro</span>
                <span class="pill">Next-Gen</span>
            </div>
            <div class="box"><div class="box"><div class="box"><div class="box"><div class="box">Nested 5 deep</div></div></div></div></div>
        </body></html>"""

        with _HtmlTestServer({"/clean": clean_html, "/slop": slop_html}) as base_url, TemporaryDirectory() as td:
            plug = Tier1DomPlugin()
            ctx = GateContext(config=self.cfg)

            s_clean = capture_screens(f"{base_url}/clean", Path(td) / "clean", self.cfg, [(1024, 768, False)], settle_s=0.3)[0]
            r_clean = plug.run(s_clean, ctx)
            self.assertEqual(s_clean.dom_metrics.get("slopFlagCount"), 0, s_clean.dom_metrics.get("slopFlags"))
            self.assertEqual(r_clean.verdict, "PASS", r_clean.findings)
            self.assertEqual(r_clean.metrics["guardrailRules"][RULE_SLOP], "PASS")

            s_slop = capture_screens(f"{base_url}/slop", Path(td) / "slop", self.cfg, [(1024, 768, False)], settle_s=0.3)[0]
            r_slop = plug.run(s_slop, ctx)
            self.assertEqual(r_slop.verdict, "FAIL")
            self.assertEqual(r_slop.metrics["guardrailRules"][RULE_SLOP], "FAIL")
            counts = s_slop.dom_metrics.get("slopCounts") or {}
            for expected_kind in (
                "ai_slop_copy",
                "gradient_text",
                "neon_glow",
                "glass_soup",
                "nested_box_slop",
                "badge_cluster_soup",
                "non_composited_animation",
                "typography_chaos",
            ):
                self.assertGreater(counts.get(expected_kind, 0), 0, f"Expected {expected_kind} > 0, got {counts}")

    def test_live_chromium_five_state_sweep_and_flow_integration(self):
        five_state_html = """<!doctype html><html><head><meta name="viewport" content="width=device-width, initial-scale=1"><style>
            * { box-sizing: border-box; }
            body { margin: 0; padding: 14px; background: #0c1220; color: #eef4ff; font: 15px/1.45 system-ui, sans-serif; }
            .nav { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
            .nav button { flex: 0 0 auto; min-width: 48px; min-height: 44px; padding: 8px 12px; background: #18233a; color: #eef4ff; border: 1px solid #35476a; border-radius: 8px; }
            .panel { background: #131c31; border: 1px solid #2b3a55; border-radius: 10px; padding: 14px; }
            .hidden { display: none !important; }
            .skeleton-bar { height: 14px; background: #22314f; border-radius: 6px; margin: 8px 0; }
            .dense-row { padding: 8px 0; border-bottom: 1px solid #22314f; }
            .wide-broken { width: 540px; padding: 10px; background: #2b1822; }
        </style></head><body>
            <nav class="nav">
                <button id="btn-empty" type="button">Empty</button>
                <button id="btn-loading" type="button">Loading</button>
                <button id="btn-streaming" type="button">Streaming</button>
                <button id="btn-error" type="button">Error</button>
                <button id="btn-dense" type="button">Dense</button>
            </nav>
            <section id="view-empty" class="panel"><h1>No runs yet</h1><p>Start your first check to record baseline telemetry.</p></section>
            <section id="view-loading" class="panel hidden"><h1>Loading runs</h1><div class="skeleton-bar"></div><div class="skeleton-bar"></div></section>
            <section id="view-streaming" class="panel hidden"><h1>Live stream</h1><p id="stream-out">Streaming token chunk 42 of 100...</p></section>
            <section id="view-error" class="panel hidden"><h1>Connection failed</h1><p>Upstream returned HTTP 503. Retry in 5 seconds.</p></section>
            <section id="view-dense" class="panel hidden">
                <h1>Dense Backlog</h1>
                <div id="dense-rows">
                    <div class="dense-row">Item 01 — Verify foldable viewport padding</div>
                    <div class="dense-row">Item 02 — Verify CLS remains zero during updates</div>
                    <div class="dense-row">Item 03 — Verify APCA legibility across dark cards</div>
                </div>
            </section>
            <script>
                const names = ['empty', 'loading', 'streaming', 'error', 'dense'];
                const show = (target) => {
                    for (const n of names) {
                        document.getElementById('view-' + n).classList.toggle('hidden', n !== target);
                    }
                };
                for (const n of names) {
                    document.getElementById('btn-' + n).addEventListener('click', () => show(n));
                }
                if (new URLSearchParams(location.search).get('break_dense') === '1') {
                    const div = document.createElement('div');
                    div.id = 'dense-overflow-offender';
                    div.className = 'wide-broken';
                    div.textContent = 'Unconstrained wide element breaking narrow mobile viewport';
                    document.getElementById('view-dense').appendChild(div);
                }
            </script>
        </body></html>"""

        sweep_cfg = StateSweepConfig.from_obj({
            "include_default": True,
            "default_label": "empty",
            "default_ui_state": "empty",
            "require_five_states": True,
            "states": [
                {"name": "loading", "ui_state": "loading", "click": "#btn-loading", "wait_for": "#view-loading:not(.hidden)", "settle_ms": 60, "budget_ms": 500},
                {"name": "streaming", "ui_state": "streaming", "click": "#btn-streaming", "wait_for": "#view-streaming:not(.hidden)", "settle_ms": 60, "budget_ms": 500},
                {"name": "error", "ui_state": "error", "click": "#btn-error", "wait_for": "#view-error:not(.hidden)", "settle_ms": 60, "budget_ms": 500},
                {"name": "dense", "ui_state": "dense", "click": "#btn-dense", "wait_for": "#view-dense:not(.hidden)", "settle_ms": 60, "budget_ms": 500},
            ],
        })

        with _HtmlTestServer({"/app": five_state_html}) as base_url, TemporaryDirectory() as td:
            root = Path(td)
            reg = TierRegistry().register(Tier1DomPlugin())
            vps = parse_viewports("fold-cover,desktop")

            # 1. Clean 5-state sweep passes on both foldable & desktop
            ok_samples = capture_screens(
                f"{base_url}/app", root / "ok", self.cfg, vps, state_sweep=sweep_cfg, settle_s=0.25,
            )
            ctx = GateContext(config=self.cfg, required_states=sweep_cfg.required_states, strict=True)
            rep_ok = run_pipeline(ok_samples, reg, ctx, target_url=f"{base_url}/app")
            self.assertEqual(rep_ok.overall_verdict, "PASS", [s.tier_results["tier1_dom"].findings for s in rep_ok.samples] + rep_ok.findings)
            self.assertEqual(rep_ok.state_coverage["verdict"], "PASS")
            self.assertEqual(rep_ok.state_coverage["covered"], list(CANONICAL_FIVE_STATES))

            # 2. Broken dense state fails and names exact state & offender element
            bad_samples = capture_screens(
                f"{base_url}/app?break_dense=1", root / "bad", self.cfg, parse_viewports("fold-cover"), state_sweep=sweep_cfg, settle_s=0.25,
            )
            rep_bad = run_pipeline(bad_samples, reg, ctx, target_url=f"{base_url}/app")
            self.assertEqual(rep_bad.overall_verdict, "FAIL")
            self.assertEqual(rep_bad.state_coverage["failed"], ["dense"])
            self.assertTrue(
                any("State 'dense'" in f and "dense-overflow-offender" in f for f in rep_bad.findings),
                rep_bad.findings,
            )

            # 3. End-to-end 5-state UX flow passes cleanly with overflow/slop/CLS/5-state coverage
            flow_spec = FlowSpec.from_dict({
                "name": "five-state-merge-gate",
                "viewport": "fold-cover",
                "max_cls": 0.10,
                "require_five_states": True,
                "steps": [
                    {"action": "goto", "url": f"{base_url}/app", "state_name": "Empty", "ui_state": "empty", "ms": 150},
                    {"action": "click", "selector": "#btn-loading", "state_name": "Loading", "ui_state": "loading", "budget_ms": 400},
                    {"action": "click", "selector": "#btn-streaming", "state_name": "Streaming", "ui_state": "streaming", "budget_ms": 400},
                    {"action": "click", "selector": "#btn-error", "state_name": "Error", "ui_state": "error", "budget_ms": 400},
                    {"action": "click", "selector": "#btn-dense", "state_name": "Dense", "ui_state": "dense", "budget_ms": 400},
                ],
            })
            flow_rep = run_flow(flow_spec, self.cfg, root / "flow_ok", use_systemone=False)
            self.assertEqual(flow_rep.overall_verdict, "PASS", flow_rep.findings)
            self.assertEqual(flow_rep.state_coverage["verdict"], "PASS")
            self.assertEqual(flow_rep.overflow_x_px, 0)
            self.assertEqual(flow_rep.slop_flag_count, 0)
            md = render_flow_markdown_report(flow_rep)
            self.assertIn("State Coverage", md)
            self.assertIn("5/5 states", md)


if __name__ == "__main__":
    unittest.main()
