"""Behavioral Chromium CDP tests for Tier-1 runtime invariants.

Tests UI-T1-SCROLL-STABILITY, UI-T1-DOM-CHURN, and UI-T1-EVENT-IDEMPOTENCY
against real local HTTP pages executed in headless Chromium via CDP, plus CLI
and report schema verification (zero external network or GPU required).
"""
from __future__ import annotations

import http.server
import io
import json
import shutil
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from ui_gate.capture import StateSweepConfig, capture_screens
from ui_gate.cli import main as cli_main
from ui_gate.config import GateConfig
from ui_gate.core import GateContext, ScreenSample, TierRegistry, run_pipeline
from ui_gate.tiers import (
    ALL_RUNTIME_RULES,
    RULE_DOM_CHURN,
    RULE_EVENT_IDEMPOTENCY,
    RULE_SCROLL_STABILITY,
    RuntimeChecksConfig,
    Tier1DomPlugin,
    parse_runtime_rules,
)


def _start_html_server(pages: dict[str, str]):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.split("?", 1)[0]
            body = pages.get(path, "<!doctype html><html><body>404</body></html>").encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, f"http://127.0.0.1:{srv.server_port}"


def _make_dummy_png(path: Path) -> Path:
    Image.new("RGB", (64, 64), (16, 24, 40)).save(path, format="PNG")
    return path


class TestTier1RuntimeInvariants(unittest.TestCase):
    def test_parse_runtime_rules_and_config_merging(self):
        self.assertEqual(parse_runtime_rules("all"), ALL_RUNTIME_RULES)
        self.assertEqual(parse_runtime_rules("none"), ())
        self.assertEqual(parse_runtime_rules(""), ())
        self.assertEqual(
            parse_runtime_rules("scroll,dom-churn,UI-T1-EVENT-IDEMPOTENCY"),
            (RULE_SCROLL_STABILITY, RULE_DOM_CHURN, RULE_EVENT_IDEMPOTENCY),
        )
        with self.assertRaises(ValueError):
            parse_runtime_rules("not-a-real-rule")

        base = RuntimeChecksConfig.from_dict({
            "rules": "all",
            "poll_ticks": 2,
            "poll_tick_ms": 180,
            "scroll_stability": {"tolerance_px": 1.5},
            "dom_churn": {"ignore_selector": ".clock"},
            "event_idempotency": {"paste_selector": "#composer", "require_paste_handler": True},
        })
        self.assertTrue(base.enabled)
        self.assertEqual(base.scroll_tolerance_px, 1.5)
        self.assertEqual(base.dom_churn_ignore_selector, ".clock")
        self.assertEqual(base.paste_selector, "#composer")
        self.assertTrue(base.require_paste_handler)

        # Per-state override can turn off a single rule while keeping inherited thresholds
        child = RuntimeChecksConfig.from_dict({"dom_churn": False, "poll_tick_ms": 120}, base=base)
        self.assertTrue(child.has_rule(RULE_SCROLL_STABILITY))
        self.assertFalse(child.has_rule(RULE_DOM_CHURN))
        self.assertTrue(child.has_rule(RULE_EVENT_IDEMPOTENCY))
        self.assertEqual(child.poll_tick_ms, 120)
        self.assertEqual(child.paste_selector, "#composer")

        # StateSweepConfig parses global, default-state, and per-state runtime_checks
        sweep = StateSweepConfig.from_obj({
            "include_default": True,
            "default_label": "main",
            "runtime_checks": {"rules": "all", "poll_tick_ms": 200},
            "default_runtime_checks": {"paste_selector": "#prompt"},
            "states": [
                {
                    "name": "drawer",
                    "click": "#open-drawer",
                    "runtime_checks": {"dom_churn": False},
                }
            ],
        })
        self.assertEqual(sweep.runtime_checks, {"rules": "all", "poll_tick_ms": 200})
        self.assertEqual(sweep.default_runtime_checks, {"paste_selector": "#prompt"})
        self.assertEqual(sweep.states[0].runtime_checks, {"dom_churn": False})

    def test_tier1_evaluator_and_report_schema_aggregation(self):
        with TemporaryDirectory() as td:
            p = _make_dummy_png(Path(td) / "s.png")
            plug = Tier1DomPlugin()
            ctx = GateContext(config=GateConfig())
            clean_base = {
                "docOverflowX": 0,
                "overlapCount": 0,
                "clippedCount": 0,
                "verticalClippedCount": 0,
                "flexShrinkCount": 0,
                "modalIssueCount": 0,
                "modalLowApcaCount": 0,
                "consoleErrorCount": 0,
                "emojiCount": 0,
                "sub24Count": 0,
                "lowApcaCount": 0,
            }

            s_pass = ScreenSample(
                "ok", "ok", (640, 480), p, p,
                {
                    **clean_base,
                    "runtimeInvariants": {
                        RULE_SCROLL_STABILITY: {"verdict": "PASS", "violationCount": 0, "maxScrollDeltaPx": 0.5, "tolerancePx": 2},
                        RULE_DOM_CHURN: {"verdict": "PASS", "addedNodes": 0, "removedNodes": 0, "maxAllowed": 0},
                        RULE_EVENT_IDEMPOTENCY: {"verdict": "PASS", "violationCount": 0, "duplicateBindingCount": 0},
                    },
                },
            )
            s_fail = ScreenSample(
                "bad", "bad", (640, 480), p, p,
                {
                    **clean_base,
                    "runtimeInvariants": {
                        RULE_SCROLL_STABILITY: {
                            "verdict": "FAIL",
                            "violationCount": 2,
                            "maxScrollDeltaPx": 250.0,
                            "tolerancePx": 2,
                            "scrollViolations": [{"el": "div#log", "beforeScrollTop": 250, "afterScrollTop": 0, "deltaPx": 250}],
                            "detailsViolations": [{"el": "details.card", "summary": "Steps"}],
                            "focusViolations": [],
                            "selectionViolations": [],
                        },
                        RULE_DOM_CHURN: {
                            "verdict": "FAIL",
                            "addedNodes": 4,
                            "removedNodes": 4,
                            "maxAllowed": 0,
                            "samples": [{"target": "div#list", "added": 4, "removed": 4}],
                        },
                        RULE_EVENT_IDEMPOTENCY: {
                            "verdict": "FAIL",
                            "violationCount": 1,
                            "duplicateBindingCount": 0,
                            "violations": [{"kind": "paste_multiple_attachments", "target": "textarea#prompt", "expected": 1, "actual": 2}],
                        },
                    },
                },
            )

            reg = TierRegistry().register(plug)
            rep_ok = run_pipeline([s_pass], reg, ctx, target_url="http://127.0.0.1/ok")
            d_ok = rep_ok.to_dict()
            self.assertEqual(d_ok["overall_verdict"], "PASS")
            self.assertEqual(
                d_ok["runtime_invariants"],
                {
                    RULE_SCROLL_STABILITY: "PASS",
                    RULE_DOM_CHURN: "PASS",
                    RULE_EVENT_IDEMPOTENCY: "PASS",
                },
            )

            rep_bad = run_pipeline([s_fail], reg, ctx, target_url="http://127.0.0.1/bad")
            d_bad = rep_bad.to_dict()
            self.assertEqual(d_bad["overall_verdict"], "FAIL")
            self.assertEqual(
                d_bad["runtime_invariants"],
                {
                    RULE_SCROLL_STABILITY: "FAIL",
                    RULE_DOM_CHURN: "FAIL",
                    RULE_EVENT_IDEMPOTENCY: "FAIL",
                },
            )
            findings = d_bad["samples"][0]["tiers"]["tier1_dom"]["findings"]
            self.assertTrue(any(RULE_SCROLL_STABILITY in f for f in findings), findings)
            self.assertTrue(any(RULE_DOM_CHURN in f for f in findings), findings)
            self.assertTrue(any(RULE_EVENT_IDEMPOTENCY in f for f in findings), findings)

    def test_live_cdp_scroll_stability_catches_all_four_regressions_and_passes_stable(self):
        cfg = GateConfig()
        if not shutil.which(cfg.chromium_bin):
            self.skipTest("Chromium binary not installed")

        long_items = "".join(f"<p class='row'>Log entry line {i} with readable selectable content.</p>" for i in range(40))
        base_css = (
            "body{margin:0;padding:12px;background:#0c1220;color:#eef4ff;font:14px/1.4 sans-serif;}"
            ".scroller{height:180px;overflow-y:auto;background:#111a2d;padding:10px;border:1px solid #2b3a55;}"
            ".row{margin:0 0 8px 0;}"
            "details{margin:10px 0;background:#162238;padding:8px;border:1px solid #2b3a55;}"
            "input,textarea{min-height:44px;width:260px;background:#162238;color:#eef4ff;border:1px solid #35476a;padding:6px 10px;}"
        )

        pages = {
            "/scroll-reset-bad": f"""<!doctype html><html><head><style>{base_css}
                .backdrop{{position:fixed;inset:0;background:rgba(4,7,14,0.8);display:flex;align-items:center;justify-content:center;}}
                .modal-sheet{{width:340px;padding:12px;background:#0c1220;border:1px solid #35476a;border-radius:10px;}}
                .modal-body{{height:140px;overflow-y:auto;background:#111a2d;padding:8px;}}
            </style></head><body>
                <div id="feed" class="scroller">{long_items}</div>
                <div class="backdrop" role="dialog" aria-modal="true">
                    <div class="modal-sheet">
                        <h2>Details Modal</h2>
                        <div id="modal-scroll" class="modal-body">{long_items}</div>
                    </div>
                </div>
                <script>setInterval(() => {{
                    document.getElementById('feed').scrollTop = 0;
                    document.getElementById('modal-scroll').scrollTop = 0;
                }}, 80);</script>
            </body></html>""",
            "/details-close-bad": f"""<!doctype html><html><head><style>{base_css}</style></head><body>
                <div id="wrap"><details id="sec" data-detail-key="sec"><summary>Details Block</summary><p>Expanded body text here.</p></details></div>
                <script>
                    setInterval(() => {{
                        document.getElementById('wrap').innerHTML = '<details id="sec" data-detail-key="sec"><summary>Details Block</summary><p>Expanded body text here.</p></details>';
                    }}, 80);
                </script>
            </body></html>""",
            "/focus-blur-bad": f"""<!doctype html><html><head><style>{base_css}</style></head><body>
                <input id="q" type="text" value="search query" />
                <script>setInterval(() => {{ document.getElementById('q').blur(); }}, 80);</script>
            </body></html>""",
            "/selection-start-bad": f"""<!doctype html><html><head><style>{base_css}</style></head><body>
                <input id="q" type="text" value="hello world draft" />
                <script>
                    setInterval(() => {{
                        const el = document.getElementById('q');
                        el.value = 'hello world draft';
                        el.setSelectionRange(el.value.length, el.value.length);
                    }}, 80);
                </script>
            </body></html>""",
            "/window-selection-wiped-bad": f"""<!doctype html><html><head><style>{base_css}</style></head><body>
                <div id="pane"><p>Selectable status line that gets wiped by innerHTML.</p></div>
                <script>
                    setInterval(() => {{
                        document.getElementById('pane').innerHTML = '<p>Selectable status line that gets wiped by innerHTML.</p>';
                    }}, 80);
                </script>
            </body></html>""",
            "/synthetic-tick-bad": f"""<!doctype html><html><head><style>{base_css}</style></head><body>
                <div id="feed" class="scroller">{long_items}</div>
                <script>
                    window.__syntheticRefresh = () => {{ document.getElementById('feed').scrollTop = 0; }};
                </script>
            </body></html>""",
            "/stable-ok": f"""<!doctype html><html><head><style>{base_css}</style></head><body>
                <div id="feed" class="scroller" data-scroll-key="feed">{long_items}</div>
                <details id="sec" data-detail-key="sec"><summary>Details Block</summary><p>Expanded body stays open.</p></details>
                <input id="q" type="text" value="hello world draft" />
                <script>
                    let ticks = 0;
                    setInterval(() => {{
                        ticks++;
                        document.body.dataset.ticks = String(ticks);
                    }}, 80);
                </script>
            </body></html>""",
            "/state-preserving-rerender-ok": f"""<!doctype html><html><head><style>{base_css}</style></head><body>
                <div id="host">
                    <div id="feed" class="scroller" data-scroll-key="feed">
                        <details id="sec" data-detail-key="sec"><summary>Details Block</summary><p>Preserved body.</p></details>
                        {long_items}
                    </div>
                </div>
                <script>
                    const template = document.getElementById('host').innerHTML;
                    window.addEventListener('ui-gate:telemetry-tick', () => {{
                        const host = document.getElementById('host');
                        const oldFeed = host.querySelector('[data-scroll-key="feed"]');
                        const savedTop = oldFeed ? oldFeed.scrollTop : 0;
                        const wasOpen = Boolean(host.querySelector('details[data-detail-key="sec"]')?.open);
                        host.innerHTML = template;
                        const newDet = host.querySelector('details[data-detail-key="sec"]');
                        if (newDet) newDet.open = wasOpen;
                        const newFeed = host.querySelector('[data-scroll-key="feed"]');
                        if (newFeed) newFeed.scrollTop = savedTop;
                    }});
                </script>
            </body></html>""",
        }

        srv, base_url = _start_html_server(pages)
        plug = Tier1DomPlugin()
        ctx = GateContext(config=cfg)
        rt = RuntimeChecksConfig(rules=(RULE_SCROLL_STABILITY,), poll_ticks=2, poll_tick_ms=140)
        try:
            with TemporaryDirectory() as td:
                root = Path(td)

                # 1. Scroll reset fails on both page container and scrollable modal
                s1 = capture_screens(f"{base_url}/scroll-reset-bad", root / "s1", cfg, [(640, 480, False)], settle_s=0.15, runtime_checks=rt)[0]
                r1 = plug.run(s1, ctx)
                self.assertEqual(r1.verdict, "FAIL", r1.metrics)
                self.assertGreaterEqual(s1.dom_metrics.get("scrollStabilityViolationCount", 0), 2)
                self.assertGreater(s1.dom_metrics.get("maxScrollDeltaPx", 0), 2.0)

                # 2. <details> close fails
                s2 = capture_screens(f"{base_url}/details-close-bad", root / "s2", cfg, [(640, 480, False)], settle_s=0.15, runtime_checks=rt)[0]
                r2 = plug.run(s2, ctx)
                self.assertEqual(r2.verdict, "FAIL", r2.metrics)
                self.assertGreaterEqual(s2.dom_metrics.get("detailsClosedCount", 0), 1)

                # 3. activeElement blur fails
                s3 = capture_screens(f"{base_url}/focus-blur-bad", root / "s3", cfg, [(640, 480, False)], settle_s=0.15, runtime_checks=rt)[0]
                r3 = plug.run(s3, ctx)
                self.assertEqual(r3.verdict, "FAIL", r3.metrics)
                self.assertGreaterEqual(s3.dom_metrics.get("focusDropCount", 0), 1)

                # 4. selectionStart reset fails
                s4 = capture_screens(f"{base_url}/selection-start-bad", root / "s4", cfg, [(640, 480, False)], settle_s=0.15, runtime_checks=rt)[0]
                r4 = plug.run(s4, ctx)
                self.assertEqual(r4.verdict, "FAIL", r4.metrics)
                self.assertGreaterEqual(s4.dom_metrics.get("focusDropCount", 0), 1)

                # 5. window.getSelection() wiped fails
                s5 = capture_screens(f"{base_url}/window-selection-wiped-bad", root / "s5", cfg, [(640, 480, False)], settle_s=0.15, runtime_checks=rt)[0]
                r5 = plug.run(s5, ctx)
                self.assertEqual(r5.verdict, "FAIL", r5.metrics)
                self.assertGreaterEqual(s5.dom_metrics.get("selectionWipedCount", 0), 1)

                # 6. Synthetic telemetry refresh expression triggers failure on buggy page
                rt_synth = RuntimeChecksConfig(
                    rules=(RULE_SCROLL_STABILITY,),
                    poll_ticks=2,
                    poll_tick_ms=80,
                    poll_trigger_expr="window.__syntheticRefresh()",
                )
                s6 = capture_screens(f"{base_url}/synthetic-tick-bad", root / "s6", cfg, [(640, 480, False)], settle_s=0.15, runtime_checks=rt_synth)[0]
                r6 = plug.run(s6, ctx)
                self.assertEqual(r6.verdict, "FAIL", r6.metrics)
                self.assertGreaterEqual(s6.dom_metrics.get("scrollStabilityViolationCount", 0), 1)

                # 7. Stable page passes every check (scroll, details, focus+selectionStart, window.getSelection)
                s7 = capture_screens(f"{base_url}/stable-ok", root / "s7", cfg, [(640, 480, False)], settle_s=0.15, runtime_checks=rt)[0]
                r7 = plug.run(s7, ctx)
                self.assertEqual(r7.verdict, "PASS", r7.findings)
                rt_scroll = s7.dom_metrics["runtimeInvariants"][RULE_SCROLL_STABILITY]
                self.assertGreaterEqual(rt_scroll["scrollablesChecked"], 1)
                self.assertGreaterEqual(rt_scroll["detailsChecked"], 1)
                self.assertTrue(rt_scroll["focusChecked"])
                self.assertTrue(rt_scroll["selectionChecked"])
                self.assertEqual(rt_scroll["violationCount"], 0)

                # 8. State-preserving re-render keeps scroll & <details> intact -> scroll-stability PASS
                # (No input on page; single text selection would be cleared by innerHTML so keep text unselectable or check scroll/details)
                s8 = capture_screens(f"{base_url}/state-preserving-rerender-ok", root / "s8", cfg, [(640, 480, False)], settle_s=0.15, runtime_checks=rt)[0]
                rt_s8 = s8.dom_metrics["runtimeInvariants"][RULE_SCROLL_STABILITY]
                self.assertEqual(rt_s8["scrollViolationCount"], 0, rt_s8)
                self.assertEqual(rt_s8["detailsClosedCount"], 0, rt_s8)
                # And innerHTML replacement STILL wipes window.getSelection() -> caught as a selection violation!
                self.assertGreaterEqual(rt_s8["selectionWipedCount"], 1, rt_s8)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_live_cdp_dom_churn_catches_unchanged_innerhtml_and_passes_noop(self):
        cfg = GateConfig()
        if not shutil.which(cfg.chromium_bin):
            self.skipTest("Chromium binary not installed")

        pages = {
            "/churn-bad": """<!doctype html><html><body style="background:#0c1220;color:#eef4ff;font:14px sans-serif">
                <ul id="items"><li>Item A</li><li>Item B</li></ul>
                <script>
                    setInterval(() => {
                        document.getElementById('items').innerHTML = '<li>Item A</li><li>Item B</li>';
                    }, 80);
                </script>
            </body></html>""",
            "/churn-ok": """<!doctype html><html><body style="background:#0c1220;color:#eef4ff;font:14px sans-serif">
                <ul id="items"><li>Item A</li><li>Item B</li></ul>
                <script>
                    let lastHtml = document.getElementById('items').innerHTML;
                    let pulse = false;
                    setInterval(() => {
                        const nextHtml = '<li>Item A</li><li>Item B</li>';
                        if (nextHtml !== lastHtml) {
                            document.getElementById('items').innerHTML = nextHtml;
                            lastHtml = nextHtml;
                        }
                        pulse = !pulse;
                        document.getElementById('items').classList.toggle('tick', pulse);
                    }, 80);
                </script>
            </body></html>""",
            "/churn-ignored-ok": """<!doctype html><html><body style="background:#0c1220;color:#eef4ff;font:14px sans-serif">
                <span class="live-clock" id="clk">0s</span>
                <div id="stable">Unchanged content</div>
                <script>
                    let sec = 0;
                    setInterval(() => {
                        sec++;
                        document.getElementById('clk').textContent = sec + 's';
                    }, 80);
                </script>
            </body></html>""",
        }

        srv, base_url = _start_html_server(pages)
        plug = Tier1DomPlugin()
        ctx = GateContext(config=cfg)
        rt = RuntimeChecksConfig(rules=(RULE_DOM_CHURN,), poll_tick_ms=180)
        try:
            with TemporaryDirectory() as td:
                root = Path(td)

                # Unchanged poll rewriting innerHTML fails UI-T1-DOM-CHURN
                s_bad = capture_screens(f"{base_url}/churn-bad", root / "bad", cfg, [(640, 480, False)], settle_s=0.15, runtime_checks=rt)[0]
                r_bad = plug.run(s_bad, ctx)
                self.assertEqual(r_bad.verdict, "FAIL", r_bad.metrics)
                self.assertGreater(s_bad.dom_metrics.get("domChurnAddedNodes", 0), 0)
                self.assertGreater(s_bad.dom_metrics.get("domChurnRemovedNodes", 0), 0)
                self.assertTrue(any(RULE_DOM_CHURN in f for f in r_bad.findings), r_bad.findings)

                # Guarded no-op poll passes with 0 childList churn
                s_ok = capture_screens(f"{base_url}/churn-ok", root / "ok", cfg, [(640, 480, False)], settle_s=0.15, runtime_checks=rt)[0]
                r_ok = plug.run(s_ok, ctx)
                self.assertEqual(r_ok.verdict, "PASS", r_ok.findings)
                self.assertEqual(s_ok.dom_metrics.get("domChurnTotal", -1), 0)

                # Configured ignore selector excludes intentional live timer node
                rt_ign = RuntimeChecksConfig(rules=(RULE_DOM_CHURN,), poll_tick_ms=180, dom_churn_ignore_selector=".live-clock")
                s_ign = capture_screens(f"{base_url}/churn-ignored-ok", root / "ign", cfg, [(640, 480, False)], settle_s=0.15, runtime_checks=rt_ign)[0]
                r_ign = plug.run(s_ign, ctx)
                self.assertEqual(r_ign.verdict, "PASS", r_ign.findings)
                self.assertEqual(s_ign.dom_metrics.get("domChurnTotal", -1), 0)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_live_cdp_event_idempotency_paste_click_and_listener_leaks(self):
        cfg = GateConfig()
        if not shutil.which(cfg.chromium_bin):
            self.skipTest("Chromium binary not installed")

        base_css = (
            "body{margin:0;padding:16px;background:#0c1220;color:#eef4ff;font:14px sans-serif;}"
            "input,textarea{width:280px;min-height:48px;background:#162238;color:#eef4ff;border:1px solid #35476a;}"
            "button{min-width:48px;min-height:44px;background:#1a2944;color:#eef4ff;border:1px solid #35476a;}"
        )

        pages = {
            "/paste-double-bubble-bad": f"""<!doctype html><html><head><style>{base_css}</style></head><body>
                <div id="attach-strip"></div>
                <textarea id="composer"></textarea>
                <script>
                    function addImg(f) {{
                        const d = document.createElement('div');
                        d.className = 'attach-thumb';
                        d.textContent = f.name;
                        document.getElementById('attach-strip').appendChild(d);
                    }}
                    document.getElementById('composer').addEventListener('paste', (e) => {{
                        const f = e.clipboardData?.files?.[0];
                        if (f) addImg(f);
                    }});
                    document.addEventListener('paste', (e) => {{
                        const f = e.clipboardData?.files?.[0];
                        if (f) addImg(f);
                    }});
                </script>
            </body></html>""",
            "/paste-items-and-files-bad": f"""<!doctype html><html><head><style>{base_css}</style></head><body>
                <div id="attach-strip"></div>
                <textarea id="composer"></textarea>
                <script>
                    document.getElementById('composer').addEventListener('paste', (e) => {{
                        e.stopPropagation();
                        const strip = document.getElementById('attach-strip');
                        for (const item of Array.from(e.clipboardData?.items || [])) {{
                            const f = item.getAsFile?.();
                            if (f) {{
                                const d = document.createElement('div');
                                d.className = 'attach-thumb';
                                d.textContent = 'item:' + f.name;
                                strip.appendChild(d);
                            }}
                        }}
                        for (const f of Array.from(e.clipboardData?.files || [])) {{
                            const d = document.createElement('div');
                            d.className = 'attach-thumb';
                            d.textContent = 'file:' + f.name;
                            strip.appendChild(d);
                        }}
                    }});
                </script>
            </body></html>""",
            "/click-leak-bad": f"""<!doctype html><html><head><style>{base_css}</style></head><body>
                <button id="action-btn" data-ui-gate-idempotency-click="1" type="button">Ping</button>
                <script>
                    window.__clicks = 0;
                    function render() {{
                        const btn = document.getElementById('action-btn');
                        btn.addEventListener('click', () => {{ window.__clicks += 1; }});
                    }}
                    render();
                    render();
                </script>
            </body></html>""",
            "/idempotent-ok": f"""<!doctype html><html><head><style>{base_css}</style></head><body>
                <div id="attach-strip"></div>
                <textarea id="composer"></textarea>
                <button id="action-btn" data-ui-gate-idempotency-click="1" type="button">Ping</button>
                <script>
                    window.__clicks = 0;
                    function attachOnce(e) {{
                        const items = Array.from(e.clipboardData?.items || []);
                        let file = null;
                        for (const it of items) {{
                            if (it.type && it.type.startsWith('image/')) {{ file = it.getAsFile(); break; }}
                        }}
                        if (!file) file = e.clipboardData?.files?.[0] || null;
                        if (!file) return false;
                        e.preventDefault();
                        const card = document.createElement('div');
                        card.className = 'attach-thumb';
                        const rm = document.createElement('button');
                        rm.type = 'button';
                        rm.setAttribute('data-rm-img', '0');
                        rm.textContent = 'x';
                        rm.addEventListener('click', () => card.remove());
                        card.appendChild(rm);
                        document.getElementById('attach-strip').appendChild(card);
                        return true;
                    }}
                    document.getElementById('composer').addEventListener('paste', (e) => {{
                        if (attachOnce(e)) e.stopPropagation();
                    }});
                    document.addEventListener('paste', (e) => {{
                        if (e.target === document.getElementById('composer')) return;
                        attachOnce(e);
                    }});
                    document.getElementById('action-btn').addEventListener('click', () => {{
                        window.__clicks += 1;
                    }});
                </script>
            </body></html>""",
            "/static-no-paste-ok": f"""<!doctype html><html><head><style>{base_css}</style></head><body>
                <h1>Static Page</h1>
                <input id="search" type="text" placeholder="Filter" />
            </body></html>""",
        }

        srv, base_url = _start_html_server(pages)
        plug = Tier1DomPlugin()
        ctx = GateContext(config=cfg)
        rt = RuntimeChecksConfig(rules=(RULE_EVENT_IDEMPOTENCY,), paste_settle_ms=100, click_settle_ms=40)
        try:
            with TemporaryDirectory() as td:
                root = Path(td)

                # 1. Double paste via bubbling fails
                s1 = capture_screens(f"{base_url}/paste-double-bubble-bad", root / "p1", cfg, [(640, 480, False)], settle_s=0.15, runtime_checks=rt)[0]
                r1 = plug.run(s1, ctx)
                self.assertEqual(r1.verdict, "FAIL", r1.metrics)
                self.assertEqual(s1.dom_metrics.get("pasteHandlersFired"), 2)
                self.assertEqual(s1.dom_metrics.get("pasteAttachmentsAdded"), 2)

                # 2. Double paste reading both items and files fails
                s2 = capture_screens(f"{base_url}/paste-items-and-files-bad", root / "p2", cfg, [(640, 480, False)], settle_s=0.15, runtime_checks=rt)[0]
                r2 = plug.run(s2, ctx)
                self.assertEqual(r2.verdict, "FAIL", r2.metrics)
                self.assertEqual(s2.dom_metrics.get("pasteAttachmentsAdded"), 2)

                # 3. Duplicate click addEventListener in render fails (both binding audit and click probe)
                rt_clk = RuntimeChecksConfig(
                    rules=(RULE_EVENT_IDEMPOTENCY,),
                    click_selector="#action-btn",
                    click_effect_expr="window.__clicks",
                    click_settle_ms=40,
                )
                s3 = capture_screens(f"{base_url}/click-leak-bad", root / "p3", cfg, [(640, 480, False)], settle_s=0.15, runtime_checks=rt_clk)[0]
                r3 = plug.run(s3, ctx)
                self.assertEqual(r3.verdict, "FAIL", r3.metrics)
                self.assertGreaterEqual(s3.dom_metrics.get("duplicateListenerBindingCount", 0), 1)
                self.assertEqual(s3.dom_metrics.get("clickHandlersFired"), 2)

                # 4. Clean single paste + single click passes & cleans up attachment
                rt_both = RuntimeChecksConfig(
                    rules=(RULE_EVENT_IDEMPOTENCY,),
                    paste_selector="#composer",
                    attachment_selector="#attach-strip > .attach-thumb",
                    require_paste_handler=True,
                    click_selector="#action-btn",
                    click_effect_expr="window.__clicks",
                    paste_settle_ms=100,
                    click_settle_ms=40,
                )
                s4 = capture_screens(f"{base_url}/idempotent-ok", root / "p4", cfg, [(640, 480, False)], settle_s=0.15, runtime_checks=rt_both)[0]
                r4 = plug.run(s4, ctx)
                self.assertEqual(r4.verdict, "PASS", r4.findings)
                self.assertEqual(s4.dom_metrics.get("pasteHandlersFired"), 1)
                self.assertEqual(s4.dom_metrics.get("pasteAttachmentsAdded"), 1)
                self.assertEqual(s4.dom_metrics.get("clickHandlersFired"), 1)
                self.assertTrue(s4.dom_metrics["runtimeInvariants"][RULE_EVENT_IDEMPOTENCY]["paste"]["cleanedUp"])

                # 5. Static page with no paste handler has zero false positives
                s5 = capture_screens(f"{base_url}/static-no-paste-ok", root / "p5", cfg, [(640, 480, False)], settle_s=0.15, runtime_checks=rt)[0]
                r5 = plug.run(s5, ctx)
                self.assertEqual(r5.verdict, "PASS", r5.findings)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_cli_run_runtime_checks_and_report_json_schema(self):
        cfg = GateConfig()
        if not shutil.which(cfg.chromium_bin):
            self.skipTest("Chromium binary not installed")

        long_rows = "".join(f"<p style='margin:0 0 8px 0'>Row {i} stable telemetry line</p>" for i in range(30))
        pages = {
            "/clean": f"""<!doctype html><html><body style="margin:0;padding:12px;background:#0c1220;color:#eef4ff;font:14px sans-serif">
                <div id="feed" style="height:160px;overflow-y:auto;padding:8px;background:#131d33">{long_rows}</div>
                <details id="d1"><summary>More</summary><p>Detail content stays open.</p></details>
                <div id="strip"></div>
                <textarea id="prompt" style="width:240px;min-height:44px;background:#162238;color:#eef4ff"></textarea>
                <script>
                    document.getElementById('prompt').addEventListener('paste', (e) => {{
                        e.preventDefault();
                        e.stopPropagation();
                        const item = document.createElement('div');
                        item.className = 'attach-thumb';
                        const rm = document.createElement('button');
                        rm.type = 'button';
                        rm.textContent = 'x';
                        rm.addEventListener('click', () => item.remove());
                        item.appendChild(rm);
                        document.getElementById('strip').appendChild(item);
                    }});
                </script>
            </body></html>""",
            "/broken": f"""<!doctype html><html><body style="margin:0;padding:12px;background:#0c1220;color:#eef4ff;font:14px sans-serif">
                <div id="feed" style="height:160px;overflow-y:auto;padding:8px;background:#131d33">{long_rows}</div>
                <script>
                    setInterval(() => {{
                        const feed = document.getElementById('feed');
                        feed.innerHTML = feed.innerHTML;
                        feed.scrollTop = 0;
                    }}, 80);
                </script>
            </body></html>""",
        }

        srv, base_url = _start_html_server(pages)
        try:
            with TemporaryDirectory() as td:
                root = Path(td)
                clean_report = root / "clean_report.json"
                buf_ok = io.StringIO()
                with redirect_stdout(buf_ok):
                    rc_ok = cli_main([
                        "run", f"{base_url}/clean",
                        "--tiers", "tier1_dom",
                        "--viewports", "640x480",
                        "--runtime-checks", "all",
                        "--poll-ticks", "2",
                        "--poll-tick-ms", "120",
                        "--settle-s", "0.15",
                        "--out-dir", str(root / "clean_caps"),
                        "--report-json", str(clean_report),
                        "--json",
                    ])
                self.assertEqual(rc_ok, 0, buf_ok.getvalue())
                data_ok = json.loads(clean_report.read_text(encoding="utf-8"))
                self.assertEqual(data_ok["overall_verdict"], "PASS")
                self.assertEqual(
                    data_ok["runtime_invariants"],
                    {
                        RULE_SCROLL_STABILITY: "PASS",
                        RULE_DOM_CHURN: "PASS",
                        RULE_EVENT_IDEMPOTENCY: "PASS",
                    },
                )
                t1_metrics = data_ok["samples"][0]["tiers"]["tier1_dom"]["metrics"]
                self.assertIn("runtimeInvariants", t1_metrics)
                self.assertEqual(t1_metrics["pasteHandlersFired"], 1)
                self.assertEqual(t1_metrics["pasteAttachmentsAdded"], 1)

                bad_report = root / "bad_report.json"
                buf_bad = io.StringIO()
                with redirect_stdout(buf_bad):
                    rc_bad = cli_main([
                        "run", f"{base_url}/broken",
                        "--tiers", "tier1_dom",
                        "--viewports", "640x480",
                        "--runtime-checks", "all",
                        "--poll-ticks", "2",
                        "--poll-tick-ms", "120",
                        "--settle-s", "0.15",
                        "--out-dir", str(root / "bad_caps"),
                        "--report-json", str(bad_report),
                        "--json",
                    ])
                self.assertEqual(rc_bad, 1, buf_bad.getvalue())
                data_bad = json.loads(bad_report.read_text(encoding="utf-8"))
                self.assertEqual(data_bad["overall_verdict"], "FAIL")
                self.assertEqual(data_bad["runtime_invariants"][RULE_SCROLL_STABILITY], "FAIL")
                self.assertEqual(data_bad["runtime_invariants"][RULE_DOM_CHURN], "FAIL")
                self.assertEqual(data_bad["runtime_invariants"][RULE_EVENT_IDEMPOTENCY], "PASS")
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
