"""Unit tests for ui_gate.flows, ui_gate.mermaid, and ui-gate flow CLI."""
from __future__ import annotations

import http.server
import json
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from ui_gate.cli import build_parser
from ui_gate.config import GateConfig
from ui_gate.flows import (
    FLOW_SYSTEMONE_QUESTIONS,
    FlowReport,
    FlowSpec,
    FlowStep,
    FlowStepResult,
    SystemOneFlowResult,
    evaluate_flow_budgets,
    evaluate_flow_systemone,
    evaluate_step_budget,
    redact_url,
    redact_urls_in_text,
    resolve_viewport,
    select_keyframes,
)
from ui_gate.mermaid import (
    render_flow_markdown_report,
    render_state_diagram_mermaid,
    render_timing_sequence_mermaid,
    sanitize_mermaid_text,
)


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


def _make_png(path: Path, shade: int = 30) -> Path:
    arr = np.full((96, 96, 3), shade, dtype=np.uint8)
    arr[20:76, 20:76] = [min(255, shade + 120), 160, 220]
    Image.fromarray(arr).save(path, format="PNG")
    return path


def _sample_report(shot_paths: list[Path] | None = None, include_failure: bool = False) -> FlowReport:
    shots = shot_paths or []
    steps = [
        FlowStepResult(
            index=1,
            action="goto",
            label="Load app",
            state_name="Initial Load",
            t_ms=420.5,
            delta_ms=420.5,
            budget_ms=None,
            budget_ok=True,
            cls_total=0.012,
            cls_delta=0.012,
            status="PASS",
            screenshot_path=str(shots[0]) if len(shots) > 0 else None,
            network_requests=4,
        ),
        FlowStepResult(
            index=2,
            action="click",
            label="Open Settings: tab",
            state_name="Settings (View)",
            t_ms=482.0,
            delta_ms=61.5,
            budget_ms=100.0,
            budget_ok=True,
            cls_total=0.014,
            cls_delta=0.002,
            status="PASS",
            screenshot_path=str(shots[1]) if len(shots) > 1 else None,
            network_requests=1,
        ),
    ]
    if include_failure:
        steps.append(
            FlowStepResult(
                index=3,
                action="click",
                label="Slow Save; <script>",
                state_name="Save Modal",
                t_ms=670.0,
                delta_ms=188.0,
                budget_ms=100.0,
                budget_ok=False,
                cls_total=0.020,
                cls_delta=0.006,
                status="FAIL",
                detail="latency 188.0ms exceeded budget 100ms at http://127.0.0.1:8000/?token=secret999",
                screenshot_path=str(shots[2]) if len(shots) > 2 else None,
                network_requests=1,
                failed_requests=[{"step": 3, "status": 500, "url": "http://127.0.0.1:8000/api?token=REDACTED"}],
            )
        )
        steps.append(
            FlowStepResult(
                index=4,
                action="click",
                label="Back to Home",
                state_name="Initial Load",
                t_ms=715.0,
                delta_ms=45.0,
                budget_ms=100.0,
                budget_ok=True,
                cls_total=0.020,
                cls_delta=0.0,
                status="PASS",
                screenshot_path=str(shots[3]) if len(shots) > 3 else None,
            )
        )
    return FlowReport(
        name="demo-flow",
        description="Synthetic end-to-end UX flow",
        target_url="http://127.0.0.1:3000/?token=topsecret123&tab=home",
        viewport=(374, 812),
        viewport_name="mobile",
        overall_verdict="FAIL" if include_failure else "PASS",
        deterministic_verdict="FAIL" if include_failure else "PASS",
        total_duration_ms=steps[-1].t_ms,
        cls_total=steps[-1].cls_total,
        max_cls=0.10,
        steps=steps,
    )


class TestFlows(unittest.TestCase):
    def test_flow_spec_loading_and_validation(self):
        raw = {
            "name": "checkout-smoke",
            "description": "Verify responsive navigation and form entry",
            "viewport": "mobile",
            "max_cls": 0.08,
            "steps": [
                {"action": "goto", "url": "http://127.0.0.1:4173/", "state_name": "Landing"},
                {"action": "click", "selector": "button.next", "state_name": "Details"},
                {"action": "click", "selector": "button.slow", "budget_ms": 250, "state_name": "Confirm"},
                {"action": "type", "selector": "#email", "text": "test@example.com"},
                {"action": "press", "key": "Escape"},
                {"action": "wait_for", "selector": "#done", "timeout_ms": 2000},
                {"action": "sleep", "ms": 50},
                {"action": "assert_dom", "expr": "document.title.length > 0"},
                {"action": "set_offline", "offline": True},
                {"action": "screenshot", "label": "Offline Banner"},
            ],
        }
        with TemporaryDirectory() as td:
            p = Path(td) / "flow.json"
            p.write_text(json.dumps(raw), encoding="utf-8")
            spec = FlowSpec.from_file(p)

        self.assertEqual(spec.name, "checkout-smoke")
        self.assertEqual(spec.max_cls, 0.08)
        self.assertEqual(len(spec.steps), 10)
        # Click defaults to 100ms budget unless overridden
        self.assertEqual(spec.steps[1].budget_ms, 100.0)
        self.assertEqual(spec.steps[2].budget_ms, 250.0)
        self.assertTrue(spec.steps[9].should_capture)

        with self.assertRaises(ValueError):
            FlowStep(action="hover", selector="#x")
        with self.assertRaises(ValueError):
            FlowStep(action="click", selector="")
        with self.assertRaises(ValueError):
            FlowStep(action="assert_dom", expr="")
        with self.assertRaises(ValueError):
            FlowSpec.from_dict({"name": "empty", "steps": []})

    def test_resolve_viewport(self):
        self.assertEqual(resolve_viewport("mobile"), (374, 812, True))
        self.assertEqual(resolve_viewport("fold-cover"), (374, 844, True))
        self.assertEqual(resolve_viewport("fold-inner"), (768, 720, True))
        self.assertEqual(resolve_viewport("tablet"), (820, 1180, True))
        self.assertEqual(resolve_viewport("tablet-landscape"), (1024, 768, False))
        self.assertEqual(resolve_viewport("desktop"), (1280, 800, False))
        self.assertEqual(resolve_viewport("390x844"), (390, 844, True))
        self.assertEqual(resolve_viewport("1440x900"), (1440, 900, False))
        with self.assertRaises(ValueError):
            resolve_viewport("unknown-device")

    def test_url_and_text_token_redaction(self):
        raw = "http://127.0.0.1:8480/app?token=abc123SECRET&tab=chat&api_key=xyz987&my_secret=foo#access_token=bar"
        red = redact_url(raw)
        self.assertNotIn("abc123SECRET", red)
        self.assertNotIn("xyz987", red)
        self.assertNotIn("foo", red)
        self.assertNotIn("bar", red)
        self.assertIn("token=REDACTED", red)
        self.assertIn("api_key=REDACTED", red)
        self.assertIn("my_secret=REDACTED", red)
        self.assertIn("access_token=REDACTED", red)
        self.assertIn("tab=chat", red)

        cred_url = "https://alice:hunter2@example.test/path?key=k123"
        red_cred = redact_url(cred_url)
        self.assertNotIn("hunter2", red_cred)
        self.assertNotIn("k123", red_cred)
        self.assertIn("alice:REDACTED@example.test", red_cred)

        log_line = "Failed loading http://localhost:3000/ws?token=super_secret_99&view=1 (500)"
        red_log = redact_urls_in_text(log_line)
        self.assertNotIn("super_secret_99", red_log)
        self.assertIn("token=REDACTED", red_log)
        self.assertIn("view=1", red_log)

    def test_step_and_flow_budget_evaluation(self):
        status, ok, notes = evaluate_step_budget(delta_ms=48.2, budget_ms=100.0, cls_delta=0.005, max_cls_delta=0.05)
        self.assertEqual(status, "PASS")
        self.assertTrue(ok)
        self.assertEqual(notes, [])

        status, ok, notes = evaluate_step_budget(delta_ms=132.4, budget_ms=100.0)
        self.assertEqual(status, "FAIL")
        self.assertFalse(ok)
        self.assertIn("132.4ms exceeded budget 100ms", notes[0])

        status, ok, notes = evaluate_step_budget(delta_ms=25.0, budget_ms=100.0, cls_delta=0.08, max_cls_delta=0.02)
        self.assertEqual(status, "FAIL")
        self.assertFalse(ok)
        self.assertIn("CLS delta", notes[0])

        rep = _sample_report(include_failure=False)
        verdict, findings = evaluate_flow_budgets(rep.steps, cls_total=0.02, max_cls=0.10, console_errors=[], max_console_errors=0, failed_requests=[], max_failed_requests=0)
        self.assertEqual(verdict, "PASS")
        self.assertEqual(findings, [])

        verdict_cls, findings_cls = evaluate_flow_budgets(
            rep.steps,
            cls_total=0.18,
            max_cls=0.10,
            console_errors=[{"message": "TypeError"}],
            max_console_errors=0,
            failed_requests=[{"status": 500}],
            max_failed_requests=0,
        )
        self.assertEqual(verdict_cls, "FAIL")
        self.assertEqual(len(findings_cls), 3)

        rep_emoji = _sample_report(include_failure=False)
        rep_emoji.steps[0].emoji_count = 1
        rep_emoji.steps[0].emoji_samples = [{"codepoints": "U+1F680", "source": "text", "el": "button.cta"}]
        verdict_em, findings_em = evaluate_flow_budgets(
            rep_emoji.steps,
            cls_total=0.01,
            max_cls=0.10,
            console_errors=[],
            max_console_errors=0,
            failed_requests=[],
            max_failed_requests=0,
            max_emojis=0,
        )
        self.assertEqual(verdict_em, "FAIL")
        self.assertTrue(any("emoji" in f.lower() and "U+1F680" in f for f in findings_em))

    def test_select_keyframes_caps_at_six_preserving_boundaries_and_failures(self):
        with TemporaryDirectory() as td:
            steps = []
            for i in range(1, 10):
                p = _make_png(Path(td) / f"f{i}.png", shade=20 + i * 10)
                steps.append(
                    FlowStepResult(
                        index=i,
                        action="click",
                        label=f"Step {i}",
                        state_name=f"State {i}",
                        t_ms=i * 100.0,
                        delta_ms=30.0,
                        budget_ms=100.0,
                        budget_ok=i != 5,
                        cls_total=0.0,
                        cls_delta=0.0,
                        status="FAIL" if i == 5 else "PASS",
                        screenshot_path=str(p),
                    )
                )
            chosen = select_keyframes(steps, max_frames=6)
            indices = [s.index for s in chosen]
            self.assertEqual(len(chosen), 6)
            self.assertEqual(indices[0], 1)
            self.assertEqual(indices[-1], 9)
            self.assertIn(5, indices)

    def test_mermaid_generation_and_sanitization(self):
        rep = _sample_report(include_failure=True)
        rep.systemone = SystemOneFlowResult(
            verdict="PASS",
            elapsed_ms=240.0,
            frames_sent=4,
            scores={"immediate_feedback": 0.88, "smooth_continuity": 0.84, "flow_completed": 0.91},
            mean_noul=0.8767,
            primary_flow_friction="none",
        )

        seq = render_timing_sequence_mermaid(rep)
        self.assertTrue(seq.startswith("sequenceDiagram\n"))
        self.assertIn("autonumber", seq)
        self.assertIn("actor User", seq)
        self.assertIn("participant UI", seq)
        self.assertIn("participant Net", seq)
        self.assertIn("participant Gate", seq)
        self.assertIn("+420ms", seq)
        self.assertIn("PASS (61.5ms <= 100ms)", seq)
        self.assertIn("FAIL (188.0ms > 100ms)", seq)
        self.assertNotIn("secret999", seq)
        self.assertNotIn("<script>", seq)

        sd = render_state_diagram_mermaid(rep)
        self.assertTrue(sd.startswith("stateDiagram-v2\n"))
        self.assertIn("[*] -->", sd)
        self.assertIn("--> [*]", sd)
        self.assertIn("FAIL", sd)
        self.assertIn("recover", sd)
        self.assertNotIn("secret999", sd)
        self.assertNotIn("<script>", sd)

        md = render_flow_markdown_report(rep)
        self.assertIn("# UX Flow Report: demo-flow", md)
        self.assertIn("```mermaid\nsequenceDiagram", md)
        self.assertIn("```mermaid\nstateDiagram-v2", md)
        self.assertIn("immediate_feedback", md)
        self.assertIn("primary_flow_friction", md)
        self.assertNotIn("topsecret123", md)
        self.assertNotIn("secret999", md)
        self.assertIn("token=REDACTED", md)

        self.assertNotIn(";", sanitize_mermaid_text('bad; "quoted" #hash <tag>'))

    def test_multiframe_systemone_integration_and_graceful_skip(self):
        captured: list[dict] = []

        def mock_ok(_path, body):
            captured.append(body)
            return 200, {
                "answers": {
                    "immediate_feedback": {"noul": 0.86},
                    "smooth_continuity": {"noul": 0.81},
                    "flow_completed": {"noul": 0.90},
                    "primary_flow_friction": {
                        "choice": "none",
                        "probabilities": {
                            "none": 0.85,
                            "dead_click": 0.05,
                            "layout_jump": 0.04,
                            "stuck_loading": 0.02,
                            "lost_focus": 0.02,
                            "broken_state": 0.02,
                        },
                    },
                }
            }

        def mock_reject(_path, _body):
            return 422, {"detail": "multi-image not supported"}

        with TemporaryDirectory() as td:
            shots = [_make_png(Path(td) / f"s{i}.png", shade=30 + i * 20) for i in range(4)]
            rep = _sample_report(shot_paths=shots, include_failure=True)

            with _MockHTTPServer(mock_ok) as url:
                cfg = GateConfig(systemone_url=url)
                res = evaluate_flow_systemone(rep, cfg)
                self.assertEqual(res.verdict, "PASS")
                self.assertEqual(res.frames_sent, 4)
                self.assertEqual(res.primary_flow_friction, "none")
                self.assertAlmostEqual(res.scores["immediate_feedback"], 0.86, places=3)
                self.assertEqual(len(captured), 1)
                payload = captured[0]
                self.assertEqual(len(payload["media"]), 4)
                self.assertEqual(payload["state"]["keyframes"][0]["image"], "<image:1>")
                self.assertEqual(payload["state"]["keyframes"][3]["image"], "<image:4>")
                self.assertEqual(set(payload["questions"].keys()), set(FLOW_SYSTEMONE_QUESTIONS.keys()))

            # Graceful SKIP when server rejects multi-image payload
            with _MockHTTPServer(mock_reject) as bad_url:
                res_rej = evaluate_flow_systemone(rep, GateConfig(systemone_url=bad_url))
                self.assertEqual(res_rej.verdict, "SKIP")

            # Graceful SKIP when endpoint is unreachable
            res_off = evaluate_flow_systemone(rep, GateConfig(systemone_url="http://127.0.0.1:1", systemone_timeout_s=1.0))
            self.assertEqual(res_off.verdict, "SKIP")

            # Graceful SKIP when unset
            res_unset = evaluate_flow_systemone(rep, GateConfig(systemone_url=""))
            self.assertEqual(res_unset.verdict, "SKIP")

    def test_cli_flow_arg_parsing(self):
        parser = build_parser()
        args = parser.parse_args([
            "flow",
            "--spec", "my_flow.json",
            "--url", "http://127.0.0.1:3000/",
            "--viewport", "mobile",
            "--out", "/tmp/flow-out",
            "--no-systemone",
        ])
        self.assertEqual(args.cmd, "flow")
        self.assertEqual(args.spec, "my_flow.json")
        self.assertEqual(args.url, "http://127.0.0.1:3000/")
        self.assertEqual(args.viewport, "mobile")
        self.assertEqual(args.out, "/tmp/flow-out")
        self.assertTrue(args.no_systemone)


if __name__ == "__main__":
    unittest.main()
