"""Unit tests for ui_gate.flows, ui_gate.mermaid, and ui-gate flow CLI."""
from __future__ import annotations

import asyncio
import base64
import http.server
import io
import json
import subprocess
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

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
    _encode_keyframe_data_uri,
    _parse_key_chord,
    _run_flow_async,
    evaluate_flow_budgets,
    evaluate_flow_systemone,
    evaluate_step_budget,
    redact_url,
    redact_urls_in_text,
    resolve_viewport,
    run_flow,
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

            with _MockHTTPServer(mock_reject) as bad_url:
                res_rej = evaluate_flow_systemone(rep, GateConfig(systemone_url=bad_url))
                self.assertEqual(res_rej.verdict, "SKIP")

            res_off = evaluate_flow_systemone(rep, GateConfig(systemone_url="http://127.0.0.1:1", systemone_timeout_s=1.0))
            self.assertEqual(res_off.verdict, "SKIP")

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

    def test_helper_edge_cases_and_validation(self):
        self.assertEqual(redact_url(""), "")
        self.assertEqual(redact_url("https://justuser@example.test/p"), "https://REDACTED@example.test/p")
        bad_url = "http://[::1/?token=leak99"
        red_bad = redact_url(bad_url)
        self.assertNotIn("leak99", red_bad)
        self.assertIn("token=REDACTED", red_bad)
        self.assertEqual(redact_urls_in_text(""), "")

        with self.assertRaises(ValueError):
            resolve_viewport("0x800")
        with self.assertRaises(ValueError):
            resolve_viewport("800x-10")

        with self.assertRaises(ValueError):
            FlowStep(action="press", key="")
        with self.assertRaises(ValueError):
            FlowStep(action="wait_for")
        with self.assertRaises(ValueError):
            FlowStep.from_dict("not-a-dict")  # type: ignore[arg-type]

        self.assertEqual(FlowStep(action="screenshot").label, "screenshot")
        self.assertEqual(FlowStep(action="type", selector="#q", clear=True, text="").label, "clear #q")
        self.assertEqual(FlowStep(action="set_offline", offline=False).label, "go online")
        self.assertFalse(FlowStep(action="click", selector="#b", capture=False).should_capture)
        self.assertTrue(FlowStep(action="sleep", ms=10, capture=True).should_capture)

        with self.assertRaises(ValueError):
            FlowSpec(name="   ", steps=[FlowStep(action="sleep")])
        with self.assertRaises(ValueError):
            FlowSpec(name="valid", steps=[])
        with self.assertRaises(ValueError):
            FlowSpec.from_dict(["not-a-dict"])  # type: ignore[arg-type]

        five_spec = FlowSpec(name="five", steps=[FlowStep(action="sleep")], require_five_states=True)
        self.assertEqual(five_spec.required_states, ("empty", "loading", "streaming", "error", "dense"))

        rep = _sample_report(include_failure=False)
        rep.state_coverage = {"required": ["empty"], "present": ["empty"], "missing": [], "findings": []}
        rep_dict = rep.to_dict()
        self.assertIn("state_coverage", rep_dict)
        self.assertEqual(rep_dict["state_coverage"]["required"], ["empty"])

    def test_parse_key_chord_variants(self):
        self.assertEqual(_parse_key_chord("Escape"), (0, "Escape", "Escape", 27, ""))
        self.assertEqual(_parse_key_chord("Enter"), (0, "Enter", "Enter", 13, "\r"))
        self.assertEqual(_parse_key_chord("Control+Shift+Tab"), (10, "Tab", "Tab", 9, "\t"))
        self.assertEqual(_parse_key_chord("a"), (0, "a", "KeyA", ord("A"), "a"))
        self.assertEqual(_parse_key_chord("Control+a"), (2, "a", "KeyA", ord("A"), ""))
        self.assertEqual(_parse_key_chord("5"), (0, "5", "Digit5", ord("5"), "5"))
        self.assertEqual(_parse_key_chord("-"), (0, "-", "", ord("-"), "-"))
        self.assertEqual(_parse_key_chord("Meta+F12"), (4, "F12", "F12", 0, ""))

    def test_step_and_flow_budget_extended_branches(self):
        status, ok, notes = evaluate_step_budget(
            delta_ms=10.0,
            budget_ms=100.0,
            action_error="failed at http://127.0.0.1/?token=secret42",
        )
        self.assertEqual(status, "FAIL")
        self.assertTrue(ok)
        self.assertNotIn("secret42", notes[0])
        self.assertIn("token=REDACTED", notes[0])

        rep = _sample_report(include_failure=True)
        rep.steps[2].detail = ""
        rep.steps[0].overflow_x_px = 18
        rep.steps[0].slop_flag_count = 2
        rep.steps[0].slop_flags = [{"kind": "neon_glow", "el": "div.card"}]
        verdict, findings = evaluate_flow_budgets(
            rep.steps,
            cls_total=0.02,
            max_cls=0.10,
            console_errors=[],
            max_console_errors=0,
            failed_requests=[],
            max_failed_requests=0,
            allow_emojis=True,
            check_overflow=True,
            check_slop=True,
            required_states=("empty", "error"),
        )
        self.assertEqual(verdict, "FAIL")
        self.assertTrue(any("Step 3" in f for f in findings))
        self.assertTrue(any("Horizontal overflow +18px" in f for f in findings))
        self.assertTrue(any("[UI-T1-SLOP]" in f and "neon_glow@div.card" in f for f in findings))
        self.assertTrue(any("UI-T1-FIVE-STATE" in f for f in findings))

        verdict_disabled, findings_disabled = evaluate_flow_budgets(
            _sample_report(include_failure=False).steps,
            cls_total=0.01,
            max_cls=0.10,
            console_errors=[],
            max_console_errors=0,
            failed_requests=[],
            max_failed_requests=0,
            allow_emojis=True,
            check_overflow=False,
            check_slop=False,
        )
        self.assertEqual(verdict_disabled, "PASS")
        self.assertEqual(findings_disabled, [])

    def test_select_keyframes_and_encode_resize_and_systemone_branches(self):
        with TemporaryDirectory() as td:
            shots = [_make_png(Path(td) / f"k{i}.png", shade=20 + i * 10) for i in range(6)]
            steps = [
                FlowStepResult(
                    index=i + 1,
                    action="click",
                    label=f"Step {i + 1}",
                    state_name=f"S{i + 1}",
                    t_ms=(i + 1) * 50.0,
                    delta_ms=20.0,
                    budget_ms=100.0,
                    budget_ok=i not in (1, 2, 3),
                    cls_total=0.0,
                    cls_delta=0.0,
                    status="FAIL" if i in (1, 2, 3) else "PASS",
                    screenshot_path=str(shots[i]),
                )
                for i in range(6)
            ]
            self.assertEqual(select_keyframes(steps, max_frames=0), [])
            single = select_keyframes(steps, max_frames=1)
            self.assertEqual([s.index for s in single], [6])

            full_fail = select_keyframes(steps, max_frames=4)
            self.assertEqual(len(full_fail), 4)
            self.assertEqual(full_fail[0].index, 1)
            self.assertEqual(full_fail[-1].index, 6)

            dup_rounded_steps = [
                FlowStepResult(
                    index=i + 1,
                    action="click",
                    label=f"Step {i + 1}",
                    state_name=f"S{i + 1}",
                    t_ms=float(i * 10),
                    delta_ms=10.0,
                    budget_ms=100.0,
                    budget_ok=True,
                    cls_total=0.0,
                    cls_delta=0.0,
                    status="PASS",
                    screenshot_path=str(shots[i % len(shots)]),
                )
                for i in range(5)
            ]
            dup_rounded_steps[2].status = "FAIL"
            picked = select_keyframes(dup_rounded_steps, max_frames=4)
            self.assertEqual(len(picked), 4)

            data_uri = _encode_keyframe_data_uri(shots[0], max_dim=48)
            self.assertTrue(data_uri.startswith("data:image/png;base64,"))
            raw_bytes = base64.b64decode(data_uri.split(",", 1)[1])
            with Image.open(io.BytesIO(raw_bytes)) as im:
                self.assertLessEqual(max(im.size), 48)

            no_shots_rep = _sample_report(shot_paths=[], include_failure=False)
            res_no_shots = evaluate_flow_systemone(no_shots_rep, GateConfig(systemone_url="http://127.0.0.1:9999"))
            self.assertEqual(res_no_shots.verdict, "SKIP")
            self.assertIn("No keyframe PNGs", res_no_shots.findings[0])

            rep = _sample_report(shot_paths=shots[:2], include_failure=False)

            class _FakeStatusResp:
                status = 502

                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    return False

                def read(self):
                    return b"{}"

            with mock.patch("ui_gate.flows.urllib.request.urlopen", return_value=_FakeStatusResp()):
                res_502 = evaluate_flow_systemone(
                    rep,
                    GateConfig(systemone_url="http://127.0.0.1:9999", systemone_api_key="tok-secret"),
                )
            self.assertEqual(res_502.verdict, "SKIP")
            self.assertIn("HTTP 502", res_502.findings[0])

            def mock_missing_answers(_path, _body):
                return 200, {"answers": {}}

            with _MockHTTPServer(mock_missing_answers) as url:
                res_empty = evaluate_flow_systemone(rep, GateConfig(systemone_url=url))
            self.assertEqual(res_empty.verdict, "SKIP")
            self.assertIn("missing 'answers'", res_empty.findings[0])

            def mock_friction_fail(_path, _body):
                return 200, {
                    "answers": {
                        "immediate_feedback": {"noul": 0.62},
                        "smooth_continuity": {"noul": 0.60},
                        "flow_completed": {"noul": 0.61},
                        "primary_flow_friction": {
                            "choice": "dead_click",
                            "probabilities": {"none": 0.30, "dead_click": 0.70},
                        },
                    }
                }

            with _MockHTTPServer(mock_friction_fail) as url:
                res_fail = evaluate_flow_systemone(
                    rep,
                    GateConfig(systemone_url=url, systemone_api_key="secret-k"),
                )
            self.assertEqual(res_fail.verdict, "FAIL")
            self.assertEqual(res_fail.primary_flow_friction, "dead_click")
            self.assertTrue(any("dead_click" in f for f in res_fail.findings))

            def mock_abstain(_path, _body):
                return 200, {
                    "answers": {
                        "immediate_feedback": {"noul": 0.50},
                        "smooth_continuity": {"noul": 0.52},
                        "flow_completed": {"noul": 0.50},
                        "primary_flow_friction": {
                            "choice": "none",
                            "probabilities": {"none": 0.80, "dead_click": 0.20},
                        },
                    }
                }

            with _MockHTTPServer(mock_abstain) as url:
                res_abstain = evaluate_flow_systemone(
                    rep,
                    GateConfig(systemone_url=url, systemone_api_key="secret-k"),
                )
            self.assertEqual(res_abstain.verdict, "ABSTAIN")
            self.assertTrue(any("borderline temporal confidence" in f for f in res_abstain.findings))

            with _MockHTTPServer(mock_abstain) as url:
                with mock.patch("ui_gate.flows._run_flow_async", new=mock.AsyncMock(return_value=rep)):
                    out_rep = run_flow(
                        FlowSpec(name="s1", steps=[FlowStep(action="sleep")]),
                        GateConfig(systemone_url=url),
                        Path(td),
                        use_systemone=True,
                    )
            self.assertIsNotNone(out_rep.systemone)
            self.assertEqual(out_rep.systemone.verdict, "ABSTAIN")
            self.assertEqual(out_rep.overall_verdict, "ABSTAIN")

    def test_run_flow_async_full_action_matrix_and_cdp_events(self):
        png_buf = io.BytesIO()
        Image.new("RGB", (64, 64), (30, 80, 120)).save(png_buf, format="PNG")
        png_b64 = base64.b64encode(png_buf.getvalue()).decode("ascii")

        class _FakeProc:
            def __init__(self, wait_raises: bool = False):
                self.terminated = 0
                self.killed = 0
                self.wait_raises = wait_raises

            def terminate(self):
                self.terminated += 1

            def wait(self, timeout=None):
                if self.wait_raises:
                    raise subprocess.TimeoutExpired("chromium", timeout or 1)
                return 0

            def kill(self):
                self.killed += 1

        class _FakeHTTPResp:
            def __init__(self, payload: bytes):
                self._payload = payload

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self):
                return self._payload

        class _FakeFlowWS:
            def __init__(self):
                self.sent: list[dict] = []
                self.inbox: asyncio.Queue[str] = asyncio.Queue()
                self.wait_selector_polls = 0
                self.screenshot_calls = 0

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def send(self, raw: str):
                msg = json.loads(raw)
                self.sent.append(msg)
                rid = msg["id"]
                method = msg["method"]
                params = msg.get("params") or {}

                if method == "Page.navigate":
                    events = [
                        {
                            "method": "Runtime.consoleAPICalled",
                            "params": {"type": "log", "args": [{"value": "ignored info"}]},
                        },
                        {
                            "method": "Runtime.consoleAPICalled",
                            "params": {
                                "type": "error",
                                "args": [{"value": "err"}, {"description": "http://127.0.0.1/?token=secret1"}],
                            },
                        },
                        {
                            "method": "Runtime.exceptionThrown",
                            "params": {"exceptionDetails": {"exception": {"description": "ReferenceError: boom"}}},
                        },
                        {
                            "method": "Log.entryAdded",
                            "params": {"entry": {"level": "info", "text": "skip"}},
                        },
                        {
                            "method": "Log.entryAdded",
                            "params": {
                                "entry": {
                                    "level": "error",
                                    "source": "security",
                                    "text": "blocked http://127.0.0.1/?api_key=k9",
                                    "url": "http://127.0.0.1/app?token=t9",
                                }
                            },
                        },
                        {
                            "method": "Network.requestWillBeSent",
                            "params": {"requestId": "r1", "request": {"url": "http://127.0.0.1/api?token=abc", "method": "POST"}},
                        },
                        {
                            "method": "Network.requestWillBeSent",
                            "params": {"requestId": "r2", "request": {"url": "data:text/plain,hi", "method": "GET"}},
                        },
                        {
                            "method": "Network.requestWillBeSent",
                            "params": {"requestId": "r3", "request": {"url": "http://127.0.0.1/fail", "method": "GET"}},
                        },
                        {
                            "method": "Network.responseReceived",
                            "params": {"requestId": "r1", "response": {"status": 500, "url": "http://127.0.0.1/api?token=abc"}},
                        },
                        {
                            "method": "Network.responseReceived",
                            "params": {"requestId": "r2", "response": {"status": 200, "url": "data:text/plain,hi"}},
                        },
                        {
                            "method": "Network.loadingFailed",
                            "params": {"requestId": "r3", "canceled": True, "errorText": "net::ERR_ABORTED"},
                        },
                        {
                            "method": "Network.loadingFailed",
                            "params": {"requestId": "r2", "canceled": False, "errorText": "net::ERR_FAILED"},
                        },
                        {
                            "method": "Network.loadingFailed",
                            "params": {"requestId": "r3", "canceled": False, "errorText": "net::ERR_INTERNET_DISCONNECTED"},
                        },
                        {"method": "Page.loadEventFired", "params": {}},
                    ]
                    for ev in events:
                        self.inbox.put_nowait(json.dumps(ev))
                    self.inbox.put_nowait(json.dumps({"id": rid, "result": {}}))
                    return

                if method == "Page.captureScreenshot":
                    self.screenshot_calls += 1
                    if self.screenshot_calls == 2:
                        self.inbox.put_nowait(json.dumps({"id": rid, "error": {"message": "capture busy"}}))
                    else:
                        self.inbox.put_nowait(json.dumps({"id": rid, "result": {"data": png_b64}}))
                    return

                if method == "Runtime.evaluate":
                    expr = params.get("expression", "")
                    if "window.__uiGateCls || 0" in expr:
                        val = 0.01
                    elif "requestAnimationFrame" in expr:
                        val = True
                    elif "scrollIntoView" in expr and "found: true" in expr:
                        if "#visible-btn" in expr:
                            val = {"found": True, "visible": True, "x": 50, "y": 40}
                        elif "#hidden-btn" in expr:
                            val = {"found": True, "visible": False, "x": 0, "y": 0}
                        else:
                            val = {"found": False}
                    elif "isContentEditable" in expr:
                        val = "#input-ok" in expr
                    elif "emojiCount" in expr:
                        val = {
                            "emojiCount": 1,
                            "emojiSample": [{"codepoints": "U+1F680", "source": "text", "el": "button.cta"}],
                        }
                    elif "document.documentElement.scrollWidth" in expr:
                        val = 16
                    elif "slopFlagCount" in expr:
                        val = {
                            "slopFlagCount": 1,
                            "slopFlags": [{"kind": "gradient_text", "el": "h1.hero"}],
                        }
                    elif "st.visibility !== 'hidden'" in expr:
                        if "#eventually-ready" in expr:
                            self.wait_selector_polls += 1
                            val = self.wait_selector_polls >= 2
                        else:
                            val = False
                    elif expr == "Boolean(window.ready)":
                        val = True
                    elif expr == "Boolean(window.good)":
                        val = True
                    elif expr == "Boolean(window.bad)":
                        val = False
                    elif expr == "Boolean(window.throws)":
                        self.inbox.put_nowait(
                            json.dumps(
                                {
                                    "id": rid,
                                    "result": {
                                        "exceptionDetails": {
                                            "exception": {"description": "TypeError at http://127.0.0.1/?token=oops"}
                                        }
                                    },
                                }
                            )
                        )
                        return
                    else:
                        val = True
                    self.inbox.put_nowait(json.dumps({"id": rid, "result": {"result": {"value": val}}}))
                    return

                self.inbox.put_nowait(json.dumps({"id": rid, "result": {}}))

            async def recv(self) -> str:
                return await self.inbox.get()

        fake_ws = _FakeFlowWS()
        fake_proc = _FakeProc()
        spec = FlowSpec(
            name="full-matrix",
            viewport="mobile",
            steps=[
                FlowStep(action="goto", url="http://127.0.0.1:4173/?token=topsecret", ms=0, ui_state="empty"),
                FlowStep(action="goto", url="", ms=0, capture=False),
                FlowStep(action="click", selector="#visible-btn", ui_state="loading"),
                FlowStep(action="click", selector="#hidden-btn", capture=False),
                FlowStep(action="click", selector="#missing-btn", capture=False),
                FlowStep(action="type", selector="#input-ok", clear=True, text="hello", capture=False),
                FlowStep(action="type", selector="#input-missing", text="hello", capture=False),
                FlowStep(action="press", selector="#input-ok", key="Enter", capture=False),
                FlowStep(action="press", key="Control+a", capture=False),
                FlowStep(action="wait_for", selector="#eventually-ready", timeout_ms=300, capture=False),
                FlowStep(action="wait_for", expr="window.ready", timeout_ms=200, capture=False),
                FlowStep(action="wait_for", selector="#never-appears", timeout_ms=60, capture=False),
                FlowStep(action="sleep", ms=10, capture=False),
                FlowStep(action="assert_dom", expr="window.good", capture=False),
                FlowStep(action="assert_dom", expr="window.bad", capture=False),
                FlowStep(action="assert_dom", expr="window.throws", capture=False),
                FlowStep(action="set_offline", offline=True, capture=False),
                FlowStep(action="set_offline", offline=False, capture=False),
                FlowStep(action="screenshot", label="Final Snap"),
            ],
        )
        cfg = GateConfig(auth_header="X-Auth", auth_token="secret-header")
        cdp_list = b'[{"type": "page", "webSocketDebuggerUrl": "ws://127.0.0.1:9222/page/1"}]'

        with TemporaryDirectory() as td:
            with (
                mock.patch("ui_gate.flows.subprocess.Popen", return_value=fake_proc),
                mock.patch("ui_gate.flows.urllib.request.urlopen", return_value=_FakeHTTPResp(cdp_list)),
                mock.patch("websockets.connect", return_value=fake_ws),
            ):
                rep = asyncio.run(_run_flow_async(spec, cfg, Path(td)))

        self.assertEqual(fake_proc.terminated, 1)
        self.assertEqual(rep.overall_verdict, "FAIL")
        self.assertEqual(rep.target_url, "http://127.0.0.1:4173/?token=REDACTED")
        self.assertEqual(len(rep.console_errors), 3)
        self.assertEqual(len(rep.failed_requests), 2)
        self.assertEqual(rep.emoji_count, 1)
        self.assertEqual(rep.overflow_x_px, 16)
        self.assertEqual(rep.slop_flag_count, 1)
        self.assertEqual(len(rep.emoji_samples), 3)
        self.assertEqual(len(rep.slop_flags), 3)
        self.assertTrue(any(m["method"] == "Network.setExtraHTTPHeaders" for m in fake_ws.sent))
        self.assertTrue(any(m["method"] == "Input.dispatchMouseEvent" for m in fake_ws.sent))
        self.assertTrue(any(m["method"] == "Input.insertText" for m in fake_ws.sent))
        self.assertTrue(any(m["method"] == "Input.dispatchKeyEvent" and m["params"]["type"] == "char" for m in fake_ws.sent))
        self.assertTrue(any(m["method"] == "Network.emulateNetworkConditions" for m in fake_ws.sent))
        self.assertEqual(rep.steps[1].status, "FAIL")
        self.assertIn("no URL", rep.steps[1].detail)
        self.assertEqual(rep.steps[4].status, "FAIL")
        self.assertIn("Element not found for click", rep.steps[4].detail)
        self.assertEqual(rep.steps[6].status, "FAIL")
        self.assertIn("Element not found for type", rep.steps[6].detail)
        self.assertEqual(rep.steps[11].status, "FAIL")
        self.assertIn("Timed out", rep.steps[11].detail)
        self.assertEqual(rep.steps[14].status, "FAIL")
        self.assertIn("DOM assertion failed", rep.steps[14].detail)
        self.assertEqual(rep.steps[15].status, "FAIL")
        self.assertIn("token=REDACTED", rep.steps[15].detail)
        self.assertIn("screenshot failed", rep.steps[2].detail)

    def test_run_flow_async_startup_failure_and_kill_fallback(self):
        class _HungProc:
            def __init__(self):
                self.terminated = 0
                self.killed = 0

            def terminate(self):
                self.terminated += 1

            def wait(self, timeout=None):
                raise subprocess.TimeoutExpired("chromium", timeout or 1)

            def kill(self):
                self.killed += 1

        hung = _HungProc()
        spec = FlowSpec(name="startup-fail", steps=[FlowStep(action="sleep", ms=10, capture=False)])

        with TemporaryDirectory() as td:
            with (
                mock.patch("ui_gate.flows.subprocess.Popen", return_value=hung),
                mock.patch("ui_gate.flows.urllib.request.urlopen", side_effect=OSError("refused")),
                mock.patch("ui_gate.flows.asyncio.sleep", new=mock.AsyncMock(return_value=None)),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    asyncio.run(_run_flow_async(spec, GateConfig(), Path(td)))

        self.assertIn("Chromium CDP failed to start", str(ctx.exception))
        self.assertEqual(hung.terminated, 1)
        self.assertEqual(hung.killed, 1)


if __name__ == "__main__":
    unittest.main()
