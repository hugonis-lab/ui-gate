"""Direct unit tests for ui_gate.tiers.tier3_systemone (zero external network or GPU required)."""
from __future__ import annotations

import base64
import http.server
import json
import threading
import unittest
import urllib.error
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest import mock

from PIL import Image

from ui_gate.config import GateConfig
from ui_gate.core import GateContext, ScreenSample, TierRegistry, TierResult, run_pipeline
from ui_gate.tiers.tier3_systemone import (
    DEFAULT_UI_QUESTIONS,
    NOUL_KEYS,
    Tier3SystemOnePlugin,
    classify_verdict,
)


class _RecordingHTTPServer:
    """Loopback HTTP server that records incoming requests and serves configurable responses."""

    def __init__(self, handler_fn):
        self.requests: list[dict[str, Any]] = []
        recorded = self.requests

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length).decode("utf-8") if length else ""
                parsed_body = json.loads(raw_body) if raw_body else None
                headers = {k.lower(): v for k, v in self.headers.items()}
                recorded.append({"path": self.path, "headers": headers, "body": parsed_body})

                code, resp = handler_fn(self.path, headers, parsed_body)
                if isinstance(resp, (bytes, bytearray)):
                    out = bytes(resp)
                    ctype = "application/octet-stream"
                elif isinstance(resp, str):
                    out = resp.encode("utf-8")
                    ctype = "text/plain; charset=utf-8"
                else:
                    out = json.dumps(resp).encode("utf-8")
                    ctype = "application/json"

                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, *args):
                pass

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.srv.server_address[1]
        self.thread = threading.Thread(
            target=self.srv.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.srv.shutdown()
        self.srv.server_close()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


def _make_png(path: Path, size: tuple[int, int] = (32, 32), color: tuple[int, int, int] = (24, 32, 48)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="PNG")
    return path


def _make_sample(path: Path, slug: str = "dashboard", label: str = "dashboard-mobile") -> ScreenSample:
    return ScreenSample(
        slug=slug,
        label=label,
        viewport=(390, 844),
        raw_path=path,
        norm_path=path,
    )


def _noul_answers(
    value: float = 0.80,
    *,
    ship_ready: float | None = None,
    defect_choice: str | None = "none",
    defect_probs: dict[str, float] | None = None,
    design_score: float | None = 4.2,
) -> dict[str, Any]:
    answers: dict[str, Any] = {k: {"noul": value} for k in NOUL_KEYS}
    if ship_ready is not None:
        answers["ship_ready"] = {"noul": ship_ready}
    defect_obj: dict[str, Any] = {}
    if defect_choice is not None:
        defect_obj["choice"] = defect_choice
    if defect_probs is not None:
        defect_obj["probabilities"] = defect_probs
    answers["primary_defect"] = defect_obj
    if design_score is not None:
        answers["design_quality"] = {"score": design_score}
    return {"answers": answers}


class TestTier3ConstantsAndClassifyVerdict(unittest.TestCase):
    def test_default_questions_schema_and_noul_keys(self):
        self.assertEqual(
            NOUL_KEYS,
            (
                "clear_hierarchy",
                "legible_contrast",
                "clean_layout",
                "low_clutter",
                "touch_ergonomics",
                "ship_ready",
            ),
        )
        for key in NOUL_KEYS:
            self.assertIn(key, DEFAULT_UI_QUESTIONS)
            self.assertEqual(DEFAULT_UI_QUESTIONS[key]["type"], "noul")
            self.assertTrue(DEFAULT_UI_QUESTIONS[key]["instructions"].strip())

        defect_q = DEFAULT_UI_QUESTIONS["primary_defect"]
        self.assertEqual(defect_q["type"], "choice")
        self.assertEqual(
            set(defect_q["criteria"].keys()),
            {"none", "contrast_clutter", "overlap_overflow", "broken_hierarchy"},
        )

        score_q = DEFAULT_UI_QUESTIONS["design_quality"]
        self.assertEqual(score_q["type"], "score")
        self.assertEqual(len(score_q["criteria"]), 5)

    def test_classify_verdict_default_boundaries(self):
        # Exact PASS threshold boundary
        self.assertEqual(classify_verdict(0.62, 0.55, "none"), "PASS")
        self.assertEqual(classify_verdict(0.95, 0.90, "none"), "PASS")

        # Mean meets pass threshold, but ship_ready is just below pass_ship -> ABSTAIN
        self.assertEqual(classify_verdict(0.85, 0.5499, "none"), "ABSTAIN")

        # ship_ready high, but mean_noul is just below pass_mean -> ABSTAIN
        self.assertEqual(classify_verdict(0.6199, 0.95, "none"), "ABSTAIN")

        # Exact fail_mean boundary is NOT fail (strictly `< fail_mean` fails) -> ABSTAIN
        self.assertEqual(classify_verdict(0.40, 0.40, "none"), "ABSTAIN")

        # Below fail_mean -> FAIL even with no primary defect
        self.assertEqual(classify_verdict(0.3999, 0.90, "none"), "FAIL")
        self.assertEqual(classify_verdict(0.0, 0.0, "none"), "FAIL")

        # Any non-"none" primary defect forces FAIL regardless of high noul scores
        for defect in ("contrast_clutter", "overlap_overflow", "broken_hierarchy", "emoji_chrome"):
            with self.subTest(defect=defect):
                self.assertEqual(classify_verdict(0.99, 0.99, defect), "FAIL")

    def test_classify_verdict_custom_thresholds(self):
        self.assertEqual(
            classify_verdict(0.75, 0.70, "none", pass_mean=0.80, pass_ship=0.70, fail_mean=0.50),
            "ABSTAIN",
        )
        self.assertEqual(
            classify_verdict(0.80, 0.70, "none", pass_mean=0.80, pass_ship=0.70, fail_mean=0.50),
            "PASS",
        )
        self.assertEqual(
            classify_verdict(0.49, 0.90, "none", pass_mean=0.80, pass_ship=0.70, fail_mean=0.50),
            "FAIL",
        )


class TestTier3SystemOnePlugin(unittest.TestCase):
    def test_plugin_metadata_and_constructor(self):
        default_plugin = Tier3SystemOnePlugin()
        self.assertEqual(default_plugin.name, "tier3_systemone")
        self.assertEqual(default_plugin.order, 30)
        self.assertIs(default_plugin.questions, DEFAULT_UI_QUESTIONS)

        custom_questions = {
            "clean_layout": {"type": "noul", "instructions": "Layout has zero overlap."},
            "ship_ready": {"type": "noul", "instructions": "Ready to ship."},
        }
        custom_plugin = Tier3SystemOnePlugin(questions=custom_questions)
        self.assertEqual(custom_plugin.questions, custom_questions)

        # Empty mapping falls back to DEFAULT_UI_QUESTIONS
        fallback_plugin = Tier3SystemOnePlugin(questions={})
        self.assertIs(fallback_plugin.questions, DEFAULT_UI_QUESTIONS)

    def test_skip_when_systemone_url_unset(self):
        with TemporaryDirectory() as td:
            p = _make_png(Path(td) / "screen.png")
            cfg = GateConfig(systemone_url="")
            ctx = GateContext(config=cfg)
            with mock.patch("ui_gate.tiers.tier3_systemone.urllib.request.urlopen") as m_open:
                res = Tier3SystemOnePlugin().run(_make_sample(p), ctx)
            m_open.assert_not_called()
            self.assertEqual(res.tier, "tier3_systemone")
            self.assertEqual(res.verdict, "SKIP")
            self.assertEqual(res.elapsed_ms, 0.0)
            self.assertEqual(res.findings, ["UI_GATE_SYSTEMONE_URL unset"])
            self.assertEqual(res.metrics, {})

    def test_pass_base64_media_headers_and_url_normalization(self):
        def handler(_path, _headers, _body):
            return 200, _noul_answers(0.81234, ship_ready=0.77777, defect_choice="none", design_score=4.5678)

        with TemporaryDirectory() as td, _RecordingHTTPServer(handler) as srv:
            p = _make_png(Path(td) / "screen.png")
            raw_bytes = p.read_bytes()
            cfg = GateConfig(
                systemone_url=f"{srv.url}/",
                systemone_api_key="example-placeholder-key",
                systemone_timeout_s=15.0,
            )
            ctx = GateContext(config=cfg, media_root=None)
            res = Tier3SystemOnePlugin().run(_make_sample(p, label="settings-desktop"), ctx)

            self.assertEqual(res.verdict, "PASS")
            self.assertEqual(res.tier, "tier3_systemone")
            self.assertGreaterEqual(res.elapsed_ms, 0.0)
            self.assertEqual(res.findings, [])
            self.assertEqual(res.metrics["top_defect"], "none")
            self.assertEqual(res.metrics["design_score"], 4.568)
            self.assertEqual(res.metrics["ship_ready"], 0.7778)
            self.assertEqual(res.metrics["nouls"]["clear_hierarchy"], 0.8123)
            self.assertEqual(len(res.metrics["nouls"]), 6)

            self.assertEqual(len(srv.requests), 1)
            req = srv.requests[0]
            self.assertEqual(req["path"], "/v1/systemone")
            self.assertEqual(req["headers"]["content-type"], "application/json")
            self.assertEqual(req["headers"]["authorization"], "Bearer example-placeholder-key")
            self.assertEqual(
                req["body"]["state"],
                {
                    "role": "Senior UI/UX Design Gate Auditor",
                    "screen_context": "settings-desktop",
                    "screenshot": "<image:1>",
                },
            )
            self.assertEqual(req["body"]["questions"], DEFAULT_UI_QUESTIONS)
            self.assertEqual(len(req["body"]["media"]), 1)
            media = req["body"]["media"][0]
            self.assertEqual(media["type"], "image")
            self.assertNotIn("path", media)
            self.assertTrue(media["data"].startswith("data:image/png;base64,"))
            decoded = base64.b64decode(media["data"].split(",", 1)[1])
            self.assertEqual(decoded, raw_bytes)

    def test_no_authorization_header_when_api_key_empty(self):
        def handler(_path, _headers, _body):
            return 200, _noul_answers(0.80)

        with TemporaryDirectory() as td, _RecordingHTTPServer(handler) as srv:
            p = _make_png(Path(td) / "screen.png")
            cfg = GateConfig(systemone_url=srv.url, systemone_api_key="")
            res = Tier3SystemOnePlugin().run(_make_sample(p), GateContext(config=cfg))
            self.assertEqual(res.verdict, "PASS")
            self.assertNotIn("authorization", srv.requests[0]["headers"])

    def test_media_root_relative_path_vs_outside_root_fallback(self):
        def handler(_path, _headers, _body):
            return 200, _noul_answers(0.85)

        with TemporaryDirectory() as td, _RecordingHTTPServer(handler) as srv:
            root = Path(td) / "media"
            inside = _make_png(root / "nested" / "home.png")
            outside = _make_png(Path(td) / "other" / "outside.png")

            cfg = GateConfig(systemone_url=srv.url)
            ctx = GateContext(config=cfg, media_root=root)

            res_in = Tier3SystemOnePlugin().run(_make_sample(inside), ctx)
            res_out = Tier3SystemOnePlugin().run(_make_sample(outside), ctx)

            self.assertEqual(res_in.verdict, "PASS")
            self.assertEqual(res_out.verdict, "PASS")

            media_in = srv.requests[0]["body"]["media"][0]
            self.assertEqual(media_in, {"type": "image", "path": str(Path("nested") / "home.png")})

            media_out = srv.requests[1]["body"]["media"][0]
            self.assertEqual(media_out["type"], "image")
            self.assertNotIn("path", media_out)
            self.assertTrue(media_out["data"].startswith("data:image/png;base64,"))

    def test_custom_questions_forwarded_in_payload(self):
        custom_q = {
            "clean_layout": {"type": "noul", "instructions": "Custom layout rule"},
            "legible_contrast": {"type": "noul", "instructions": "Custom APCA contrast rule"},
        }

        def handler(_path, _headers, _body):
            return 200, {
                "answers": {
                    "clean_layout": {"noul": 0.72},
                    "legible_contrast": {"noul": 0.68},
                    "primary_defect": {"choice": "none"},
                }
            }

        with TemporaryDirectory() as td, _RecordingHTTPServer(handler) as srv:
            p = _make_png(Path(td) / "screen.png")
            cfg = GateConfig(systemone_url=srv.url)
            res = Tier3SystemOnePlugin(questions=custom_q).run(_make_sample(p), GateContext(config=cfg))
            self.assertEqual(srv.requests[0]["body"]["questions"], custom_q)
            self.assertEqual(res.verdict, "PASS")
            # ship_ready absent -> falls back to mean_noul (0.70)
            self.assertEqual(res.metrics["mean_noul"], 0.7)
            self.assertEqual(res.metrics["ship_ready"], 0.7)
            self.assertIsNone(res.metrics["design_score"])

    def test_abstain_emits_escalation_finding(self):
        def handler(_path, _headers, _body):
            return 200, _noul_answers(0.58, ship_ready=0.52, defect_choice="none", design_score=2.9)

        with TemporaryDirectory() as td, _RecordingHTTPServer(handler) as srv:
            p = _make_png(Path(td) / "screen.png")
            cfg = GateConfig(systemone_url=srv.url)
            res = Tier3SystemOnePlugin().run(_make_sample(p), GateContext(config=cfg))

            self.assertEqual(res.verdict, "ABSTAIN")
            self.assertEqual(len(res.findings), 1)
            self.assertIn("Borderline confidence", res.findings[0])
            self.assertIn("escalate to Tier 4", res.findings[0])
            self.assertIn("ship_ready=0.520", res.findings[0])

    def test_fail_via_explicit_choice_and_via_probabilities_fallback(self):
        cases = [
            (
                "explicit_choice_wins_over_probs",
                {"choice": "broken_hierarchy", "probabilities": {"none": 0.9, "overlap_overflow": 0.1}},
                "broken_hierarchy",
            ),
            (
                "probabilities_fallback_when_choice_missing",
                {"probabilities": {"none": 0.15, "overlap_overflow": 0.65, "contrast_clutter": 0.20}},
                "overlap_overflow",
            ),
            (
                "probabilities_fallback_when_choice_empty",
                {"choice": "", "probabilities": {"none": 0.20, "contrast_clutter": 0.80}},
                "contrast_clutter",
            ),
        ]

        for name, defect_payload, expected_defect in cases:
            with self.subTest(case=name):
                def handler(_path, _headers, _body, dp=defect_payload):
                    body = _noul_answers(0.90, ship_ready=0.90)
                    body["answers"]["primary_defect"] = dp
                    return 200, body

                with TemporaryDirectory() as td, _RecordingHTTPServer(handler) as srv:
                    p = _make_png(Path(td) / "screen.png")
                    cfg = GateConfig(systemone_url=srv.url)
                    res = Tier3SystemOnePlugin().run(_make_sample(p), GateContext(config=cfg))
                    self.assertEqual(res.verdict, "FAIL")
                    self.assertEqual(res.metrics["top_defect"], expected_defect)
                    self.assertEqual(
                        res.findings,
                        [f"Primary visual defect classified as '{expected_defect}'"],
                    )

    def test_fail_via_low_mean_noul_without_defect(self):
        def handler(_path, _headers, _body):
            return 200, _noul_answers(0.25, ship_ready=0.20, defect_choice="none", design_score=1.0)

        with TemporaryDirectory() as td, _RecordingHTTPServer(handler) as srv:
            p = _make_png(Path(td) / "screen.png")
            cfg = GateConfig(systemone_url=srv.url)
            res = Tier3SystemOnePlugin().run(_make_sample(p), GateContext(config=cfg))
            self.assertEqual(res.verdict, "FAIL")
            self.assertEqual(res.metrics["top_defect"], "none")
            self.assertEqual(res.findings, [])

    def test_partial_and_empty_answers_and_zero_design_score(self):
        # Empty answers -> mean_noul=0.0, ship_ready=0.0, design_score=None -> FAIL
        def empty_handler(_path, _headers, _body):
            return 200, {"answers": {}}

        with TemporaryDirectory() as td, _RecordingHTTPServer(empty_handler) as srv:
            p = _make_png(Path(td) / "screen.png")
            cfg = GateConfig(systemone_url=srv.url)
            res = Tier3SystemOnePlugin().run(_make_sample(p), GateContext(config=cfg))
            self.assertEqual(res.verdict, "FAIL")
            self.assertEqual(res.metrics["mean_noul"], 0.0)
            self.assertEqual(res.metrics["ship_ready"], 0.0)
            self.assertEqual(res.metrics["top_defect"], "none")
            self.assertIsNone(res.metrics["design_score"])
            self.assertEqual(res.metrics["nouls"], {})

        # Partial answers: ignores unknown keys and entries missing "noul", keeps 0.0 design_score
        def partial_handler(_path, _headers, _body):
            return 200, {
                "answers": {
                    "clear_hierarchy": {"noul": 0.70},
                    "legible_contrast": {"not_noul": 0.10},
                    "extra_metric": {"noul": 0.01},
                    "design_quality": {"score": 0},
                }
            }

        with TemporaryDirectory() as td, _RecordingHTTPServer(partial_handler) as srv:
            p = _make_png(Path(td) / "screen.png")
            cfg = GateConfig(systemone_url=srv.url)
            res = Tier3SystemOnePlugin().run(_make_sample(p), GateContext(config=cfg))
            self.assertEqual(res.verdict, "PASS")
            self.assertEqual(res.metrics["nouls"], {"clear_hierarchy": 0.7})
            self.assertEqual(res.metrics["mean_noul"], 0.7)
            self.assertEqual(res.metrics["ship_ready"], 0.7)
            self.assertEqual(res.metrics["design_score"], 0.0)

    def test_config_thresholds_and_timeout_forwarding(self):
        fake_body = json.dumps(_noul_answers(0.70, ship_ready=0.70)).encode("utf-8")

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return fake_body

        with TemporaryDirectory() as td:
            p = _make_png(Path(td) / "screen.png")
            # Raise pass_mean_noul above 0.70 so 0.70 becomes ABSTAIN
            cfg = GateConfig(
                systemone_url="http://127.0.0.1:9999",
                systemone_timeout_s=12.5,
                pass_mean_noul=0.75,
                pass_ship_noul=0.60,
                fail_mean_noul=0.50,
            )
            with mock.patch("ui_gate.tiers.tier3_systemone.urllib.request.urlopen", return_value=_FakeResp()) as m_open:
                res = Tier3SystemOnePlugin().run(_make_sample(p), GateContext(config=cfg))

            self.assertEqual(res.verdict, "ABSTAIN")
            self.assertEqual(m_open.call_count, 1)
            self.assertEqual(m_open.call_args.kwargs["timeout"], 12.5)

    def test_endpoint_failures_return_skip(self):
        # 1) HTTP 503 error
        def err_503(_path, _headers, _body):
            return 503, {"error": "overloaded"}

        with TemporaryDirectory() as td, _RecordingHTTPServer(err_503) as srv:
            p = _make_png(Path(td) / "screen.png")
            res = Tier3SystemOnePlugin().run(_make_sample(p), GateContext(config=GateConfig(systemone_url=srv.url)))
            self.assertEqual(res.verdict, "SKIP")
            self.assertGreaterEqual(res.elapsed_ms, 0.0)
            self.assertTrue(res.findings[0].startswith("System-One endpoint unavailable:"))

        # 2) Malformed JSON body
        def bad_json(_path, _headers, _body):
            return 200, "not-valid-json{{"

        with TemporaryDirectory() as td, _RecordingHTTPServer(bad_json) as srv:
            p = _make_png(Path(td) / "screen.png")
            res = Tier3SystemOnePlugin().run(_make_sample(p), GateContext(config=GateConfig(systemone_url=srv.url)))
            self.assertEqual(res.verdict, "SKIP")
            self.assertTrue(res.findings[0].startswith("System-One endpoint unavailable:"))

        # 3) Network / connection error
        with TemporaryDirectory() as td:
            p = _make_png(Path(td) / "screen.png")
            cfg = GateConfig(systemone_url="http://127.0.0.1:1")
            with mock.patch(
                "ui_gate.tiers.tier3_systemone.urllib.request.urlopen",
                side_effect=urllib.error.URLError("connection refused"),
            ):
                res = Tier3SystemOnePlugin().run(_make_sample(p), GateContext(config=cfg))
            self.assertEqual(res.verdict, "SKIP")
            self.assertIn("connection refused", res.findings[0])

    def test_strict_pipeline_promotes_tier3_abstain_to_fail(self):
        def handler(_path, _headers, _body):
            return 200, _noul_answers(0.55, ship_ready=0.50, defect_choice="none")

        with TemporaryDirectory() as td, _RecordingHTTPServer(handler) as srv:
            p = _make_png(Path(td) / "screen.png")
            cfg = GateConfig(systemone_url=srv.url)
            reg = TierRegistry().register(Tier3SystemOnePlugin())

            s_fast = _make_sample(p)
            rep_non_strict = run_pipeline([s_fast], reg, GateContext(config=cfg, strict=False))
            self.assertEqual(s_fast.tier_results["tier3_systemone"].verdict, "ABSTAIN")
            self.assertEqual(rep_non_strict.overall_verdict, "ABSTAIN")

            s_strict = _make_sample(p)
            rep_strict = run_pipeline([s_strict], reg, GateContext(config=cfg, strict=True))
            self.assertEqual(s_strict.tier_results["tier3_systemone"].verdict, "ABSTAIN")
            self.assertEqual(rep_strict.overall_verdict, "FAIL")
            self.assertTrue(any("Strict merge gate rejected ABSTAIN" in f for f in rep_strict.findings))


if __name__ == "__main__":
    unittest.main()
