"""Direct unit tests for ui_gate.tiers.tier4_vlm (zero external network or GPU required)."""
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
from ui_gate.tiers.tier4_vlm import (
    Tier4VlmPlugin,
    _call_openai_vlm,
    _strip_fences,
    judge_pairwise,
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
                if isinstance(resp, str):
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


def _make_png(path: Path, color: tuple[int, int, int] = (20, 28, 42)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (24, 24), color).save(path, format="PNG")
    return path


def _make_sample(
    path: Path,
    *,
    slug: str = "home",
    label: str = "home-mobile",
    tier_results: dict[str, TierResult] | None = None,
) -> ScreenSample:
    return ScreenSample(
        slug=slug,
        label=label,
        viewport=(390, 844),
        raw_path=path,
        norm_path=path,
        tier_results=dict(tier_results or {}),
    )


def _chat_completion(content: str | None) -> dict[str, Any]:
    return {"choices": [{"message": {"content": content}}]}


class TestStripFencesAndCallOpenAIVlm(unittest.TestCase):
    def test_strip_fences_variants(self):
        self.assertEqual(_strip_fences('  {"signoff": "APPROVE"}  '), '{"signoff": "APPROVE"}')
        self.assertEqual(_strip_fences('```json\n{"a": 1}\n```'), '{"a": 1}')
        self.assertEqual(_strip_fences('```\n{"a": 2}\n```'), '{"a": 2}')
        self.assertEqual(_strip_fences('```{"a": 3}```'), '{"a": 3}')
        self.assertEqual(_strip_fences('```json\n{"a": 4}'), '{"a": 4}')
        self.assertEqual(_strip_fences("   \n\t  "), "")

    def test_call_openai_vlm_url_headers_payload_and_reasoning_effort(self):
        def handler(_path, _headers, _body):
            return 200, _chat_completion('```json\n{"ok": true, "score": 9}\n```')

        with _RecordingHTTPServer(handler) as srv:
            # 1) Base URL without /chat/completions, with API key and reasoning effort
            cfg1 = GateConfig(
                vlm_url=f"{srv.url}/v1/",
                vlm_model="vision-model-x",
                vlm_api_key="example-placeholder-key",
                vlm_reasoning_effort="medium",
                vlm_max_tokens=1024,
                vlm_timeout_s=45.0,
            )
            ms1, parsed1 = _call_openai_vlm(cfg1, [{"type": "text", "text": "audit"}])
            self.assertGreaterEqual(ms1, 0.0)
            self.assertEqual(parsed1, {"ok": True, "score": 9})

            req1 = srv.requests[0]
            self.assertEqual(req1["path"], "/v1/chat/completions")
            self.assertEqual(req1["headers"]["content-type"], "application/json")
            self.assertEqual(req1["headers"]["authorization"], "Bearer example-placeholder-key")
            self.assertEqual(req1["body"]["model"], "vision-model-x")
            self.assertEqual(req1["body"]["temperature"], 1.0)
            self.assertEqual(req1["body"]["top_p"], 0.95)
            self.assertEqual(req1["body"]["max_tokens"], 1024)
            self.assertEqual(req1["body"]["reasoning_effort"], "medium")
            self.assertEqual(req1["body"]["messages"], [{"role": "user", "content": [{"type": "text", "text": "audit"}]}])

            # 2) URL already ending in /chat/completions/ (trailing slash), no API key, no reasoning effort
            cfg2 = GateConfig(
                vlm_url=f"{srv.url}/v1/chat/completions/",
                vlm_model="vision-model-y",
                vlm_api_key="",
                vlm_reasoning_effort="",
            )
            _ms2, parsed2 = _call_openai_vlm(cfg2, [{"type": "text", "text": "check"}])
            self.assertEqual(parsed2, {"ok": True, "score": 9})
            req2 = srv.requests[1]
            self.assertEqual(req2["path"], "/v1/chat/completions")
            self.assertNotIn("authorization", req2["headers"])
            self.assertNotIn("reasoning_effort", req2["body"])

    def test_call_openai_vlm_non_json_truncation_and_none_content(self):
        long_text = "x" * 520
        responses = [
            _chat_completion(long_text),
            _chat_completion(None),
        ]
        idx = {"i": 0}

        def handler(_path, _headers, _body):
            out = responses[idx["i"]]
            idx["i"] += 1
            return 200, out

        with _RecordingHTTPServer(handler) as srv:
            cfg = GateConfig(vlm_url=srv.url, vlm_model="m")
            _, p1 = _call_openai_vlm(cfg, [{"type": "text", "text": "a"}])
            _, p2 = _call_openai_vlm(cfg, [{"type": "text", "text": "b"}])
            self.assertEqual(p1, {"raw": "x" * 400})
            self.assertEqual(p2, {"raw": ""})

    def test_call_openai_vlm_forwards_timeout(self):
        fake_body = json.dumps(_chat_completion('{"signoff": "APPROVE"}')).encode("utf-8")

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return fake_body

        cfg = GateConfig(vlm_url="http://127.0.0.1:9999/v1", vlm_model="m", vlm_timeout_s=77.5)
        with mock.patch("ui_gate.tiers.tier4_vlm.urllib.request.urlopen", return_value=_FakeResp()) as m_open:
            _, parsed = _call_openai_vlm(cfg, [{"type": "text", "text": "hello"}])
        self.assertEqual(parsed, {"signoff": "APPROVE"})
        self.assertEqual(m_open.call_args.kwargs["timeout"], 77.5)


class TestJudgePairwise(unittest.TestCase):
    def test_raises_when_vlm_url_or_model_missing(self):
        with TemporaryDirectory() as td:
            b = _make_png(Path(td) / "before.png", (10, 10, 10))
            a = _make_png(Path(td) / "after.png", (200, 200, 200))
            for cfg in (
                GateConfig(vlm_url="", vlm_model="m"),
                GateConfig(vlm_url="http://127.0.0.1:9000", vlm_model=""),
                GateConfig(vlm_url="", vlm_model=""),
            ):
                with self.subTest(vlm_url=cfg.vlm_url, vlm_model=cfg.vlm_model):
                    with self.assertRaises(RuntimeError) as cm:
                        judge_pairwise(cfg, "checkout", b, a)
                    self.assertIn("UI_GATE_VLM_URL", str(cm.exception))
                    self.assertIn("UI_GATE_VLM_MODEL", str(cm.exception))

    def test_position_swapping_image_order_and_consensus_outcomes(self):
        scenarios = [
            # (name, pass1_json, pass2_json, expected_p1, expected_p2, expected_consensus)
            ("after_consensus", {"winner": "B", "reason": "Better contrast"}, {"winner": "A", "reason": "Better contrast"}, "AFTER", "AFTER", "AFTER"),
            ("before_consensus", {"winner": "A", "reason": "Cleaner spacing"}, {"winner": "B", "reason": "Cleaner spacing"}, "BEFORE", "BEFORE", "BEFORE"),
            ("tie_consensus", {"winner": "TIE", "reason": "Equivalent"}, {"winner": "TIE", "reason": "Equivalent"}, "TIE", "TIE", "TIE"),
            ("position_bias_always_A", {"winner": "A"}, {"winner": "A"}, "BEFORE", "AFTER", "SPLIT/TIE"),
            ("position_bias_always_B", {"winner": "B"}, {"winner": "B"}, "AFTER", "BEFORE", "SPLIT/TIE"),
            ("mixed_winner_and_tie", {"winner": "B"}, {"winner": "TIE"}, "AFTER", "TIE", "SPLIT/TIE"),
            ("one_pass_missing_winner", {"raw": "unparseable"}, {"winner": "A"}, "ERR", "AFTER", "SPLIT/TIE"),
            ("both_passes_missing_winner", {"raw": "bad1"}, {"raw": "bad2"}, "ERR", "ERR", "ERR"),
        ]

        with TemporaryDirectory() as td:
            before_png = _make_png(Path(td) / "before.png", (15, 25, 35))
            after_png = _make_png(Path(td) / "after.png", (210, 220, 230))
            before_url = f"data:image/png;base64,{base64.b64encode(before_png.read_bytes()).decode('ascii')}"
            after_url = f"data:image/png;base64,{base64.b64encode(after_png.read_bytes()).decode('ascii')}"

            for name, r1_obj, r2_obj, exp_p1, exp_p2, exp_consensus in scenarios:
                with self.subTest(scenario=name):
                    calls = {"n": 0}

                    def handler(_path, _headers, _body, a1=r1_obj, a2=r2_obj, c=calls):
                        c["n"] += 1
                        payload = a1 if c["n"] == 1 else a2
                        # Test raw non-JSON when payload only has "raw", else JSON
                        content = payload["raw"] if list(payload.keys()) == ["raw"] else json.dumps(payload)
                        return 200, _chat_completion(content)

                    with _RecordingHTTPServer(handler) as srv:
                        cfg = GateConfig(vlm_url=srv.url, vlm_model="judge-vlm")
                        res = judge_pairwise(cfg, "billing-modal", before_png, after_png)

                        self.assertEqual(res["label"], "billing-modal")
                        self.assertEqual(res["pass1_before_after"], exp_p1)
                        self.assertEqual(res["pass2_after_before"], exp_p2)
                        self.assertEqual(res["consensus"], exp_consensus)
                        self.assertGreaterEqual(res["elapsed_ms"], 0.0)
                        self.assertEqual(res["r1"], r1_obj)
                        self.assertEqual(res["r2"], r2_obj)

                        # Verify exact position swap of images in requests 1 and 2
                        self.assertEqual(len(srv.requests), 2)
                        c1 = srv.requests[0]["body"]["messages"][0]["content"]
                        c2 = srv.requests[1]["body"]["messages"][0]["content"]
                        self.assertIn("billing-modal", c1[0]["text"])
                        self.assertIn("APCA contrast", c1[0]["text"])
                        self.assertIn("touch target ergonomics", c1[0]["text"])
                        self.assertEqual(c1[1]["image_url"]["url"], before_url)
                        self.assertEqual(c1[2]["image_url"]["url"], after_url)
                        self.assertEqual(c2[1]["image_url"]["url"], after_url)
                        self.assertEqual(c2[2]["image_url"]["url"], before_url)


class TestTier4VlmPlugin(unittest.TestCase):
    def test_plugin_metadata(self):
        plugin = Tier4VlmPlugin()
        self.assertEqual(plugin.name, "tier4_vlm")
        self.assertEqual(plugin.order, 40)

    def test_skip_when_vlm_url_or_model_unset(self):
        with TemporaryDirectory() as td:
            p = _make_png(Path(td) / "screen.png")
            for cfg in (
                GateConfig(vlm_url="", vlm_model="mock-vlm"),
                GateConfig(vlm_url="http://127.0.0.1:9000", vlm_model=""),
                GateConfig(vlm_url="", vlm_model=""),
            ):
                with self.subTest(vlm_url=cfg.vlm_url, vlm_model=cfg.vlm_model):
                    with mock.patch("ui_gate.tiers.tier4_vlm._call_openai_vlm") as m_call:
                        res = Tier4VlmPlugin().run(_make_sample(p), GateContext(config=cfg, mode="signoff"))
                    m_call.assert_not_called()
                    self.assertEqual(res.tier, "tier4_vlm")
                    self.assertEqual(res.verdict, "SKIP")
                    self.assertEqual(res.elapsed_ms, 0.0)
                    self.assertEqual(res.findings, ["UI_GATE_VLM_URL/MODEL unset"])

    def test_fast_mode_skips_when_tier3_passed_and_runs_otherwise(self):
        def handler(_path, _headers, _body):
            return 200, _chat_completion(json.dumps({"signoff": "APPROVE", "score_10": 9.0, "strengths": ["Crisp"], "issues": []}))

        with TemporaryDirectory() as td, _RecordingHTTPServer(handler) as srv:
            p = _make_png(Path(td) / "screen.png")
            cfg = GateConfig(vlm_url=srv.url, vlm_model="signoff-vlm")

            # 1) fast mode + Tier 3 PASS -> SKIP (zero HTTP calls)
            s_pass = _make_sample(p, tier_results={"tier3_systemone": TierResult("tier3_systemone", "PASS", 5.0)})
            res_skip = Tier4VlmPlugin().run(s_pass, GateContext(config=cfg, mode="fast"))
            self.assertEqual(res_skip.verdict, "SKIP")
            self.assertEqual(res_skip.elapsed_ms, 0.0)
            self.assertEqual(res_skip.findings, ["Tier 3 PASS (fast mode)"])
            self.assertEqual(len(srv.requests), 0)

            # 2) signoff mode + Tier 3 PASS -> runs VLM!
            res_signoff = Tier4VlmPlugin().run(s_pass, GateContext(config=cfg, mode="signoff"))
            self.assertEqual(res_signoff.verdict, "PASS")
            self.assertEqual(len(srv.requests), 1)

            # 3) fast mode + Tier 3 ABSTAIN / FAIL / SKIP / absent -> runs VLM!
            for label, t3_res in (
                ("abstain", TierResult("tier3_systemone", "ABSTAIN", 5.0)),
                ("fail", TierResult("tier3_systemone", "FAIL", 5.0)),
                ("skip", TierResult("tier3_systemone", "SKIP", 0.0)),
                ("missing", None),
            ):
                with self.subTest(t3_state=label):
                    before_count = len(srv.requests)
                    tr = {"tier3_systemone": t3_res} if t3_res is not None else {}
                    sample = _make_sample(p, tier_results=tr)
                    res = Tier4VlmPlugin().run(sample, GateContext(config=cfg, mode="fast"))
                    self.assertEqual(res.verdict, "PASS")
                    self.assertEqual(len(srv.requests), before_count + 1)

    def test_prompt_includes_tier1_accessibility_emoji_and_tier3_telemetry(self):
        def handler(_path, _headers, _body):
            return 200, _chat_completion(
                "```json\n"
                + json.dumps({
                    "signoff": "REQUEST_CHANGES",
                    "score_10": 4.0,
                    "strengths": ["Clear primary layout grid"],
                    "issues": [
                        "Rendered emoji glyph in header action button; replace with monochrome SVG icon",
                        "Muted caption contrast falls below APCA Lc 60",
                    ],
                })
                + "\n```"
            )

        with TemporaryDirectory() as td, _RecordingHTTPServer(handler) as srv:
            p = _make_png(Path(td) / "screen.png", (18, 22, 30))
            expected_img_url = f"data:image/png;base64,{base64.b64encode(p.read_bytes()).decode('ascii')}"
            t1_metrics = {
                "emojiCount": 1,
                "lowApcaCount": 2,
                "sub24Count": 0,
                "overlapCount": 1,
                "docOverflowX": 0,
            }
            t3_metrics = {
                "mean_noul": 0.51,
                "ship_ready": 0.44,
                "top_defect": "contrast_clutter",
                "design_score": 2.4,
            }
            sample = _make_sample(
                p,
                label="companion-panel-fold",
                tier_results={
                    "tier1_dom": TierResult("tier1_dom", "FAIL", 12.0, metrics=t1_metrics),
                    "tier3_systemone": TierResult("tier3_systemone", "FAIL", 35.0, metrics=t3_metrics),
                },
            )
            cfg = GateConfig(vlm_url=srv.url, vlm_model="signoff-vlm")
            res = Tier4VlmPlugin().run(sample, GateContext(config=cfg, mode="signoff"))

            self.assertEqual(res.verdict, "FAIL")
            self.assertEqual(res.metrics["signoff"], "REQUEST_CHANGES")
            self.assertEqual(res.metrics["score_10"], 4.0)
            self.assertEqual(res.metrics["strengths"], ["Clear primary layout grid"])
            self.assertEqual(len(res.findings), 2)
            self.assertIn("emoji glyph", res.findings[0])

            content = srv.requests[0]["body"]["messages"][0]["content"]
            prompt_text = content[0]["text"]
            self.assertIn("Screen: companion-panel-fold", prompt_text)
            self.assertIn(json.dumps(t1_metrics), prompt_text)
            self.assertIn(json.dumps(t3_metrics), prompt_text)
            self.assertIn("zero emojis", prompt_text)
            self.assertIn("REQUEST_CHANGES", prompt_text)
            self.assertIn("APCA legibility", prompt_text)
            self.assertIn("Fitts touch ergonomics", prompt_text)
            self.assertEqual(content[1]["image_url"]["url"], expected_img_url)

    def test_signoff_verdict_variants_and_malformed_response_defaults(self):
        cases = [
            (
                "approve",
                json.dumps({"signoff": "APPROVE", "score_10": 9.2, "strengths": ["Balanced"], "issues": []}),
                "PASS",
                "APPROVE",
                9.2,
                ["Balanced"],
                [],
            ),
            (
                "approve_with_nits",
                json.dumps({"signoff": "APPROVE_WITH_NITS", "score_10": 7.8, "strengths": None, "issues": ["Tighten padding", 404]}),
                "PASS",
                "APPROVE_WITH_NITS",
                7.8,
                [],
                ["Tighten padding", "404"],
            ),
            (
                "request_changes",
                json.dumps({"signoff": "REQUEST_CHANGES", "score_10": 3.5, "strengths": [], "issues": ["Overlapping toolbar"]}),
                "FAIL",
                "REQUEST_CHANGES",
                3.5,
                [],
                ["Overlapping toolbar"],
            ),
            (
                "unparseable_text_defaults_to_approve_with_nits",
                "Looks generally fine to me.",
                "PASS",
                "APPROVE_WITH_NITS",
                None,
                [],
                [],
            ),
        ]

        for name, raw_content, exp_verdict, exp_signoff, exp_score, exp_strengths, exp_findings in cases:
            with self.subTest(case=name):
                def handler(_path, _headers, _body, rc=raw_content):
                    return 200, _chat_completion(rc)

                with TemporaryDirectory() as td, _RecordingHTTPServer(handler) as srv:
                    p = _make_png(Path(td) / "screen.png")
                    cfg = GateConfig(vlm_url=srv.url, vlm_model="signoff-vlm")
                    res = Tier4VlmPlugin().run(_make_sample(p), GateContext(config=cfg, mode="signoff"))
                    self.assertEqual(res.verdict, exp_verdict)
                    self.assertEqual(res.metrics["signoff"], exp_signoff)
                    self.assertEqual(res.metrics["score_10"], exp_score)
                    self.assertEqual(res.metrics["strengths"], exp_strengths)
                    self.assertEqual(res.findings, exp_findings)
                    # Missing tier1/tier3 serialize as empty JSON objects in prompt
                    prompt_text = srv.requests[0]["body"]["messages"][0]["content"][0]["text"]
                    self.assertIn("Tier-1 deterministic DOM telemetry: {}", prompt_text)
                    self.assertIn("Tier-3 System-One calibrated probabilities: {}", prompt_text)

    def test_vlm_http_and_network_errors_return_skip(self):
        def err_500(_path, _headers, _body):
            return 500, {"error": "internal server error"}

        with TemporaryDirectory() as td, _RecordingHTTPServer(err_500) as srv:
            p = _make_png(Path(td) / "screen.png")
            cfg = GateConfig(vlm_url=srv.url, vlm_model="signoff-vlm")
            res = Tier4VlmPlugin().run(_make_sample(p), GateContext(config=cfg, mode="signoff"))
            self.assertEqual(res.verdict, "SKIP")
            self.assertEqual(res.elapsed_ms, 0.0)
            self.assertTrue(res.findings[0].startswith("Tier 4 VLM error:"))

        with TemporaryDirectory() as td:
            p = _make_png(Path(td) / "screen.png")
            cfg = GateConfig(vlm_url="http://127.0.0.1:1", vlm_model="signoff-vlm")
            with mock.patch(
                "ui_gate.tiers.tier4_vlm.urllib.request.urlopen",
                side_effect=urllib.error.URLError("timed out"),
            ):
                res = Tier4VlmPlugin().run(_make_sample(p), GateContext(config=cfg, mode="signoff"))
            self.assertEqual(res.verdict, "SKIP")
            self.assertEqual(res.elapsed_ms, 0.0)
            self.assertIn("timed out", res.findings[0])

    def test_pipeline_signoff_request_changes_fails_report(self):
        def handler(_path, _headers, _body):
            return 200, _chat_completion(
                json.dumps({
                    "signoff": "REQUEST_CHANGES",
                    "score_10": 5.0,
                    "strengths": ["Good typography"],
                    "issues": ["Button target under 44px on mobile viewport"],
                })
            )

        with TemporaryDirectory() as td, _RecordingHTTPServer(handler) as srv:
            p = _make_png(Path(td) / "screen.png")
            cfg = GateConfig(vlm_url=srv.url, vlm_model="signoff-vlm")
            reg = TierRegistry().register(Tier4VlmPlugin())
            sample = _make_sample(p)
            report = run_pipeline([sample], reg, GateContext(config=cfg, mode="signoff"), target_url="http://127.0.0.1:4173/")
            self.assertEqual(sample.tier_results["tier4_vlm"].verdict, "FAIL")
            self.assertEqual(report.overall_verdict, "FAIL")
            report_dict = report.to_dict()
            self.assertFalse(report_dict["overall_pass"])
            self.assertEqual(report_dict["samples"][0]["tiers"]["tier4_vlm"]["metrics"]["signoff"], "REQUEST_CHANGES")


if __name__ == "__main__":
    unittest.main()
