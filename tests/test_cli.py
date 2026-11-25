"""Unit tests for ui_gate.cli (zero real Chromium / GPU / network)."""
from __future__ import annotations

import argparse
import json
import os
import stat
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

from ui_gate import cli
from ui_gate.cli import (
    _apply_guardrail_overrides,
    _parse_clicks,
    _resolve_cli_runtime_checks,
    build_default_registry,
    build_parser,
    main,
)
from ui_gate.config import GateConfig
from ui_gate.core import GateContext, GateReport, ScreenSample, TierResult
from ui_gate.flows import (
    FlowReport,
    FlowStepResult,
    SystemOneFlowResult,
)
from ui_gate.tiers import RuntimeChecksConfig


def _ns(**kwargs) -> argparse.Namespace:
    """Namespace mirroring build_parser() defaults for run-style flags."""
    defaults = dict(
        url="https://example.com/page",
        mode="fast",
        viewports="390x844,1280x800",
        tabs="",
        states_file="",
        tiers="",
        override_css="",
        override_pattern="*styles.css*",
        media_root="",
        out_dir="",
        report_json="",
        settle_s=2.0,
        runtime_checks="",
        poll_ticks=None,
        poll_tick_ms=None,
        poll_trigger_expr="",
        scroll_tolerance_px=None,
        max_dom_churn=None,
        dom_churn_ignore_selector="",
        paste_selector="",
        attachment_selector="",
        click_selector="",
        max_cls=None,
        max_cls_delta=None,
        max_load_ms=None,
        max_fcp_ms=None,
        max_action_ms=None,
        no_slop_check=False,
        slop_ignore_selector="",
        require_five_states=False,
        required_states="",
        strict=False,
        json=False,
    )
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


def _sample(slug="desktop", verdicts=None, findings=None) -> ScreenSample:
    s = ScreenSample(
        slug=slug,
        label=slug,
        viewport=(390, 844),
        raw_path=Path(f"/tmp/{slug}.png"),
        norm_path=Path(f"/tmp/{slug}_norm.png"),
    )
    verdicts = verdicts or {"tier1_dom": "PASS", "tier2_pixels": "PASS"}
    for name, v in verdicts.items():
        metrics = {}
        if name == "tier1_dom":
            metrics = {
                "runtimeRules": {"UI-T1-SCROLL-STABILITY": "PASS"},
                "guardrailRules": {"UI-T1-SLOP": "PASS"},
            }
        s.tier_results[name] = TierResult(
            tier=name,
            verdict=v,
            elapsed_ms=12.3,
            metrics=metrics,
            findings=list(findings or []),
        )
    return s


def _report(verdict="PASS", samples=None, findings=None) -> GateReport:
    return GateReport(
        mode="fast",
        target_url="https://example.com/page?token=REDACTED",
        overall_verdict=verdict,
        elapsed_ms=42.0,
        samples=samples if samples is not None else [_sample()],
        findings=list(findings or []),
    )


class TestBuildDefaultRegistry(unittest.TestCase):
    def test_registers_four_tiers(self):
        reg = build_default_registry(GateConfig())
        names = [p.name for p in reg.ordered()]
        self.assertEqual(
            names,
            ["tier1_dom", "tier2_pixels", "tier3_systemone", "tier4_vlm"],
        )

    def test_load_external_called_when_plugins_set(self):
        cfg = GateConfig(plugins="pkg.mod:factory")
        with mock.patch.object(cli.TierRegistry, "load_external", return_value=None) as m:
            reg = build_default_registry(cfg)
        m.assert_called_once_with("pkg.mod:factory")
        self.assertEqual(reg._plugins["tier1_dom"].name, "tier1_dom")

    def test_no_external_load_when_plugins_empty(self):
        cfg = GateConfig(plugins="")
        with mock.patch.object(cli.TierRegistry, "load_external") as m:
            build_default_registry(cfg)
        m.assert_not_called()


class TestParseClicks(unittest.TestCase):
    def test_empty_and_whitespace(self):
        self.assertEqual(_parse_clicks(""), [])
        self.assertEqual(_parse_clicks("   "), [])

    def test_full_spec(self):
        spec = "chat:button[data-tab=chat], tab:a:first-child, bare, "
        self.assertEqual(
            _parse_clicks(spec),
            [("chat", "button[data-tab=chat]"), ("tab", "a:first-child"), ("bare", "")],
        )


class TestResolveCliRuntimeChecks(unittest.TestCase):
    def test_none_off_false_zero(self):
        for spec in ("none", "off", "false", "0"):
            with self.subTest(spec=spec):
                cfg, disable = _resolve_cli_runtime_checks(_ns(runtime_checks=spec), GateConfig())
                self.assertIsInstance(cfg, RuntimeChecksConfig)
                self.assertTrue(disable)

    def test_empty_args_returns_none_false(self):
        cfg, disable = _resolve_cli_runtime_checks(_ns(), GateConfig())
        self.assertIsNone(cfg)
        self.assertFalse(disable)

    def test_all_override_flags(self):
        cfg, disable = _resolve_cli_runtime_checks(
            _ns(
                runtime_checks="scroll-stability",
                poll_ticks=5,
                poll_tick_ms=250,
                poll_trigger_expr="window.__probe()",
                scroll_tolerance_px=3.5,
                max_dom_churn=4,
                dom_churn_ignore_selector="#ignore",
                paste_selector="#paste",
                attachment_selector=".attachment",
                click_selector="#click",
            ),
            GateConfig(),
        )
        self.assertFalse(disable)
        self.assertIsInstance(cfg, RuntimeChecksConfig)
        self.assertIn("UI-T1-SCROLL-STABILITY", cfg.rules)
        self.assertEqual(cfg.poll_ticks, 5)
        self.assertEqual(cfg.poll_tick_ms, 250)
        self.assertEqual(cfg.poll_trigger_expr, "window.__probe()")
        self.assertEqual(cfg.scroll_tolerance_px, 3.5)
        self.assertEqual(cfg.max_dom_churn, 4)
        self.assertEqual(cfg.dom_churn_ignore_selector, "#ignore")
        self.assertEqual(cfg.paste_selector, "#paste")
        self.assertEqual(cfg.attachment_selector, ".attachment")
        self.assertEqual(cfg.click_selector, "#click")


class TestApplyGuardrailOverrides(unittest.TestCase):
    def test_no_overrides_returns_same(self):
        cfg = GateConfig()
        self.assertIs(_apply_guardrail_overrides(_ns(), cfg), cfg)

    def test_all_flags(self):
        cfg = GateConfig()
        out = _apply_guardrail_overrides(
            _ns(
                max_cls=0.2,
                max_cls_delta=0.1,
                max_load_ms=2500.0,
                max_fcp_ms=900.0,
                max_action_ms=700.0,
                no_slop_check=True,
                slop_ignore_selector="  #slop-ignore  ",
                require_five_states=True,
                required_states=" loading,error ",
                strict=True,
            ),
            cfg,
        )
        self.assertIsNot(out, cfg)
        self.assertEqual(out.max_cls, 0.2)
        self.assertEqual(out.max_cls_delta, 0.1)
        self.assertEqual(out.max_load_ms, 2500.0)
        self.assertEqual(out.max_fcp_ms, 900.0)
        self.assertEqual(out.max_action_ms, 700.0)
        self.assertFalse(out.slop_check)
        self.assertEqual(out.slop_ignore_selector, "#slop-ignore")
        self.assertTrue(out.require_five_states)
        self.assertEqual(out.required_states, "loading,error")
        self.assertTrue(out.strict_merge_gate)

    def test_no_slop_check_false_keeps_default(self):
        cfg = GateConfig()
        out = _apply_guardrail_overrides(_ns(no_slop_check=False), cfg)
        self.assertEqual(out.slop_check, cfg.slop_check)


class TestParser(unittest.TestCase):
    def test_missing_subcommand_exits(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as ctx:
            build_parser().parse_args([])
        self.assertEqual(ctx.exception.code, 2)

    def test_run_defaults_and_aliases(self):
        p = build_parser()
        args = p.parse_args(["run", "https://example.com/"])
        self.assertEqual(args.mode, "fast")
        self.assertEqual(args.viewports, "390x844,1280x800")
        self.assertFalse(args.strict)
        self.assertEqual(args.states_file, "")
        args_states = p.parse_args(["run", "https://example.com/", "--states", "sweep.json"])
        self.assertEqual(args_states.states_file, "sweep.json")
        args_sf = p.parse_args(["run", "https://example.com/", "--states-file", "sweep.json"])
        self.assertEqual(args_sf.states_file, "sweep.json")
        args_strict = p.parse_args(["run", "https://example.com/", "--strict"])
        self.assertTrue(args_strict.strict)
        args_merge = p.parse_args(["run", "https://example.com/", "--merge-gate"])
        self.assertTrue(args_merge.strict)

    def test_compare(self):
        args = build_parser().parse_args(["compare", "a.png", "b.png"])
        self.assertEqual(args.before, "a.png")
        self.assertEqual(args.after, "b.png")
        self.assertEqual(args.label, "")
        self.assertFalse(args.json)

    def test_serve_int8_and_invalid_choices(self):
        p = build_parser()
        args = p.parse_args(["serve-int8"])
        self.assertEqual(args.dtype, "bfloat16")
        self.assertEqual(args.vit_mode, "mlp")
        self.assertEqual(args.budget, 2048)
        self.assertEqual(args.port, 8082)
        self.assertEqual(args.host, "127.0.0.1")
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as ctx:
            p.parse_args(["serve-int8", "--dtype", "int8"])
        self.assertEqual(ctx.exception.code, 2)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as ctx:
            p.parse_args(["serve-int8", "--vit-mode", "bogus"])
        self.assertEqual(ctx.exception.code, 2)

    def test_init_ci(self):
        args = build_parser().parse_args(["init-ci"])
        self.assertEqual(args.target, "forgejo")
        self.assertFalse(args.force)

    def test_flow_requires_spec(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as ctx:
            build_parser().parse_args(["flow"])
        self.assertEqual(ctx.exception.code, 2)
        args = build_parser().parse_args(["flow", "--spec", "spec.json"])
        self.assertEqual(args.spec, "spec.json")


class TestCmdRun(unittest.TestCase):
    def _run(self, argv, cap_return, report):
        buf = StringIO()
        with mock.patch.object(cli, "capture_screens", return_value=cap_return) as mcap, \
             mock.patch.object(cli, "run_pipeline", return_value=report) as mpipe, \
             redirect_stdout(buf):
            code = main(["run"] + argv)
        return code, buf.getvalue(), mcap, mpipe

    def test_exit_codes(self):
        for verdict, expected in (("PASS", 0), ("SKIP", 0), ("ABSTAIN", 2), ("FAIL", 1)):
            with self.subTest(verdict=verdict):
                code, _, _, _ = self._run(
                    ["https://example.com/"],
                    [_sample()],
                    _report(verdict, [_sample()]),
                )
                self.assertEqual(code, expected)

    def test_json_output_matches_to_dict(self):
        samples = [_sample()]
        report = _report("PASS", samples)
        code, out, _, _ = self._run(["https://example.com/", "--json"], samples, report)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out), report.to_dict())

    def test_human_output_content(self):
        samples = [_sample("desktop", findings=["something odd"])]
        report = _report("FAIL", samples, findings=["top-level finding"])
        code, out, _, _ = self._run(
            ["https://example.com/page?token=secret123&lang=en"], samples, report
        )
        self.assertEqual(code, 1)
        self.assertIn("token=REDACTED", out)
        self.assertNotIn("secret123", out)
        self.assertIn("FAIL", out)
        self.assertIn("[UI-T1-SLOP=PASS UI-T1-SCROLL-STABILITY=PASS]", out)
        self.assertIn("tier1_dom=PASS(12ms)", out)
        self.assertIn("[tier1_dom] something odd", out)
        self.assertIn("[gate] top-level finding", out)

    def test_report_json_written_without_json_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "report.json"
            samples = [_sample()]
            report = _report("PASS", samples)
            code, out, _, _ = self._run(
                ["https://example.com/", "--report-json", str(report_path)], samples, report
            )
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(report_path.read_text()), report.to_dict())
            self.assertNotIn('"overall_verdict"', out)  # human-readable, not JSON

    def test_forwards_parsed_args(self):
        with tempfile.TemporaryDirectory() as tmp:
            sweep_path = Path(tmp) / "sweep.json"
            sweep_path.write_text(json.dumps({
                "require_five_states": True,
                "states": [{"name": "loading", "ui_state": "loading"}],
            }))
            css_path = Path(tmp) / "override.css"
            css_path.write_text("body { margin: 0; }")
            samples = [_sample()]
            report = _report("PASS", samples)
            with mock.patch.object(cli, "capture_screens", return_value=samples) as mcap, \
                 mock.patch.object(cli, "run_pipeline", return_value=report) as mpipe, \
                 redirect_stdout(StringIO()):
                code = main([
                    "run",
                    "https://example.com/page?token=secret123",
                    "--viewports", "390x844",
                    "--tabs", "chat:button",
                    "--states-file", str(sweep_path),
                    "--override-css", str(css_path),
                    "--override-pattern", "*.css",
                    "--tiers", "tier1_dom,tier2_pixels",
                    "--media-root", tmp,
                    "--required-states", "error",
                    "--strict",
                    "--out-dir", tmp,
                ])
            self.assertEqual(code, 0)
            cap_kwargs = mcap.call_args.kwargs
            self.assertEqual(cap_kwargs["viewports"], [(390, 844, True)])
            self.assertEqual(cap_kwargs["click_selectors"], [("chat", "button")])
            self.assertIsNotNone(cap_kwargs["state_sweep"])
            self.assertTrue(cap_kwargs["state_sweep"].require_five_states)
            self.assertEqual(cap_kwargs["override_css"], css_path)
            self.assertEqual(cap_kwargs["override_pattern"], "*.css")
            self.assertEqual(cap_kwargs["out_dir"], Path(tmp))
            self.assertEqual(cap_kwargs["runtime_checks"], None)
            self.assertFalse(cap_kwargs["disable_runtime_checks"])

            pipe_kwargs = mpipe.call_args.kwargs
            ctx = mpipe.call_args.args[2]
            self.assertIsInstance(ctx, GateContext)
            self.assertEqual(ctx.media_root, Path(tmp))
            self.assertTrue(ctx.strict)
            self.assertEqual(ctx.mode, "fast")
            # required_states merged: state_sweep requires five states + CLI 'error'
            self.assertIn("error", ctx.required_states)
            self.assertTrue(any("empty" in s for s in ctx.required_states))
            self.assertEqual(pipe_kwargs["tiers"], ["tier1_dom", "tier2_pixels"])
            self.assertEqual(pipe_kwargs["target_url"], "https://example.com/page?token=REDACTED")

    def test_temp_out_dir_created_when_omitted(self):
        samples = [_sample()]
        report = _report("PASS", samples)
        with mock.patch.object(cli, "capture_screens", return_value=samples) as mcap, \
             mock.patch.object(cli, "run_pipeline", return_value=report), \
             redirect_stdout(StringIO()):
            code = main(["run", "https://example.com/"])
        self.assertEqual(code, 0)
        out_dir = mcap.call_args.kwargs["out_dir"]
        self.assertTrue(out_dir.name.startswith("ui-gate-"))
        self.assertTrue(out_dir.exists())
        import shutil
        shutil.rmtree(out_dir, ignore_errors=True)


class TestCmdCompare(unittest.TestCase):
    def _pair_files(self, tmp):
        before = Path(tmp) / "screen_before.png"
        after = Path(tmp) / "screen_after.png"
        before.write_bytes(b"png")
        after.write_bytes(b"png")
        return before, after

    def test_single_file_pair_explicit_label_and_default_stem(self):
        with tempfile.TemporaryDirectory() as tmp:
            before, after = self._pair_files(tmp)
            result = {
                "label": "my-label",
                "consensus": "AFTER",
                "pass1_before_after": "AFTER",
                "pass2_after_before": "AFTER",
                "elapsed_ms": 123.4,
                "r1": {"reason": "first reason"},
                "r2": {"reason": "second reason"},
            }
            with mock.patch.object(cli, "judge_pairwise", return_value=result) as m, \
                 redirect_stdout(StringIO()) as buf:
                code = main(["compare", str(before), str(after), "--label", "my-label"])
            self.assertEqual(code, 0)
            self.assertEqual(m.call_args.args[1], "my-label")
            out = buf.getvalue()
            self.assertIn("AFTER", out)
            self.assertIn("BA=AFTER", out)
            self.assertIn("AB=AFTER", out)
            self.assertIn("r1: first reason", out)
            self.assertIn("r2: second reason", out)

            # Default stem when no --label
            with mock.patch.object(cli, "judge_pairwise", return_value=result) as m2, \
                 redirect_stdout(StringIO()):
                code = main(["compare", str(before), str(after)])
            self.assertEqual(code, 0)
            self.assertEqual(m2.call_args.args[1], before.stem)

    def test_directory_mode_and_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            bdir = tdir / "before"
            adir = tdir / "after"
            bdir.mkdir()
            adir.mkdir()
            for name in ("a_norm.png", "b_norm.png", "c.txt"):
                (bdir / name).write_bytes(b"x")
            for name in ("a_norm.png", "b_norm.png"):
                (adir / name).write_bytes(b"x")
            results = [
                {"label": "a", "consensus": "AFTER", "pass1_before_after": "AFTER",
                 "pass2_after_before": "AFTER", "elapsed_ms": 1.0,
                 "r1": {"reason": "r"}, "r2": {"reason": "r"}},
                {"label": "b", "consensus": "BEFORE", "pass1_before_after": "BEFORE",
                 "pass2_after_before": "BEFORE", "elapsed_ms": 2.0,
                 "r1": {"reason": "r"}, "r2": {"reason": "r"}},
            ]
            with mock.patch.object(cli, "judge_pairwise", side_effect=results) as m, \
                 redirect_stdout(StringIO()) as buf:
                code = main(["compare", str(bdir), str(adir), "--json"])
            self.assertEqual(code, 1)  # one BEFORE
            self.assertEqual(m.call_count, 2)  # c.txt ignored
            self.assertEqual(json.loads(buf.getvalue()), results)

    def test_exit_zero_when_no_before_consensus(self):
        with tempfile.TemporaryDirectory() as tmp:
            before, after = self._pair_files(tmp)
            result = {
                "label": "x", "consensus": "TIE", "pass1_before_after": "TIE",
                "pass2_after_before": "TIE", "elapsed_ms": 1.0,
                "r1": {"reason": "r"}, "r2": {"reason": "r"},
            }
            with mock.patch.object(cli, "judge_pairwise", return_value=result), \
                 redirect_stdout(StringIO()):
                self.assertEqual(main(["compare", str(before), str(after)]), 0)

    def test_mismatched_file_vs_directory_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            before = Path(tmp) / "one.png"
            before.write_bytes(b"x")
            adir = Path(tmp) / "dir"
            adir.mkdir()
            with self.assertRaises(SystemExit):
                main(["compare", str(before), str(adir)])


class TestCmdServeInt8(unittest.TestCase):
    def test_cmd_args_and_env_defaults(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch.object(cli.subprocess, "call", return_value=0) as m:
            code = main(["serve-int8", "--model", "example/model", "--host", "127.0.0.1", "--port", "9090"])
        self.assertEqual(code, 0)
        args, kwargs = m.call_args
        cmd = args[0]
        env = kwargs["env"]
        self.assertEqual(cmd[0], sys.executable)
        self.assertEqual(cmd[1:3], ["-m", "ui_gate.engines.flide_int8_sm86"])
        self.assertEqual(cmd[3], "serve")
        seq = cmd[4:]
        self.assertEqual(seq[:2], ["--model", "example/model"])
        self.assertIn("--dtype", seq)
        self.assertIn("bfloat16", seq)
        self.assertIn("--budget", seq)
        self.assertIn("2048", seq)
        self.assertIn("--host", seq)
        self.assertIn("127.0.0.1", seq)
        self.assertIn("--port", seq)
        self.assertIn("9090", seq)
        self.assertNotIn("--media-root", seq)
        self.assertEqual(env["PYTORCH_CUDA_ALLOC_CONF"], "expandable_segments:True")
        self.assertEqual(env["FLIDE_OPT_V2"], "1")
        self.assertEqual(env["FLIDE_FUSED_FFN"], "1")
        self.assertEqual(env["FLIDE_FUSED_RMS"], "1")
        self.assertEqual(env["FLIDE_INT8_VISION"], "mlp")
        self.assertNotIn("CUDA_VISIBLE_DEVICES", env)

    def test_gpu_sets_cuda_visible_devices(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch.object(cli.subprocess, "call", return_value=0) as m:
            main(["serve-int8", "--gpu", "3"])
        env = m.call_args.kwargs["env"]
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "3")

    def test_media_root_appended(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch.object(cli.subprocess, "call", return_value=0) as m:
            main(["serve-int8", "--media-root", "/tmp/media"])
        cmd = m.call_args.args[0]
        idx = cmd.index("--media-root")
        self.assertEqual(cmd[idx + 1], "/tmp/media")

    def test_return_code_propagated(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
             mock.patch.object(cli.subprocess, "call", return_value=7):
            self.assertEqual(main(["serve-int8"]), 7)

    def test_existing_env_not_overwritten(self):
        with mock.patch.dict(os.environ, {"FLIDE_OPT_V2": "0", "PYTORCH_CUDA_ALLOC_CONF": "custom"}, clear=True), \
             mock.patch.object(cli.subprocess, "call", return_value=0) as m:
            main(["serve-int8"])
        env = m.call_args.kwargs["env"]
        self.assertEqual(env["FLIDE_OPT_V2"], "0")
        self.assertEqual(env["PYTORCH_CUDA_ALLOC_CONF"], "custom")


class TestCmdInitCi(unittest.TestCase):
    def test_writes_forgejo_github_hook(self):
        with tempfile.TemporaryDirectory() as tmp:
            with redirect_stdout(StringIO()):
                self.assertEqual(main(["init-ci", "--target", "forgejo", "--dir", tmp]), 0)
                self.assertEqual(main(["init-ci", "--target", "github", "--dir", tmp]), 0)
                self.assertEqual(main(["init-ci", "--target", "hook", "--dir", tmp]), 0)
            forgejo = Path(tmp) / ".forgejo" / "workflows" / "ui-gate.yaml"
            github = Path(tmp) / ".github" / "workflows" / "ui-gate.yaml"
            hook = Path(tmp) / ".githooks" / "pre-push-ui-gate.sh"
            self.assertTrue(forgejo.exists())
            self.assertTrue(github.exists())
            self.assertTrue(hook.exists())
            self.assertTrue(forgejo.read_text().strip())
            self.assertTrue(github.read_text().strip())
            self.assertTrue(hook.read_text().strip())
            mode = hook.stat().st_mode
            self.assertTrue(mode & stat.S_IXUSR)

    def test_refuses_overwrite_without_force(self):
        with tempfile.TemporaryDirectory() as tmp:
            with redirect_stdout(StringIO()):
                self.assertEqual(main(["init-ci", "--target", "forgejo", "--dir", tmp]), 0)
            buf = StringIO()
            with redirect_stderr(buf):
                code = main(["init-ci", "--target", "forgejo", "--dir", tmp])
            self.assertEqual(code, 1)
            self.assertIn("Refusing to overwrite", buf.getvalue())

    def test_force_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            wf = Path(tmp) / ".forgejo" / "workflows" / "ui-gate.yaml"
            with redirect_stdout(StringIO()):
                main(["init-ci", "--target", "forgejo", "--dir", tmp])
            wf.write_text("# stale sentinel\n", encoding="utf-8")
            with redirect_stdout(StringIO()):
                self.assertEqual(main(["init-ci", "--target", "forgejo", "--dir", tmp, "--force"]), 0)
            text = wf.read_text(encoding="utf-8")
            self.assertNotIn("stale sentinel", text)
            self.assertIn("ui-gate run", text)


class TestCmdFlow(unittest.TestCase):
    def _spec_file(self, tmp, **extra):
        spec = {
            "name": "demo-flow",
            "url": "https://example.com/",
            "viewport": "desktop",
            "steps": [
                {"action": "goto", "url": "https://example.com/"},
                {"action": "click", "selector": "#go", "budget_ms": 100.0},
            ],
        }
        spec.update(extra)
        p = Path(tmp) / "spec.json"
        p.write_text(json.dumps(spec))
        return p

    def _report(self, verdict="PASS", strict_needs=()):
        step = FlowStepResult(
            index=0, action="goto", label="goto https://example.com/", state_name="",
            t_ms=120.0, delta_ms=120.0, budget_ms=None, budget_ok=True,
            cls_total=0.01, cls_delta=0.01, status="PASS", detail="",
        )
        step2 = FlowStepResult(
            index=1, action="click", label="click #go", state_name="",
            t_ms=150.0, delta_ms=150.0, budget_ms=100.0, budget_ok=False,
            cls_total=0.02, cls_delta=0.01, status="FAIL",
            detail="latency 150.0ms exceeded budget 100ms",
        )
        sys1 = SystemOneFlowResult(
            verdict="SKIP", elapsed_ms=0.0, frames_sent=0,
            findings=["no system-one frames"],
        )
        return FlowReport(
            name="demo-flow",
            description="demo",
            target_url="https://example.com/",
            viewport=(1280, 800),
            viewport_name="desktop",
            overall_verdict=verdict,
            deterministic_verdict="FAIL",
            total_duration_ms=300.0,
            cls_total=0.03,
            max_cls=0.10,
            steps=[step, step2],
            systemone=sys1,
        )

    def test_reports_written_and_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec_path = self._spec_file(tmp)
            out_dir = Path(tmp) / "out"
            for verdict, code in (("PASS", 0), ("SKIP", 0), ("ABSTAIN", 2), ("FAIL", 1)):
                with self.subTest(verdict=verdict):
                    report = self._report(verdict)
                    with mock.patch.object(cli, "run_flow", return_value=report), \
                         redirect_stdout(StringIO()):
                        self.assertEqual(main([
                            "flow", "--spec", str(spec_path), "--out", str(out_dir)
                        ]), code)
                    self.assertTrue((out_dir / "flow_report.json").exists())
                    self.assertTrue((out_dir / "flow_report.md").exists())
                    data = json.loads((out_dir / "flow_report.json").read_text())
                    self.assertEqual(data["overall_verdict"], verdict)

    def test_strict_abstain_becomes_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec_path = self._spec_file(tmp)
            out_dir = Path(tmp) / "out"
            report = self._report("ABSTAIN")
            with mock.patch.object(cli, "run_flow", return_value=report), \
                 redirect_stdout(StringIO()):
                code = main(["flow", "--spec", str(spec_path), "--out", str(out_dir), "--strict"])
            self.assertEqual(code, 1)
            self.assertEqual(report.overall_verdict, "FAIL")
            self.assertIn("Strict merge gate rejected ABSTAIN verdict", report.findings)
            data = json.loads((out_dir / "flow_report.json").read_text())
            self.assertEqual(data["overall_verdict"], "FAIL")

    def test_merge_gate_alias_strict(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec_path = self._spec_file(tmp)
            out_dir = Path(tmp) / "out"
            report = self._report("ABSTAIN")
            with mock.patch.object(cli, "run_flow", return_value=report), \
                 redirect_stdout(StringIO()):
                code = main(["flow", "--spec", str(spec_path), "--out", str(out_dir), "--merge-gate"])
            self.assertEqual(code, 1)

    def test_flow_spec_overrides_passed_to_run_flow(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec_path = self._spec_file(tmp)
            out_dir = Path(tmp) / "out"
            report = self._report("PASS")
            with mock.patch.object(cli, "run_flow", return_value=report) as m, \
                 redirect_stdout(StringIO()):
                main([
                    "flow", "--spec", str(spec_path), "--out", str(out_dir),
                    "--require-five-states", "--required-states", "error",
                    "--no-slop-check",
                ])
            spec = m.call_args.kwargs["spec"]
            # --require-five-states and --required-states both flow into required_states
            self.assertIn("error", spec.required_states)
            for st in ("empty", "loading", "streaming", "error", "dense"):
                self.assertIn(st, spec.required_states)
            self.assertFalse(spec.check_slop)

    def test_json_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec_path = self._spec_file(tmp)
            out_dir = Path(tmp) / "out"
            report = self._report("PASS")
            with mock.patch.object(cli, "run_flow", return_value=report), \
                 redirect_stdout(StringIO()) as buf:
                code = main(["flow", "--spec", str(spec_path), "--out", str(out_dir), "--json"])
            self.assertEqual(code, 0)
            data = json.loads(buf.getvalue())
            self.assertEqual(data["overall_verdict"], "PASS")
            self.assertEqual(data["name"], "demo-flow")

    def test_human_output_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec_path = self._spec_file(tmp)
            out_dir = Path(tmp) / "out"
            report = self._report("FAIL")
            with mock.patch.object(cli, "run_flow", return_value=report), \
                 redirect_stdout(StringIO()) as buf:
                main(["flow", "--spec", str(spec_path), "--out", str(out_dir)])
            out = buf.getvalue()
            self.assertIn("ui-gate flow [demo-flow]", out)
            self.assertIn("(1280x800)", out)
            self.assertIn("FAIL", out)
            self.assertIn("goto", out)
            self.assertIn("/100ms", out)  # click budget shown
            self.assertIn("-> latency 150.0ms exceeded budget 100ms", out)
            self.assertIn("[systemone] SKIP (no system-one frames)", out)
            self.assertIn("reports:", out)
            self.assertIn("flow_report.md", out)
            self.assertIn("flow_report.json", out)

    def test_systemone_active_summary_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec_path = self._spec_file(tmp)
            out_dir = Path(tmp) / "out"
            report = self._report("PASS")
            report.systemone = SystemOneFlowResult(
                verdict="PASS", elapsed_ms=55.0, frames_sent=3,
                mean_noul=0.7, primary_flow_friction="none",
            )
            with mock.patch.object(cli, "run_flow", return_value=report), \
                 redirect_stdout(StringIO()) as buf:
                main(["flow", "--spec", str(spec_path), "--out", str(out_dir)])
            out = buf.getvalue()
            self.assertIn("[systemone] PASS", out)
            self.assertIn("frames=3", out)
            self.assertIn("mean=0.700", out)
            self.assertIn("friction=none", out)

    def test_temp_out_dir_when_omitted(self):
        import shutil
        with tempfile.TemporaryDirectory() as tmp:
            spec_path = self._spec_file(tmp)
            report = self._report("PASS")
            with mock.patch.object(cli, "run_flow", return_value=report) as m, \
                 redirect_stdout(StringIO()):
                code = main(["flow", "--spec", str(spec_path)])
            self.assertEqual(code, 0)
            out_dir = m.call_args.kwargs["out_dir"]
            self.assertTrue(out_dir.name.startswith("ui-gate-flow-"))
            self.assertTrue((out_dir / "flow_report.json").exists())
            shutil.rmtree(out_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
