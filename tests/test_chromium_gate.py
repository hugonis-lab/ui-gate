"""Unit tests for the shared Chromium availability gate and skip-reason summary."""
from __future__ import annotations

import io
import os
import stat
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from ui_gate.config import GateConfig

try:
    import _chromium_gate
except ImportError:  # pragma: no cover - when invoked as tests.test_chromium_gate
    from tests import _chromium_gate

from _chromium_gate import (
    ChromiumFailRecord,
    ChromiumSkipRecord,
    emit_fail_summary,
    emit_gate_summary,
    emit_skip_summary,
    format_fail_summary,
    format_skip_summary,
    get_recorded_failures,
    get_recorded_skips,
    is_chromium_required,
    is_skip_summary_enabled,
    record_chromium_failure,
    record_chromium_skip,
    require_chromium,
    reset_failure_registry,
    reset_skip_registry,
    resolve_chromium_binary,
    write_github_step_summary,
)


class _DummyCase(unittest.TestCase):
    def runTest(self):  # pragma: no cover - helper container for TestCase methods
        pass


class TestChromiumGate(unittest.TestCase):
    def setUp(self) -> None:
        self._saved_skips = list(get_recorded_skips())
        self._saved_failures = list(get_recorded_failures())
        reset_skip_registry()
        reset_failure_registry()

    def tearDown(self) -> None:
        reset_skip_registry()
        reset_failure_registry()
        for rec in self._saved_skips:
            record_chromium_skip(
                rec.test_id,
                category=rec.category,
                chromium_bin=rec.chromium_bin,
                reason=rec.reason,
            )
        for rec in self._saved_failures:
            record_chromium_failure(
                rec.test_id,
                category=rec.category,
                chromium_bin=rec.chromium_bin,
                reason=rec.reason,
            )

    def test_resolve_chromium_binary_explicit_executable_and_missing(self):
        with TemporaryDirectory() as td:
            exe = Path(td) / "fake-chromium"
            exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            exe.chmod(exe.stat().st_mode | stat.S_IXUSR)

            self.assertEqual(resolve_chromium_binary(str(exe)), str(exe))

            non_exec = Path(td) / "not-exec"
            non_exec.write_text("plain", encoding="utf-8")
            self.assertIsNone(resolve_chromium_binary(str(non_exec)))
            self.assertIsNone(resolve_chromium_binary(str(Path(td) / "missing-bin")))
            self.assertIsNone(resolve_chromium_binary(""))

    def test_require_chromium_returns_path_without_recording_skip(self):
        case = _DummyCase()
        cfg = GateConfig(chromium_bin="/fake/bin/chromium")
        with mock.patch.object(_chromium_gate, "resolve_chromium_binary", return_value="/fake/bin/chromium"):
            resolved = require_chromium(case, cfg, category="tier1-dom-cdp")
        self.assertEqual(resolved, "/fake/bin/chromium")
        self.assertEqual(get_recorded_skips(), ())

    def test_require_chromium_records_explicit_skip_when_not_required(self):
        case = _DummyCase()
        cfg = GateConfig(chromium_bin="/nonexistent/chromium-test-bin")
        with mock.patch.dict(os.environ, {"UI_GATE_REQUIRE_CHROMIUM": ""}, clear=False):
            with self.assertRaises(unittest.SkipTest) as ctx:
                require_chromium(case, cfg, category="tier1-runtime-cdp")

        msg = str(ctx.exception)
        self.assertIn("[SKIP:tier1-runtime-cdp]", msg)
        self.assertIn("/nonexistent/chromium-test-bin", msg)
        self.assertIn("UI_GATE_REQUIRE_CHROMIUM=1", msg)

        recorded = get_recorded_skips()
        self.assertEqual(len(recorded), 1)
        self.assertEqual(recorded[0].category, "tier1-runtime-cdp")
        self.assertEqual(recorded[0].chromium_bin, "/nonexistent/chromium-test-bin")

        with mock.patch.dict(os.environ, {"UI_GATE_REQUIRE_CHROMIUM": ""}, clear=False):
            with self.assertRaises(unittest.SkipTest):
                require_chromium(case, cfg, category="tier1-runtime-cdp")
        self.assertEqual(len(get_recorded_skips()), 1)

    def test_require_chromium_fails_closed_when_required(self):
        case = _DummyCase()
        cfg = GateConfig(chromium_bin="/nonexistent/chromium-test-bin")
        with mock.patch.dict(os.environ, {"UI_GATE_REQUIRE_CHROMIUM": "1"}, clear=False):
            self.assertTrue(is_chromium_required())
            with self.assertRaises(AssertionError) as ctx:
                require_chromium(case, cfg, category="tier1-runtime-cdp")

        msg = str(ctx.exception)
        self.assertIn("[REQUIRED:tier1-runtime-cdp]", msg)
        self.assertIn("UI_GATE_REQUIRE_CHROMIUM=1", msg)
        self.assertEqual(get_recorded_skips(), ())
        recorded_failures = get_recorded_failures()
        self.assertEqual(len(recorded_failures), 1)
        self.assertEqual(recorded_failures[0].category, "tier1-runtime-cdp")
        self.assertEqual(recorded_failures[0].chromium_bin, "/nonexistent/chromium-test-bin")

        with mock.patch.dict(os.environ, {"UI_GATE_REQUIRE_CHROMIUM": "1"}, clear=False):
            with self.assertRaises(AssertionError):
                require_chromium(case, cfg, category="tier1-runtime-cdp")
        self.assertEqual(len(get_recorded_failures()), 1)

    def test_format_and_emit_skip_summary(self):
        self.assertEqual(format_skip_summary([]), "")
        buf_empty = io.StringIO()
        self.assertFalse(emit_skip_summary(stream=buf_empty, entries=[]))
        self.assertEqual(buf_empty.getvalue(), "")

        entries = [
            ChromiumSkipRecord("test_tier1_runtime.TestTier1RuntimeInvariants.test_a", "tier1-runtime-cdp", "chromium", "missing"),
            ChromiumSkipRecord("test_tier1_runtime.TestTier1RuntimeInvariants.test_b", "tier1-runtime-cdp", "chromium", "missing"),
            ChromiumSkipRecord("test_ui_gate.TestUiGate.test_c", "tier1-dom-cdp", "chromium", "missing"),
        ]
        summary = format_skip_summary(entries)
        self.assertIn("SKIP SUMMARY: 3 Chromium-dependent test(s) skipped", summary)
        self.assertIn("tier1-runtime-cdp (2): test_a, test_b", summary)
        self.assertIn("tier1-dom-cdp (1): test_c", summary)
        self.assertIn("UI_GATE_REQUIRE_CHROMIUM=1", summary)
        self.assertIn("Fallback unit-level Tier-1", summary)
        self.assertTrue(summary.isascii(), summary)

        buf = io.StringIO()
        with mock.patch.dict(os.environ, {"UI_GATE_SKIP_SUMMARY": "1"}, clear=False):
            self.assertTrue(is_skip_summary_enabled())
            self.assertTrue(emit_skip_summary(stream=buf, entries=entries))
        self.assertEqual(buf.getvalue(), summary)

        buf_off = io.StringIO()
        with mock.patch.dict(os.environ, {"UI_GATE_SKIP_SUMMARY": "0"}, clear=False):
            self.assertFalse(is_skip_summary_enabled())
            self.assertFalse(emit_skip_summary(stream=buf_off, entries=entries))
        self.assertEqual(buf_off.getvalue(), "")

    def test_format_and_emit_fail_summary_and_step_summary(self):
        self.assertEqual(format_fail_summary([]), "")
        buf_empty = io.StringIO()
        self.assertFalse(emit_fail_summary(stream=buf_empty, entries=[]))
        self.assertEqual(buf_empty.getvalue(), "")

        failures = [
            ChromiumFailRecord("test_tier1_runtime.TestTier1RuntimeInvariants.test_a", "tier1-runtime-cdp", "chromium", "required"),
            ChromiumFailRecord("test_ui_gate.TestUiGate.test_b", "tier1-dom-cdp", "chromium", "required"),
        ]
        summary = format_fail_summary(failures)
        self.assertIn("FAIL SUMMARY: 2 Chromium-dependent test(s) failed closed", summary)
        self.assertIn("tier1-runtime-cdp (1): test_a", summary)
        self.assertIn("tier1-dom-cdp (1): test_b", summary)
        self.assertIn("UI_GATE_REQUIRE_CHROMIUM=1", summary)
        self.assertNotIn("SKIP SUMMARY:", summary)
        self.assertTrue(summary.isascii(), summary)

        with TemporaryDirectory() as td:
            step_summary = Path(td) / "step_summary.md"
            buf = io.StringIO()
            with mock.patch.dict(
                os.environ,
                {"UI_GATE_SKIP_SUMMARY": "1", "GITHUB_STEP_SUMMARY": str(step_summary)},
                clear=False,
            ):
                self.assertTrue(
                    emit_gate_summary(
                        stream=buf,
                        skip_entries=[],
                        fail_entries=failures,
                        write_step_summary=True,
                    )
                )
            self.assertEqual(buf.getvalue(), summary)
            md = step_summary.read_text(encoding="utf-8")
            self.assertIn("### ui-gate Chromium Gate Summary", md)
            self.assertIn("FAIL SUMMARY: 2 Chromium-dependent test(s) failed closed", md)
            self.assertTrue(md.isascii(), md)

            self.assertFalse(write_github_step_summary("", summary_path=step_summary))
            self.assertFalse(write_github_step_summary(summary, summary_path=""))

            buf_off = io.StringIO()
            with mock.patch.dict(os.environ, {"UI_GATE_SKIP_SUMMARY": "0"}, clear=False):
                self.assertFalse(emit_fail_summary(stream=buf_off, entries=failures))
                self.assertFalse(emit_gate_summary(stream=buf_off, skip_entries=[], fail_entries=failures))
            self.assertEqual(buf_off.getvalue(), "")

    def test_subprocess_emits_skip_summary_and_honors_fail_closed_env(self):
        repo_root = Path(__file__).resolve().parent.parent

        with TemporaryDirectory() as td:
            skip_step_summary = Path(td) / "skip_summary.md"
            fail_step_summary = Path(td) / "fail_summary.md"

            env_skip = {
                **os.environ,
                "UI_GATE_CHROMIUM_BIN": "/nonexistent/ui-gate-missing-chromium",
                "UI_GATE_REQUIRE_CHROMIUM": "0",
                "UI_GATE_SKIP_SUMMARY": "1",
                "GITHUB_STEP_SUMMARY": str(skip_step_summary),
            }
            proc_skip = subprocess.run(
                [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_tier1_runtime.py"],
                cwd=str(repo_root),
                env=env_skip,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc_skip.returncode, 0, proc_skip.stderr)
            self.assertIn("[ui-gate tests] SKIP SUMMARY: 4 Chromium-dependent test(s) skipped", proc_skip.stderr)
            self.assertIn("tier1-runtime-cdp (4)", proc_skip.stderr)
            self.assertTrue(skip_step_summary.is_file(), "Expected GITHUB_STEP_SUMMARY to be written on skip")
            skip_md = skip_step_summary.read_text(encoding="utf-8")
            self.assertIn("SKIP SUMMARY: 4 Chromium-dependent test(s) skipped", skip_md)
            self.assertIn("tier1-runtime-cdp (4)", skip_md)
            self.assertTrue(skip_md.isascii(), skip_md)

            env_fail = {
                **env_skip,
                "UI_GATE_REQUIRE_CHROMIUM": "1",
                "GITHUB_STEP_SUMMARY": str(fail_step_summary),
            }
            proc_fail = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "unittest",
                    "tests.test_tier1_runtime.TestTier1RuntimeInvariants.test_live_cdp_dom_churn_catches_unchanged_innerhtml_and_passes_noop",
                ],
                cwd=str(repo_root),
                env=env_fail,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(proc_fail.returncode, 0, "UI_GATE_REQUIRE_CHROMIUM=1 must fail closed")
            self.assertIn("[REQUIRED:tier1-runtime-cdp]", proc_fail.stderr)
            self.assertIn("[ui-gate tests] FAIL SUMMARY: 1 Chromium-dependent test(s) failed closed", proc_fail.stderr)
            self.assertNotIn("SKIP SUMMARY:", proc_fail.stderr)
            self.assertTrue(fail_step_summary.is_file(), "Expected GITHUB_STEP_SUMMARY to be written on fail-closed")
            fail_md = fail_step_summary.read_text(encoding="utf-8")
            self.assertIn("FAIL SUMMARY: 1 Chromium-dependent test(s) failed closed", fail_md)
            self.assertNotIn("SKIP SUMMARY:", fail_md)
            self.assertTrue(fail_md.isascii(), fail_md)

    def test_ci_workflow_enforces_chromium_gate_and_step_summary(self):
        repo_root = Path(__file__).resolve().parent.parent
        ci_path = repo_root / ".github" / "workflows" / "ci.yml"
        self.assertTrue(ci_path.is_file(), f"Missing CI workflow: {ci_path}")
        content = ci_path.read_text(encoding="utf-8")
        self.assertTrue(content.isascii(), "CI workflow must stay ASCII / zero-emoji")
        self.assertIn('UI_GATE_REQUIRE_CHROMIUM: "1"', content)
        self.assertIn('UI_GATE_SKIP_SUMMARY: "1"', content)
        self.assertIn('.[dev]', content)
        self.assertIn("python3 -m coverage run -m unittest discover -s tests -v", content)
        self.assertIn("python3 -m coverage report", content)
        self.assertIn("GITHUB_STEP_SUMMARY", content)
        self.assertIn("ui-gate --help", content)

        forgejo_ci = repo_root / ".forgejo" / "workflows" / "ci.yml"
        self.assertTrue(forgejo_ci.is_file(), f"Missing Forgejo CI workflow: {forgejo_ci}")
        forgejo_content = forgejo_ci.read_text(encoding="utf-8")
        self.assertTrue(forgejo_content.isascii(), "Forgejo CI workflow must stay ASCII / zero-emoji")
        self.assertIn("python3 -m coverage run -m unittest discover -s tests -v", forgejo_content)
        self.assertIn("python3 -m coverage report", forgejo_content)

    def test_pyproject_declares_dev_extra_pytest_and_coverage_floor(self):
        import tomllib

        pyproject_path = Path(__file__).resolve().parent.parent / "pyproject.toml"
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        dev_deps = "\n".join(data["project"]["optional-dependencies"]["dev"])
        self.assertIn("pytest", dev_deps)
        self.assertIn("pytest-cov", dev_deps)
        self.assertIn("coverage[toml]", dev_deps)

        pytest_cfg = data["tool"]["pytest"]["ini_options"]
        self.assertEqual(pytest_cfg["testpaths"], ["tests"])

        cov_run = data["tool"]["coverage"]["run"]
        self.assertTrue(cov_run["branch"])
        self.assertEqual(cov_run["source"], ["ui_gate"])

        cov_rep = data["tool"]["coverage"]["report"]
        self.assertTrue(cov_rep["show_missing"])
        self.assertTrue(cov_rep["skip_empty"])
        self.assertGreaterEqual(cov_rep["fail_under"], 80)


if __name__ == "__main__":
    unittest.main()
