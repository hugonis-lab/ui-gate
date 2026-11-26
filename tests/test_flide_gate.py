"""Unit and contract tests for the shared Flide engine availability gate."""
from __future__ import annotations

import io
import os
import subprocess
import sys
import tomllib
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

try:
    import _flide_gate
except ImportError:  # pragma: no cover - when invoked as tests.test_flide_gate
    from tests import _flide_gate

from _flide_gate import (
    FlideFailRecord,
    FlideSkipRecord,
    emit_fail_summary,
    emit_gate_summary,
    emit_skip_summary,
    format_fail_summary,
    format_import_error,
    format_skip_summary,
    get_recorded_failures,
    get_recorded_skips,
    is_flide_cuda_required,
    is_flide_deps_required,
    is_skip_summary_enabled,
    probe_flide_cuda,
    record_flide_failure,
    record_flide_skip,
    require_flide_cuda,
    require_flide_deps,
    reset_failure_registry,
    reset_skip_registry,
    write_github_step_summary,
)


def _make_dummy_case() -> unittest.TestCase:
    class _DummyCase(unittest.TestCase):
        def runTest(self):  # pragma: no cover - helper container for TestCase methods
            pass

    return _DummyCase()


class TestFlideGate(unittest.TestCase):
    def setUp(self) -> None:
        self._saved_skips = list(get_recorded_skips())
        self._saved_failures = list(get_recorded_failures())
        reset_skip_registry()
        reset_failure_registry()

    def tearDown(self) -> None:
        reset_skip_registry()
        reset_failure_registry()
        for rec in self._saved_skips:
            record_flide_skip(
                rec.test_id,
                category=rec.category,
                requirement=rec.requirement,
                detail=rec.detail,
                reason=rec.reason,
            )
        for rec in self._saved_failures:
            record_flide_failure(
                rec.test_id,
                category=rec.category,
                requirement=rec.requirement,
                detail=rec.detail,
                reason=rec.reason,
            )

    def test_format_import_error_and_probe_flide_cuda(self):
        self.assertEqual(format_import_error(None), "torch/triton not installed")
        self.assertEqual(
            format_import_error(ModuleNotFoundError("No module named 'torch'")),
            "ModuleNotFoundError: No module named 'torch'",
        )

        ok, detail = probe_flide_cuda(
            has_deps=False,
            import_error=ModuleNotFoundError("No module named 'triton'"),
        )
        self.assertFalse(ok)
        self.assertIn("triton", detail)

        fake_torch_no_cuda = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: False)
        )
        fake_flide = types.SimpleNamespace(supported_i8=lambda dev: False)
        ok_nc, detail_nc = probe_flide_cuda(
            has_deps=True, torch_mod=fake_torch_no_cuda, flide_mod=fake_flide
        )
        self.assertFalse(ok_nc)
        self.assertEqual(detail_nc, "CUDA device unavailable")

        fake_torch_75 = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                is_available=lambda: True, get_device_capability=lambda dev: (7, 5)
            )
        )
        ok_75, detail_75 = probe_flide_cuda(
            has_deps=True, torch_mod=fake_torch_75, flide_mod=fake_flide
        )
        self.assertFalse(ok_75)
        self.assertIn("7.5 < 8.0", detail_75)

        fake_torch_86 = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                is_available=lambda: True, get_device_capability=lambda dev: (8, 6)
            )
        )
        fake_flide_ok = types.SimpleNamespace(supported_i8=lambda dev: True)
        ok_86, detail_86 = probe_flide_cuda(
            has_deps=True, torch_mod=fake_torch_86, flide_mod=fake_flide_ok
        )
        self.assertTrue(ok_86)
        self.assertIn("8.6", detail_86)

    def test_require_flide_deps_passes_when_present(self):
        case = _make_dummy_case()
        require_flide_deps(case, has_deps=True, category="flide-engine-deps")
        self.assertEqual(get_recorded_skips(), ())
        self.assertEqual(get_recorded_failures(), ())

    def test_require_flide_deps_records_explicit_skip_when_not_required(self):
        case = _make_dummy_case()
        err = ModuleNotFoundError("No module named 'torch'")
        with mock.patch.dict(os.environ, {"UI_GATE_REQUIRE_FLIDE_DEPS": ""}, clear=False):
            self.assertFalse(is_flide_deps_required())
            with self.assertRaises(unittest.SkipTest) as ctx:
                require_flide_deps(case, has_deps=False, import_error=err)

        msg = str(ctx.exception)
        self.assertIn("[SKIP:flide-engine-deps]", msg)
        self.assertIn("flide-test", msg)
        self.assertIn("UI_GATE_REQUIRE_FLIDE_DEPS=1", msg)
        self.assertTrue(msg.isascii(), msg)

        recorded = get_recorded_skips()
        self.assertEqual(len(recorded), 1)
        self.assertEqual(recorded[0].category, "flide-engine-deps")
        self.assertEqual(recorded[0].requirement, "torch+triton")

        # Duplicate recording for same test+category is deduplicated
        with mock.patch.dict(os.environ, {"UI_GATE_REQUIRE_FLIDE_DEPS": "0"}, clear=False):
            with self.assertRaises(unittest.SkipTest):
                require_flide_deps(case, has_deps=False, import_error=err)
        self.assertEqual(len(get_recorded_skips()), 1)

    def test_require_flide_deps_fails_closed_when_required(self):
        case = _make_dummy_case()
        err = ModuleNotFoundError("No module named 'triton'")
        with mock.patch.dict(os.environ, {"UI_GATE_REQUIRE_FLIDE_DEPS": "1"}, clear=False):
            self.assertTrue(is_flide_deps_required())
            with self.assertRaises(AssertionError) as ctx:
                require_flide_deps(case, has_deps=False, import_error=err)

        msg = str(ctx.exception)
        self.assertIn("[REQUIRED:flide-engine-deps]", msg)
        self.assertIn("UI_GATE_REQUIRE_FLIDE_DEPS=1", msg)
        self.assertIn("flide-test", msg)
        self.assertEqual(get_recorded_skips(), ())
        failures = get_recorded_failures()
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0].category, "flide-engine-deps")
        self.assertEqual(failures[0].requirement, "torch+triton")

    def test_require_flide_cuda_skip_and_fail_closed(self):
        case = _make_dummy_case()
        require_flide_cuda(case, has_deps=True, cuda_ok=True, cuda_detail="CUDA 8.6")
        self.assertEqual(get_recorded_skips(), ())
        self.assertEqual(get_recorded_failures(), ())

        with mock.patch.dict(os.environ, {"UI_GATE_REQUIRE_FLIDE_CUDA": "0"}, clear=False):
            self.assertFalse(is_flide_cuda_required())
            with self.assertRaises(unittest.SkipTest) as ctx:
                require_flide_cuda(
                    case,
                    has_deps=True,
                    cuda_ok=False,
                    cuda_detail="CUDA device unavailable",
                )
        self.assertIn("[SKIP:flide-engine-cuda]", str(ctx.exception))
        self.assertIn("UI_GATE_REQUIRE_FLIDE_CUDA=1", str(ctx.exception))
        self.assertEqual(len(get_recorded_skips()), 1)

        with mock.patch.dict(os.environ, {"UI_GATE_REQUIRE_FLIDE_CUDA": "1"}, clear=False):
            self.assertTrue(is_flide_cuda_required())
            with self.assertRaises(AssertionError) as ctx_fail:
                require_flide_cuda(
                    case,
                    has_deps=True,
                    cuda_ok=False,
                    cuda_detail="CUDA device unavailable",
                )
        self.assertIn("[REQUIRED:flide-engine-cuda]", str(ctx_fail.exception))
        self.assertEqual(len(get_recorded_failures()), 1)

    def test_format_and_emit_summaries_and_step_summary(self):
        self.assertEqual(format_skip_summary([]), "")
        self.assertEqual(format_fail_summary([]), "")
        buf_empty = io.StringIO()
        self.assertFalse(emit_skip_summary(stream=buf_empty, entries=[]))
        self.assertFalse(emit_fail_summary(stream=buf_empty, entries=[]))

        skips = [
            FlideSkipRecord(
                "test_flide_engine.TestModuleConstants.test_a",
                "flide-engine-deps",
                "torch+triton",
                "ModuleNotFoundError: No module named 'torch'",
                "missing deps",
            ),
            FlideSkipRecord(
                "test_flide_engine.TestCudaKernels.test_b",
                "flide-engine-cuda",
                "cuda-sm86",
                "CUDA device unavailable",
                "missing cuda",
            ),
        ]
        skip_text = format_skip_summary(skips)
        self.assertIn("SKIP SUMMARY: 2 Flide-engine test(s) skipped", skip_text)
        self.assertIn("flide-engine-deps (1)", skip_text)
        self.assertIn("flide-engine-cuda (1)", skip_text)
        self.assertIn("flide-test", skip_text)
        self.assertIn("UI_GATE_REQUIRE_FLIDE_DEPS=1", skip_text)
        self.assertIn("UI_GATE_REQUIRE_FLIDE_CUDA=1", skip_text)
        self.assertTrue(skip_text.isascii(), skip_text)

        failures = [
            FlideFailRecord(
                "test_flide_engine.TestModuleConstants.test_a",
                "flide-engine-deps",
                "torch+triton",
                "ModuleNotFoundError: No module named 'torch'",
                "required deps",
            )
        ]
        fail_text = format_fail_summary(failures)
        self.assertIn("FAIL SUMMARY: 1 Flide-engine test(s) failed closed", fail_text)
        self.assertIn("flide-engine-deps (1)", fail_text)
        self.assertTrue(fail_text.isascii(), fail_text)

        with TemporaryDirectory() as td:
            step_summary = Path(td) / "step_summary.md"
            buf = io.StringIO()
            with mock.patch.dict(
                os.environ,
                {"UI_GATE_SKIP_SUMMARY": "1", "GITHUB_STEP_SUMMARY": str(step_summary)},
                clear=False,
            ):
                self.assertTrue(is_skip_summary_enabled())
                self.assertTrue(
                    emit_gate_summary(
                        stream=buf,
                        skip_entries=skips,
                        fail_entries=failures,
                        write_step_summary=True,
                    )
                )
            self.assertIn("SKIP SUMMARY: 2 Flide-engine test(s) skipped", buf.getvalue())
            self.assertIn("FAIL SUMMARY: 1 Flide-engine test(s) failed closed", buf.getvalue())
            md = step_summary.read_text(encoding="utf-8")
            self.assertIn("### ui-gate Flide Engine Gate Summary", md)
            self.assertTrue(md.isascii(), md)

            self.assertFalse(write_github_step_summary("", summary_path=step_summary))
            self.assertFalse(write_github_step_summary(skip_text, summary_path=""))

            buf_off = io.StringIO()
            with mock.patch.dict(os.environ, {"UI_GATE_SKIP_SUMMARY": "0"}, clear=False):
                self.assertFalse(is_skip_summary_enabled())
                self.assertFalse(emit_skip_summary(stream=buf_off, entries=skips))
                self.assertFalse(emit_fail_summary(stream=buf_off, entries=failures))
                self.assertFalse(
                    emit_gate_summary(stream=buf_off, skip_entries=skips, fail_entries=failures)
                )
            self.assertEqual(buf_off.getvalue(), "")

    def test_subprocess_minimal_install_skip_and_fail_closed(self):
        """Simulate a minimal install (no torch/triton) via a sitecustomize import blocker."""
        repo_root = Path(__file__).resolve().parent.parent

        with TemporaryDirectory() as td:
            blocker_dir = Path(td) / "blocker"
            blocker_dir.mkdir()
            (blocker_dir / "sitecustomize.py").write_text(
                "import sys\n"
                "class _BlockTorchTriton:\n"
                "    def find_spec(self, fullname, path, target=None):\n"
                "        root = fullname.split('.', 1)[0]\n"
                "        if root in ('torch', 'triton'):\n"
                "            raise ModuleNotFoundError(f\"Blocked optional dependency: {fullname}\")\n"
                "        return None\n"
                "sys.meta_path.insert(0, _BlockTorchTriton())\n",
                encoding="utf-8",
            )

            skip_summary = Path(td) / "skip_summary.md"
            fail_summary = Path(td) / "fail_summary.md"
            base_pythonpath = os.environ.get("PYTHONPATH", "")
            pythonpath = f"{blocker_dir}{os.pathsep}{repo_root}" + (
                f"{os.pathsep}{base_pythonpath}" if base_pythonpath else ""
            )

            env_skip = {
                **os.environ,
                "PYTHONPATH": pythonpath,
                "UI_GATE_REQUIRE_FLIDE_DEPS": "0",
                "UI_GATE_REQUIRE_FLIDE_CUDA": "0",
                "UI_GATE_SKIP_SUMMARY": "1",
                "GITHUB_STEP_SUMMARY": str(skip_summary),
            }
            proc_skip = subprocess.run(
                [sys.executable, "-m", "unittest", "tests.test_flide_engine"],
                cwd=str(repo_root),
                env=env_skip,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc_skip.returncode, 0, proc_skip.stderr)
            self.assertIn("[ui-gate tests] SKIP SUMMARY:", proc_skip.stderr)
            self.assertIn("flide-engine-deps (", proc_skip.stderr)
            self.assertIn("flide-engine-cuda (", proc_skip.stderr)
            self.assertTrue(skip_summary.is_file(), "Expected GITHUB_STEP_SUMMARY on minimal skip")
            skip_md = skip_summary.read_text(encoding="utf-8")
            self.assertIn("flide-engine-deps (", skip_md)
            self.assertTrue(skip_md.isascii(), skip_md)

            env_fail = {
                **env_skip,
                "UI_GATE_REQUIRE_FLIDE_DEPS": "1",
                "GITHUB_STEP_SUMMARY": str(fail_summary),
            }
            proc_fail = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "unittest",
                    "tests.test_flide_engine.TestModuleConstants.test_module_constants_exist",
                ],
                cwd=str(repo_root),
                env=env_fail,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(proc_fail.returncode, 0, "UI_GATE_REQUIRE_FLIDE_DEPS=1 must fail closed")
            self.assertIn("[REQUIRED:flide-engine-deps]", proc_fail.stderr)
            self.assertIn("[ui-gate tests] FAIL SUMMARY: 1 Flide-engine test(s) failed closed", proc_fail.stderr)
            self.assertNotIn("SKIP SUMMARY:", proc_fail.stderr)
            self.assertTrue(fail_summary.is_file(), "Expected GITHUB_STEP_SUMMARY on fail-closed")
            fail_md = fail_summary.read_text(encoding="utf-8")
            self.assertIn("FAIL SUMMARY: 1 Flide-engine test(s) failed closed", fail_md)
            self.assertTrue(fail_md.isascii(), fail_md)

    def test_subprocess_cpu_only_runs_deps_suite_and_surfaces_cuda_skips(self):
        """When torch+triton are installed, verify CPU-only runs pass deps fail-closed and gate CUDA skips."""
        try:
            import torch  # noqa: F401
            import triton  # noqa: F401
        except Exception:
            self.skipTest("torch and triton not installed in current interpreter")

        repo_root = Path(__file__).resolve().parent.parent
        with TemporaryDirectory() as td:
            cpu_summary = Path(td) / "cpu_summary.md"
            cuda_fail_summary = Path(td) / "cuda_fail_summary.md"

            env_cpu = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "",
                "UI_GATE_REQUIRE_FLIDE_DEPS": "1",
                "UI_GATE_REQUIRE_FLIDE_CUDA": "0",
                "UI_GATE_SKIP_SUMMARY": "1",
                "GITHUB_STEP_SUMMARY": str(cpu_summary),
            }
            proc_cpu = subprocess.run(
                [sys.executable, "-m", "unittest", "tests.test_flide_engine"],
                cwd=str(repo_root),
                env=env_cpu,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc_cpu.returncode, 0, proc_cpu.stderr)
            self.assertIn("SKIP SUMMARY: 21 Flide-engine test(s) skipped", proc_cpu.stderr)
            self.assertIn("flide-engine-cuda (21)", proc_cpu.stderr)
            self.assertNotIn("flide-engine-deps (", proc_cpu.stderr)
            self.assertIn(
                "CPU/mocked flide_int8_sm86 unit tests and minimal-install contract checks still executed.",
                proc_cpu.stderr,
            )
            self.assertTrue(cpu_summary.is_file(), "Expected GITHUB_STEP_SUMMARY on CPU-only CUDA skip")

            env_cuda_fail = {
                **env_cpu,
                "UI_GATE_REQUIRE_FLIDE_CUDA": "1",
                "GITHUB_STEP_SUMMARY": str(cuda_fail_summary),
            }
            proc_cuda_fail = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "unittest",
                    "tests.test_flide_engine.TestCudaKernels.test_dequant_i32_into_m0_n0",
                ],
                cwd=str(repo_root),
                env=env_cuda_fail,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(proc_cuda_fail.returncode, 0, "UI_GATE_REQUIRE_FLIDE_CUDA=1 must fail closed")
            self.assertIn("[REQUIRED:flide-engine-cuda]", proc_cuda_fail.stderr)
            self.assertIn("FAIL SUMMARY: 1 Flide-engine test(s) failed closed", proc_cuda_fail.stderr)
            self.assertTrue(cuda_fail_summary.is_file())

    def test_pyproject_and_ci_workflow_pin_flide_test_deps(self):
        repo_root = Path(__file__).resolve().parent.parent

        pyproject_path = repo_root / "pyproject.toml"
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        extras = data["project"]["optional-dependencies"]
        self.assertIn("flide", extras)
        self.assertIn("flide-test", extras)
        flide_reqs = "\n".join(extras["flide"])
        flide_test_reqs = "\n".join(extras["flide-test"])
        self.assertIn("torch", flide_reqs)
        self.assertIn("triton", flide_reqs)
        self.assertIn("torch", flide_test_reqs)
        self.assertIn("triton", flide_test_reqs)

        ci_path = repo_root / ".github" / "workflows" / "ci.yml"
        content = ci_path.read_text(encoding="utf-8")
        self.assertTrue(content.isascii(), "CI workflow must stay ASCII / zero-emoji")
        self.assertIn("flide-engine:", content)
        self.assertIn('.[flide-test]', content)
        self.assertIn('UI_GATE_REQUIRE_FLIDE_DEPS: "1"', content)
        self.assertIn('test_flide*.py', content)
        self.assertIn("GITHUB_STEP_SUMMARY", content)


if __name__ == "__main__":
    unittest.main()
