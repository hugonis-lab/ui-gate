"""Shared Flide engine (torch/triton/CUDA) availability gate and skip/fail summaries.

Prevents ``ui_gate.engines.flide_int8_sm86`` tests from skipping silently in
minimal or CPU-only environments:

* When ``torch`` or ``triton`` is missing and ``UI_GATE_REQUIRE_FLIDE_DEPS=1``
  is set, dependency-gated tests fail closed via ``TestCase.fail(...)`` instead
  of skipping, and an explicit plain-text fail-closed summary is emitted to
  ``stderr`` (and appended to ``GITHUB_STEP_SUMMARY`` when set) at process exit.
* When CUDA sm_86+ (compute capability >= 8.0) is unavailable and
  ``UI_GATE_REQUIRE_FLIDE_CUDA=1`` is set, CUDA/Triton kernel tests fail closed
  instead of skipping and emit an explicit fail-closed summary.
* Otherwise, every skipped test is recorded and an explicit plain-text
  skip-reason summary is emitted to ``stderr`` (and appended to
  ``GITHUB_STEP_SUMMARY`` when set) at process exit (unless
  ``UI_GATE_SKIP_SUMMARY=0``), listing skipped test counts, categories, test
  IDs, missing requirements, and remediation commands.
"""
from __future__ import annotations

import atexit
import functools
import os
import sys
import unittest
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence, TextIO, TypeVar

_TRUTHY = ("1", "true", "yes", "on", "strict")
_FALSY = ("0", "false", "no", "off")

_T = TypeVar("_T", bound=type[unittest.TestCase])

# Ensure `_flide_gate` and `tests._flide_gate` share a single registry
# regardless of whether tests run via `unittest discover -s tests` or dotted paths.
sys.modules.setdefault("_flide_gate", sys.modules[__name__])
sys.modules.setdefault("tests._flide_gate", sys.modules[__name__])


@dataclass(frozen=True)
class FlideSkipRecord:
    test_id: str
    category: str
    requirement: str
    detail: str
    reason: str


@dataclass(frozen=True)
class FlideFailRecord:
    test_id: str
    category: str
    requirement: str
    detail: str
    reason: str


_RECORDED_SKIPS: list[FlideSkipRecord] = []
_RECORDED_SKIP_KEYS: set[tuple[str, str]] = set()
_RECORDED_FAILURES: list[FlideFailRecord] = []
_RECORDED_FAIL_KEYS: set[tuple[str, str]] = set()
_ATEXIT_REGISTERED = False


def is_flide_deps_required() -> bool:
    """Return True when UI_GATE_REQUIRE_FLIDE_DEPS demands fail-closed execution."""
    return os.environ.get("UI_GATE_REQUIRE_FLIDE_DEPS", "").strip().lower() in _TRUTHY


def is_flide_cuda_required() -> bool:
    """Return True when UI_GATE_REQUIRE_FLIDE_CUDA demands fail-closed execution."""
    return os.environ.get("UI_GATE_REQUIRE_FLIDE_CUDA", "").strip().lower() in _TRUTHY


def is_skip_summary_enabled() -> bool:
    """Return True unless UI_GATE_SKIP_SUMMARY is explicitly disabled."""
    raw = os.environ.get("UI_GATE_SKIP_SUMMARY", "1").strip().lower()
    return raw not in _FALSY


def format_import_error(exc: BaseException | str | None) -> str:
    """Return a concise single-line ASCII description of an import failure."""
    if exc is None:
        return "torch/triton not installed"
    if isinstance(exc, BaseException):
        detail = f"{type(exc).__name__}: {exc}".strip()
    else:
        detail = str(exc).strip()
    if not detail:
        return "torch/triton not installed"
    return detail.encode("ascii", "replace").decode("ascii")


def probe_flide_cuda(
    *,
    has_deps: bool,
    torch_mod=None,
    flide_mod=None,
    import_error: BaseException | str | None = None,
    device: int = 0,
) -> tuple[bool, str]:
    """Check whether Ampere+ (compute capability >= 8.0) CUDA is available."""
    if not has_deps or torch_mod is None or flide_mod is None:
        return False, f"torch/triton unavailable ({format_import_error(import_error)})"
    try:
        if not torch_mod.cuda.is_available():
            return False, "CUDA device unavailable"
        cap = tuple(torch_mod.cuda.get_device_capability(device))
        if bool(flide_mod.supported_i8(device)):
            return True, f"CUDA device {device} compute capability {cap[0]}.{cap[1]}"
        return False, f"CUDA device {device} compute capability {cap[0]}.{cap[1]} < 8.0"
    except Exception as exc:
        return False, f"CUDA probe failed ({format_import_error(exc)})"


def reset_skip_registry() -> None:
    """Clear recorded Flide engine skips (intended for unit tests of this helper)."""
    _RECORDED_SKIPS.clear()
    _RECORDED_SKIP_KEYS.clear()


def reset_failure_registry() -> None:
    """Clear recorded fail-closed Flide engine failures (intended for unit tests)."""
    _RECORDED_FAILURES.clear()
    _RECORDED_FAIL_KEYS.clear()


def get_recorded_skips() -> tuple[FlideSkipRecord, ...]:
    """Return an immutable snapshot of Flide engine skips recorded in this process."""
    return tuple(_RECORDED_SKIPS)


def get_recorded_failures() -> tuple[FlideFailRecord, ...]:
    """Return an immutable snapshot of fail-closed Flide engine failures in this process."""
    return tuple(_RECORDED_FAILURES)


def _ensure_atexit_hook() -> None:
    global _ATEXIT_REGISTERED
    if not _ATEXIT_REGISTERED:
        atexit.register(emit_gate_summary)
        _ATEXIT_REGISTERED = True


def record_flide_skip(
    test_id: str,
    *,
    category: str,
    requirement: str,
    detail: str,
    reason: str,
) -> None:
    """Record a skipped Flide-engine test for the end-of-run summary."""
    key = (test_id, category)
    if key in _RECORDED_SKIP_KEYS:
        return
    _RECORDED_SKIP_KEYS.add(key)
    _RECORDED_SKIPS.append(
        FlideSkipRecord(
            test_id=test_id,
            category=category,
            requirement=requirement,
            detail=detail,
            reason=reason,
        )
    )
    _ensure_atexit_hook()


def record_flide_failure(
    test_id: str,
    *,
    category: str,
    requirement: str,
    detail: str,
    reason: str,
) -> None:
    """Record a fail-closed Flide-engine failure for the end-of-run summary."""
    key = (test_id, category)
    if key in _RECORDED_FAIL_KEYS:
        return
    _RECORDED_FAIL_KEYS.add(key)
    _RECORDED_FAILURES.append(
        FlideFailRecord(
            test_id=test_id,
            category=category,
            requirement=requirement,
            detail=detail,
            reason=reason,
        )
    )
    _ensure_atexit_hook()


def format_skip_summary(entries: Sequence[FlideSkipRecord] | None = None) -> str:
    """Render a deterministic, plain-text (ASCII / zero-emoji) skip-reason summary."""
    records = list(_RECORDED_SKIPS if entries is None else entries)
    if not records:
        return ""

    grouped: OrderedDict[str, list[FlideSkipRecord]] = OrderedDict()
    requirements: list[str] = []
    for rec in records:
        grouped.setdefault(rec.category, []).append(rec)
        if rec.requirement not in requirements:
            requirements.append(rec.requirement)

    req_label = ", ".join(requirements)
    lines = [
        "",
        f"[ui-gate tests] SKIP SUMMARY: {len(records)} Flide-engine test(s) skipped (missing: {req_label})",
    ]
    for category, items in grouped.items():
        details = []
        for item in items:
            if item.detail and item.detail not in details:
                details.append(item.detail)
        detail_suffix = f" [{'; '.join(details)}]" if details else ""
        short_names = [item.test_id.rsplit(".", 1)[-1] for item in items]
        lines.append(f"  - {category} ({len(items)}){detail_suffix}: {', '.join(short_names)}")

    categories = set(grouped.keys())
    if "flide-engine-deps" in categories:
        lines.append(
            "  Minimal-install contract checks for flide_int8_sm86 still executed."
        )
    else:
        lines.append(
            "  CPU/mocked flide_int8_sm86 unit tests and minimal-install contract checks still executed."
        )
    lines.append(
        '  Remediation: install `pip install -e ".[flide-test]"` (and set UI_GATE_REQUIRE_FLIDE_DEPS=1 '
        "to fail closed on torch/triton), or run on an Ampere sm_86+ CUDA host with "
        "UI_GATE_REQUIRE_FLIDE_CUDA=1 to fail closed on Triton kernels."
    )
    return "\n".join(lines) + "\n"


def format_fail_summary(entries: Sequence[FlideFailRecord] | None = None) -> str:
    """Render a deterministic, plain-text (ASCII / zero-emoji) fail-closed summary."""
    records = list(_RECORDED_FAILURES if entries is None else entries)
    if not records:
        return ""

    grouped: OrderedDict[str, list[FlideFailRecord]] = OrderedDict()
    requirements: list[str] = []
    for rec in records:
        grouped.setdefault(rec.category, []).append(rec)
        if rec.requirement not in requirements:
            requirements.append(rec.requirement)

    req_label = ", ".join(requirements)
    lines = [
        "",
        f"[ui-gate tests] FAIL SUMMARY: {len(records)} Flide-engine test(s) failed closed (missing: {req_label})",
    ]
    for category, items in grouped.items():
        details = []
        for item in items:
            if item.detail and item.detail not in details:
                details.append(item.detail)
        detail_suffix = f" [{'; '.join(details)}]" if details else ""
        short_names = [item.test_id.rsplit(".", 1)[-1] for item in items]
        lines.append(f"  - {category} ({len(items)}){detail_suffix}: {', '.join(short_names)}")
    lines.append(
        "  Fail-closed Flide engine gate enforced via UI_GATE_REQUIRE_FLIDE_DEPS=1 / UI_GATE_REQUIRE_FLIDE_CUDA=1."
    )
    lines.append(
        '  Remediation: install `pip install -e ".[flide-test]"` or run on an Ampere sm_86+ CUDA host.'
    )
    return "\n".join(lines) + "\n"


def write_github_step_summary(
    text: str,
    *,
    summary_path: str | Path | None = None,
) -> bool:
    """Append a plain-text summary block to GITHUB_STEP_SUMMARY when configured."""
    body = text.strip()
    if not body:
        return False
    raw_path = (
        os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
        if summary_path is None
        else str(summary_path).strip()
    )
    if not raw_path:
        return False
    target = Path(raw_path)
    try:
        with target.open("a", encoding="utf-8") as fh:
            fh.write("### ui-gate Flide Engine Gate Summary\n\n```text\n")
            fh.write(body)
            fh.write("\n```\n\n")
    except OSError:
        return False
    return True


def emit_skip_summary(
    stream: TextIO | None = None,
    entries: Sequence[FlideSkipRecord] | None = None,
    *,
    write_step_summary: bool | None = None,
) -> bool:
    """Write the Flide engine skip summary to stderr (or stream) when skips occurred."""
    if not is_skip_summary_enabled():
        return False
    text = format_skip_summary(entries)
    if not text:
        return False
    target = sys.stderr if stream is None else stream
    target.write(text)
    target.flush()
    should_write_ci = (
        (stream is None and entries is None)
        if write_step_summary is None
        else write_step_summary
    )
    if should_write_ci:
        write_github_step_summary(text)
    return True


def emit_fail_summary(
    stream: TextIO | None = None,
    entries: Sequence[FlideFailRecord] | None = None,
    *,
    write_step_summary: bool | None = None,
) -> bool:
    """Write the Flide engine fail-closed summary to stderr (or stream) when failures occurred."""
    if not is_skip_summary_enabled():
        return False
    text = format_fail_summary(entries)
    if not text:
        return False
    target = sys.stderr if stream is None else stream
    target.write(text)
    target.flush()
    should_write_ci = (
        (stream is None and entries is None)
        if write_step_summary is None
        else write_step_summary
    )
    if should_write_ci:
        write_github_step_summary(text)
    return True


def emit_gate_summary(
    stream: TextIO | None = None,
    *,
    skip_entries: Sequence[FlideSkipRecord] | None = None,
    fail_entries: Sequence[FlideFailRecord] | None = None,
    write_step_summary: bool | None = None,
) -> bool:
    """Emit recorded Flide engine skip and/or fail-closed summaries to stderr and CI step summary."""
    if not is_skip_summary_enabled():
        return False
    parts = [
        part
        for part in (
            format_skip_summary(skip_entries),
            format_fail_summary(fail_entries),
        )
        if part
    ]
    if not parts:
        return False
    combined = "".join(parts)
    target = sys.stderr if stream is None else stream
    target.write(combined)
    target.flush()
    should_write_ci = (
        (stream is None and skip_entries is None and fail_entries is None)
        if write_step_summary is None
        else write_step_summary
    )
    if should_write_ci:
        write_github_step_summary(combined)
    return True


def require_flide_deps(
    case: unittest.TestCase,
    *,
    has_deps: bool,
    import_error: BaseException | str | None = None,
    category: str = "flide-engine-deps",
) -> None:
    """Ensure torch + triton are available or explicitly surface/fail-closed the skip."""
    if has_deps:
        return
    detail = format_import_error(import_error)
    if is_flide_deps_required():
        fail_reason = (
            f"[REQUIRED:{category}] torch and triton are required while "
            f"UI_GATE_REQUIRE_FLIDE_DEPS=1 ({detail}; install with "
            '`pip install -e ".[flide-test]"`)'
        )
        record_flide_failure(
            case.id(),
            category=category,
            requirement="torch+triton",
            detail=detail,
            reason=fail_reason,
        )
        case.fail(fail_reason)

    reason = (
        f"[SKIP:{category}] torch and triton are required for flide_int8_sm86 tests "
        f'({detail}; install with `pip install -e ".[flide-test]"` or set '
        "UI_GATE_REQUIRE_FLIDE_DEPS=1 to fail closed)"
    )
    record_flide_skip(
        case.id(),
        category=category,
        requirement="torch+triton",
        detail=detail,
        reason=reason,
    )
    case.skipTest(reason)
    raise AssertionError("unreachable")  # pragma: no cover


def require_flide_cuda(
    case: unittest.TestCase,
    *,
    has_deps: bool,
    cuda_ok: bool,
    cuda_detail: str = "",
    category: str = "flide-engine-cuda",
) -> None:
    """Ensure CUDA sm_86+ (compute capability >= 8.0) is available or surface/fail-closed."""
    if has_deps and cuda_ok:
        return
    detail = (cuda_detail or ("CUDA sm_86+ unavailable" if has_deps else "torch/triton not installed")).strip()
    detail = detail.encode("ascii", "replace").decode("ascii")
    if is_flide_cuda_required():
        fail_reason = (
            f"[REQUIRED:{category}] CUDA sm_86+ (compute capability >= 8.0) is required "
            f"while UI_GATE_REQUIRE_FLIDE_CUDA=1 ({detail})"
        )
        record_flide_failure(
            case.id(),
            category=category,
            requirement="cuda-sm86",
            detail=detail,
            reason=fail_reason,
        )
        case.fail(fail_reason)

    reason = (
        f"[SKIP:{category}] CUDA sm_86+ (compute capability >= 8.0) required for Triton kernel tests "
        f"({detail}; set UI_GATE_REQUIRE_FLIDE_CUDA=1 on a GPU host to fail closed)"
    )
    record_flide_skip(
        case.id(),
        category=category,
        requirement="cuda-sm86",
        detail=detail,
        reason=reason,
    )
    case.skipTest(reason)
    raise AssertionError("unreachable")  # pragma: no cover


def require_flide_deps_class(
    *,
    has_deps: bool,
    import_error: BaseException | str | None = None,
    category: str = "flide-engine-deps",
) -> Callable[[_T], _T]:
    """Class decorator that enforces ``require_flide_deps`` at the start of ``setUp``."""

    def _decorate(cls: _T) -> _T:
        orig_set_up = cls.setUp

        @functools.wraps(orig_set_up)
        def _wrapped_set_up(self):
            require_flide_deps(
                self,
                has_deps=has_deps,
                import_error=import_error,
                category=category,
            )
            return orig_set_up(self)

        cls.setUp = _wrapped_set_up  # type: ignore[method-assign]
        return cls

    return _decorate


def require_flide_cuda_class(
    *,
    has_deps: bool,
    cuda_ok: bool,
    cuda_detail: str = "",
    category: str = "flide-engine-cuda",
) -> Callable[[_T], _T]:
    """Class decorator that enforces ``require_flide_cuda`` at the start of ``setUp``."""

    def _decorate(cls: _T) -> _T:
        orig_set_up = cls.setUp

        @functools.wraps(orig_set_up)
        def _wrapped_set_up(self):
            require_flide_cuda(
                self,
                has_deps=has_deps,
                cuda_ok=cuda_ok,
                cuda_detail=cuda_detail,
                category=category,
            )
            return orig_set_up(self)

        cls.setUp = _wrapped_set_up  # type: ignore[method-assign]
        return cls

    return _decorate
