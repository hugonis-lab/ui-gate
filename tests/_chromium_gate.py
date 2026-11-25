"""Shared Chromium availability gate and explicit skip-reason summary for tests.

Prevents Chromium-dependent Tier-1 live browser tests from skipping silently
in minimal or headless environments:

* When Chromium is missing and ``UI_GATE_REQUIRE_CHROMIUM=1`` is set, tests
  fail closed via ``TestCase.fail(...)`` instead of skipping.
* Otherwise, every skipped test is recorded and an explicit plain-text
  skip-reason summary is emitted to ``stderr`` at process exit (unless
  ``UI_GATE_SKIP_SUMMARY=0``), listing skipped test counts, categories, test
  IDs, and remediation flags.
"""
from __future__ import annotations

import atexit
import os
import shutil
import sys
import unittest
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, TextIO

from ui_gate.config import GateConfig

_TRUTHY = ("1", "true", "yes", "on", "strict")
_FALSY = ("0", "false", "no", "off")

# Ensure `_chromium_gate` and `tests._chromium_gate` share a single registry
# regardless of whether tests run via `unittest discover -s tests` or dotted paths.
sys.modules.setdefault("_chromium_gate", sys.modules[__name__])
sys.modules.setdefault("tests._chromium_gate", sys.modules[__name__])


@dataclass(frozen=True)
class ChromiumSkipRecord:
    test_id: str
    category: str
    chromium_bin: str
    reason: str


_RECORDED_SKIPS: list[ChromiumSkipRecord] = []
_RECORDED_KEYS: set[tuple[str, str]] = set()
_ATEXIT_REGISTERED = False


def is_chromium_required() -> bool:
    """Return True when UI_GATE_REQUIRE_CHROMIUM demands fail-closed execution."""
    return os.environ.get("UI_GATE_REQUIRE_CHROMIUM", "").strip().lower() in _TRUTHY


def is_skip_summary_enabled() -> bool:
    """Return True unless UI_GATE_SKIP_SUMMARY is explicitly disabled."""
    raw = os.environ.get("UI_GATE_SKIP_SUMMARY", "1").strip().lower()
    return raw not in _FALSY


def resolve_chromium_binary(chromium_bin: str) -> str | None:
    """Resolve a configured Chromium binary name or explicit executable path."""
    candidate = str(chromium_bin or "").strip()
    if not candidate:
        return None
    found = shutil.which(candidate)
    if found:
        return found
    p = Path(candidate)
    if p.is_file() and os.access(p, os.X_OK):
        return str(p)
    return None


def reset_skip_registry() -> None:
    """Clear recorded Chromium skips (intended for unit tests of this helper)."""
    _RECORDED_SKIPS.clear()
    _RECORDED_KEYS.clear()


def get_recorded_skips() -> tuple[ChromiumSkipRecord, ...]:
    """Return an immutable snapshot of Chromium skips recorded in this process."""
    return tuple(_RECORDED_SKIPS)


def _ensure_atexit_hook() -> None:
    global _ATEXIT_REGISTERED
    if not _ATEXIT_REGISTERED:
        atexit.register(emit_skip_summary)
        _ATEXIT_REGISTERED = True


def record_chromium_skip(
    test_id: str,
    *,
    category: str,
    chromium_bin: str,
    reason: str,
) -> None:
    """Record a skipped Chromium-dependent test for the end-of-run summary."""
    key = (test_id, category)
    if key in _RECORDED_KEYS:
        return
    _RECORDED_KEYS.add(key)
    _RECORDED_SKIPS.append(
        ChromiumSkipRecord(
            test_id=test_id,
            category=category,
            chromium_bin=chromium_bin,
            reason=reason,
        )
    )
    _ensure_atexit_hook()


def format_skip_summary(entries: Sequence[ChromiumSkipRecord] | None = None) -> str:
    """Render a deterministic, plain-text (zero-emoji) skip-reason summary."""
    records = list(_RECORDED_SKIPS if entries is None else entries)
    if not records:
        return ""

    grouped: OrderedDict[str, list[ChromiumSkipRecord]] = OrderedDict()
    binaries: list[str] = []
    for rec in records:
        grouped.setdefault(rec.category, []).append(rec)
        if rec.chromium_bin not in binaries:
            binaries.append(rec.chromium_bin)

    bins_label = ", ".join(repr(b) for b in binaries)
    lines = [
        "",
        f"[ui-gate tests] SKIP SUMMARY: {len(records)} Chromium-dependent test(s) skipped (missing binary: {bins_label})",
    ]
    for category, items in grouped.items():
        short_names = [item.test_id.rsplit(".", 1)[-1] for item in items]
        lines.append(f"  - {category} ({len(items)}): {', '.join(short_names)}")
    lines.append(
        "  Fallback unit-level Tier-1 DOM/APCA, guardrail, and runtime invariant checks still executed."
    )
    lines.append(
        "  Remediation: install Chromium, set UI_GATE_CHROMIUM_BIN=/path/to/chromium, "
        "or set UI_GATE_REQUIRE_CHROMIUM=1 to fail closed."
    )
    return "\n".join(lines) + "\n"


def emit_skip_summary(
    stream: TextIO | None = None,
    entries: Sequence[ChromiumSkipRecord] | None = None,
) -> bool:
    """Write the Chromium skip summary to stderr (or stream) when skips occurred."""
    if not is_skip_summary_enabled():
        return False
    text = format_skip_summary(entries)
    if not text:
        return False
    target = sys.stderr if stream is None else stream
    target.write(text)
    target.flush()
    return True


def require_chromium(
    case: unittest.TestCase,
    cfg: GateConfig | None = None,
    *,
    category: str = "tier1-live-chromium",
) -> str:
    """Ensure Chromium is available or explicitly surface/fail-closed the skip.

    Returns the resolved Chromium binary path when available.
    """
    active_cfg = cfg if cfg is not None else GateConfig()
    chromium_bin = active_cfg.chromium_bin
    resolved = resolve_chromium_binary(chromium_bin)
    if resolved is not None:
        return resolved

    if is_chromium_required():
        case.fail(
            f"[REQUIRED:{category}] Chromium binary {chromium_bin!r} not installed while "
            "UI_GATE_REQUIRE_CHROMIUM=1 (install Chromium or set UI_GATE_CHROMIUM_BIN)"
        )

    reason = (
        f"[SKIP:{category}] Chromium binary {chromium_bin!r} not installed "
        "(set UI_GATE_REQUIRE_CHROMIUM=1 to fail closed; set UI_GATE_CHROMIUM_BIN to override)"
    )
    record_chromium_skip(
        case.id(),
        category=category,
        chromium_bin=chromium_bin,
        reason=reason,
    )
    case.skipTest(reason)
    raise AssertionError("unreachable")  # pragma: no cover
