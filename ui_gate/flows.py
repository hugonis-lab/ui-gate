"""Declarative UX flow runner with CDP latency/CLS/5-state budgets and multi-frame System-One scoring."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from .capture import _apply_auth_query, _free_port
from .config import GateConfig
from .core import aggregate_verdict
from .tiers.tier1_dom import build_emoji_probe_js
from .tiers.tier1_guardrails import (
    build_slop_probe_js,
    evaluate_flow_state_coverage,
    normalize_ui_state,
    parse_required_states,
)
from .tiers.tier3_systemone import classify_verdict

VALID_ACTIONS: tuple[str, ...] = (
    "goto",
    "click",
    "type",
    "press",
    "wait_for",
    "sleep",
    "assert_dom",
    "set_offline",
    "screenshot",
)

VISUAL_ACTIONS: frozenset[str] = frozenset({"goto", "click", "type", "set_offline", "screenshot"})

VIEWPORT_PRESETS: dict[str, tuple[int, int, bool]] = {
    "mobile": (374, 812, True),
    "fold-cover": (374, 844, True),
    "foldable": (374, 844, True),
    "fold-inner": (768, 720, True),
    "tablet": (820, 1180, True),
    "tablet-portrait": (820, 1180, True),
    "tablet-landscape": (1024, 768, False),
    "desktop": (1280, 800, False),
}

SENSITIVE_PARAM_EXACT: frozenset[str] = frozenset({
    "token",
    "key",
    "apikey",
    "api_key",
    "secret",
    "password",
    "passwd",
    "pwd",
    "auth",
    "authorization",
    "access_token",
    "refresh_token",
    "id_token",
    "session",
    "session_id",
    "sid",
    "sig",
    "signature",
    "jwt",
    "bearer",
    "credential",
    "credentials",
    "cookie",
    "code",
})

SENSITIVE_PARAM_SUFFIXES: tuple[str, ...] = (
    "_token",
    "_key",
    "_secret",
    "_password",
    "_passwd",
    "_auth",
    "_sig",
    "_signature",
    "_jwt",
)

_SENSITIVE_TEXT_RE = re.compile(
    r"([?&#](?:[A-Za-z0-9._-]*(?:token|key|secret|pass(?:wd|word)?|auth|jwt|sig(?:nature)?|bearer|session|cookie)[A-Za-z0-9._-]*)=)([^&#\s\"'<>]+)",
    re.IGNORECASE,
)

FLOW_NOUL_KEYS: tuple[str, ...] = (
    "immediate_feedback",
    "smooth_continuity",
    "flow_completed",
)

FLOW_SYSTEMONE_QUESTIONS: dict[str, dict[str, Any]] = {
    "immediate_feedback": {
        "type": "noul",
        "instructions": (
            "Interactive controls (tabs, buttons, and inputs) provide crisp, immediate visual feedback "
            "after each user action without dead clicks or sluggish stalls."
        ),
    },
    "smooth_continuity": {
        "type": "noul",
        "instructions": (
            "Transitions across the chronological keyframes maintain smooth visual continuity with "
            "no jarring layout jumps, broken overlays, or unexpected chrome flicker."
        ),
    },
    "flow_completed": {
        "type": "noul",
        "instructions": (
            "The multi-step user journey progresses cleanly through every intended view and reaches "
            "its expected end state without getting stuck or entering a broken state."
        ),
    },
    "primary_flow_friction": {
        "type": "choice",
        "instructions": "What is the single most prominent temporal UX friction across this user flow, if any?",
        "criteria": {
            "none": "No major flow friction; responsive, continuous, and complete end-to-end journey",
            "dead_click": "Unresponsive button/tab click or delayed feedback with no visible transition",
            "layout_jump": "Noticeable layout shift, jumping content, or unstable viewport framing",
            "stuck_loading": "Persistent spinner, skeleton, or incomplete view that fails to settle",
            "lost_focus": "Input focus lost, typing failed to appear, or disrupted composer interaction",
            "broken_state": "Error overlay, empty broken container, clipped shell, or corrupted UI state",
        },
    },
}

_CLS_OBSERVER_JS = """
(() => {
  if (window.__uiGateClsInstalled) return;
  window.__uiGateClsInstalled = true;
  window.__uiGateCls = 0;
  window.__uiGateClsEntries = [];
  try {
    const po = new PerformanceObserver((list) => {
      for (const entry of list.getEntries()) {
        if (!entry.hadRecentInput) {
          const val = Number(entry.value || 0);
          window.__uiGateCls += val;
          window.__uiGateClsEntries.push({
            t: Math.round(entry.startTime || 0),
            value: Number(val.toFixed(6))
          });
        }
      }
    });
    po.observe({ type: 'layout-shift', buffered: true });
  } catch (err) {}
})();
"""

_KEY_SPECS: dict[str, tuple[str, int, str]] = {
    "Enter": ("Enter", 13, "\r"),
    "Tab": ("Tab", 9, "\t"),
    "Escape": ("Escape", 27, ""),
    "Backspace": ("Backspace", 8, ""),
    "Delete": ("Delete", 46, ""),
    "Space": ("Space", 32, " "),
    "ArrowUp": ("ArrowUp", 38, ""),
    "ArrowDown": ("ArrowDown", 40, ""),
    "ArrowLeft": ("ArrowLeft", 37, ""),
    "ArrowRight": ("ArrowRight", 39, ""),
    "Home": ("Home", 36, ""),
    "End": ("End", 35, ""),
    "PageUp": ("PageUp", 33, ""),
    "PageDown": ("PageDown", 34, ""),
}

_MODIFIER_FLAGS: dict[str, int] = {
    "alt": 1,
    "control": 2,
    "ctrl": 2,
    "meta": 4,
    "cmd": 4,
    "shift": 8,
}


def _is_sensitive_param(name: str) -> bool:
    low = name.strip().lower()
    if low in SENSITIVE_PARAM_EXACT:
        return True
    return any(low.endswith(sfx) for sfx in SENSITIVE_PARAM_SUFFIXES)


def _redact_kv_string(raw: str) -> str:
    if not raw or "=" not in raw:
        return raw
    pairs = urllib.parse.parse_qsl(raw, keep_blank_values=True)
    if not pairs:
        return raw
    redacted = [(k, "REDACTED" if _is_sensitive_param(k) else v) for k, v in pairs]
    return urllib.parse.urlencode(redacted, safe=":/")


def redact_url(url: str) -> str:
    """Redact sensitive query params, fragment params, and userinfo credentials from a URL."""
    if not url:
        return url
    try:
        parts = urllib.parse.urlsplit(url)
    except Exception:
        return redact_urls_in_text(url)

    netloc = parts.netloc
    if "@" in netloc:
        userinfo, hostport = netloc.rsplit("@", 1)
        if ":" in userinfo:
            user, _ = userinfo.split(":", 1)
            netloc = f"{user}:REDACTED@{hostport}"
        else:
            netloc = f"REDACTED@{hostport}"

    query = _redact_kv_string(parts.query)
    fragment = _redact_kv_string(parts.fragment) if "=" in parts.fragment else parts.fragment
    return urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, query, fragment))


def redact_urls_in_text(text: str) -> str:
    """Scrub sensitive query/fragment parameters embedded inside arbitrary log or error text."""
    if not text:
        return text
    return _SENSITIVE_TEXT_RE.sub(r"\1REDACTED", text)


def resolve_viewport(viewport: str) -> tuple[int, int, bool]:
    """Resolve 'mobile', 'desktop', or 'WxH' into (width, height, is_mobile)."""
    key = (viewport or "desktop").strip().lower()
    if key in VIEWPORT_PRESETS:
        return VIEWPORT_PRESETS[key]
    if "x" in key:
        w_s, _, h_s = key.partition("x")
        w, h = int(w_s), int(h_s)
        if w <= 0 or h <= 0:
            raise ValueError(f"Viewport dimensions must be positive: {viewport!r}")
        return (w, h, w < 900)
    raise ValueError(f"Unsupported viewport {viewport!r}; expected 'mobile', 'desktop', or 'WxH'")


def _slugify(text: str, fallback: str = "step") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", (text or "").strip().lower()).strip("-")
    return cleaned[:40] or fallback


@dataclass
class FlowStep:
    """One declarative UX action inside a FlowSpec."""

    action: str
    label: str = ""
    url: str = ""
    selector: str = ""
    text: str = ""
    clear: bool = False
    key: str = ""
    expr: str = ""
    offline: bool = False
    ms: int | None = None
    timeout_ms: int = 5000
    budget_ms: float | None = None
    max_cls_delta: float | None = None
    state_name: str = ""
    ui_state: str = ""
    capture: bool | None = None
    visible: bool = True

    def __post_init__(self) -> None:
        self.action = self.action.strip().lower()
        if self.action not in VALID_ACTIONS:
            raise ValueError(f"Unknown flow action {self.action!r}; valid actions: {', '.join(VALID_ACTIONS)}")
        if self.action == "click" and self.budget_ms is None:
            self.budget_ms = 100.0
        if self.action in ("click", "type") and not self.selector:
            raise ValueError(f"Action {self.action!r} requires a non-empty 'selector'")
        if self.action == "press" and not self.key:
            raise ValueError("Action 'press' requires a non-empty 'key'")
        if self.action == "assert_dom" and not self.expr:
            raise ValueError("Action 'assert_dom' requires a non-empty 'expr'")
        if self.action == "wait_for" and not self.selector and not self.expr:
            raise ValueError("Action 'wait_for' requires 'selector' or 'expr'")
        if not self.label:
            self.label = self._default_label()

    def _default_label(self) -> str:
        if self.action == "goto":
            return f"goto {redact_url(self.url) or 'target'}"
        if self.action == "click":
            return f"click {self.selector}"
        if self.action == "type":
            return f"clear {self.selector}" if (self.clear and not self.text) else f"type {self.selector}"
        if self.action == "press":
            return f"press {self.key}"
        if self.action == "wait_for":
            return f"wait_for {self.selector or 'expr'}"
        if self.action == "sleep":
            return f"sleep {self.ms if self.ms is not None else 250}ms"
        if self.action == "assert_dom":
            return "assert_dom"
        if self.action == "set_offline":
            return "go offline" if self.offline else "go online"
        return "screenshot"

    @property
    def should_capture(self) -> bool:
        if self.action == "screenshot":
            return True
        if self.capture is not None:
            return bool(self.capture)
        return self.action in VISUAL_ACTIONS

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FlowStep":
        if not isinstance(data, dict):
            raise ValueError("Flow step must be a JSON object")
        action = str(data.get("action", "")).strip().lower()
        budget_raw = data.get("budget_ms", None)
        if action == "click" and "budget_ms" not in data:
            budget_ms: float | None = 100.0
        elif budget_raw is None:
            budget_ms = None
        else:
            budget_ms = float(budget_raw)
        max_cls_raw = data.get("max_cls_delta", None)
        return cls(
            action=action,
            label=str(data.get("label", "")),
            url=str(data.get("url", "")),
            selector=str(data.get("selector", "")),
            text=str(data.get("text", "")),
            clear=bool(data.get("clear", False)),
            key=str(data.get("key", "")),
            expr=str(data.get("expr", "")),
            offline=bool(data.get("offline", False)),
            ms=int(data["ms"]) if data.get("ms") is not None else None,
            timeout_ms=int(data.get("timeout_ms", 5000)),
            budget_ms=budget_ms,
            max_cls_delta=float(max_cls_raw) if max_cls_raw is not None else None,
            state_name=str(data.get("state_name", "")),
            ui_state=str(data.get("ui_state") or data.get("state_kind") or ""),
            capture=data["capture"] if "capture" in data and data["capture"] is not None else None,
            visible=bool(data.get("visible", True)),
        )


@dataclass
class FlowSpec:
    """Declarative multi-step UX flow specification."""

    name: str
    steps: list[FlowStep]
    description: str = ""
    url: str = ""
    viewport: str = "desktop"
    max_cls: float = 0.10
    max_console_errors: int = 0
    max_failed_requests: int = 0
    max_emojis: int = 0
    max_overflow_px: int = 0
    max_slop_flags: int = 0
    check_overflow: bool = True
    check_slop: bool = True
    require_five_states: bool = False
    required_states: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("FlowSpec requires a non-empty 'name'")
        if not self.steps:
            raise ValueError("FlowSpec requires at least one step")
        if self.require_five_states or self.required_states:
            self.required_states = parse_required_states(
                self.required_states,
                require_five_states=self.require_five_states,
            )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FlowSpec":
        if not isinstance(data, dict):
            raise ValueError("Flow spec root must be a JSON object")
        raw_steps = data.get("steps")
        if not isinstance(raw_steps, list) or not raw_steps:
            raise ValueError("Flow spec must contain a non-empty 'steps' list")
        req_five = bool(data.get("require_five_states", False))
        req_states = parse_required_states(data.get("required_states"), require_five_states=req_five)
        return cls(
            name=str(data.get("name", "unnamed-flow")),
            description=str(data.get("description", "")),
            url=str(data.get("url", "")),
            viewport=str(data.get("viewport", "desktop")),
            max_cls=float(data.get("max_cls", 0.10)),
            max_console_errors=int(data.get("max_console_errors", 0)),
            max_failed_requests=int(data.get("max_failed_requests", 0)),
            max_emojis=int(data.get("max_emojis", 0)),
            max_overflow_px=int(data.get("max_overflow_px", 0)),
            max_slop_flags=int(data.get("max_slop_flags", 0)),
            check_overflow=bool(data.get("check_overflow", True)),
            check_slop=bool(data.get("check_slop", True)),
            require_five_states=req_five,
            required_states=req_states,
            steps=[FlowStep.from_dict(s) for s in raw_steps],
        )

    @classmethod
    def from_file(cls, path: Path | str) -> "FlowSpec":
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(data)


@dataclass
class FlowStepResult:
    """Measured telemetry and pass/fail status for a single executed flow step."""

    index: int
    action: str
    label: str
    state_name: str
    t_ms: float
    delta_ms: float
    budget_ms: float | None
    budget_ok: bool
    cls_total: float
    cls_delta: float
    status: str  # "PASS" | "FAIL"
    detail: str = ""
    screenshot_path: str | None = None
    network_requests: int = 0
    failed_requests: list[dict[str, Any]] = field(default_factory=list)
    console_errors: list[dict[str, Any]] = field(default_factory=list)
    emoji_count: int = 0
    emoji_samples: list[dict[str, Any]] = field(default_factory=list)
    overflow_x_px: int = 0
    slop_flag_count: int = 0
    slop_flags: list[dict[str, Any]] = field(default_factory=list)
    ui_state: str = ""
    offline: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "action": self.action,
            "label": self.label,
            "state_name": self.state_name,
            "ui_state": self.ui_state,
            "t_ms": round(self.t_ms, 1),
            "delta_ms": round(self.delta_ms, 1),
            "budget_ms": self.budget_ms,
            "budget_ok": self.budget_ok,
            "cls_total": round(self.cls_total, 5),
            "cls_delta": round(self.cls_delta, 5),
            "status": self.status,
            "detail": redact_urls_in_text(self.detail),
            "screenshot_path": self.screenshot_path,
            "network_requests": self.network_requests,
            "failed_requests": self.failed_requests,
            "console_errors": self.console_errors,
            "emoji_count": self.emoji_count,
            "emoji_samples": self.emoji_samples,
            "overflow_x_px": self.overflow_x_px,
            "slop_flag_count": self.slop_flag_count,
            "slop_flags": self.slop_flags,
            "offline": self.offline,
        }


@dataclass
class SystemOneFlowResult:
    """Result from multi-frame /v1/systemone temporal UX evaluation."""

    verdict: str  # "PASS" | "ABSTAIN" | "FAIL" | "SKIP"
    elapsed_ms: float
    frames_sent: int = 0
    scores: dict[str, float] = field(default_factory=dict)
    mean_noul: float = 0.0
    primary_flow_friction: str = "none"
    friction_probabilities: dict[str, float] = field(default_factory=dict)
    findings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "elapsed_ms": round(self.elapsed_ms, 1),
            "frames_sent": self.frames_sent,
            "scores": self.scores,
            "mean_noul": round(self.mean_noul, 4),
            "primary_flow_friction": self.primary_flow_friction,
            "friction_probabilities": self.friction_probabilities,
            "findings": self.findings,
        }


@dataclass
class FlowReport:
    """Complete execution report for a UX flow run."""

    name: str
    description: str
    target_url: str
    viewport: tuple[int, int]
    viewport_name: str
    overall_verdict: str
    deterministic_verdict: str
    total_duration_ms: float
    cls_total: float
    max_cls: float
    steps: list[FlowStepResult]
    console_errors: list[dict[str, Any]] = field(default_factory=list)
    failed_requests: list[dict[str, Any]] = field(default_factory=list)
    emoji_count: int = 0
    emoji_samples: list[dict[str, Any]] = field(default_factory=list)
    overflow_x_px: int = 0
    slop_flag_count: int = 0
    slop_flags: list[dict[str, Any]] = field(default_factory=list)
    state_coverage: dict[str, Any] | None = None
    findings: list[str] = field(default_factory=list)
    systemone: SystemOneFlowResult | None = None

    def to_dict(self) -> dict[str, Any]:
        out = {
            "name": self.name,
            "description": self.description,
            "target_url": redact_url(self.target_url),
            "viewport": f"{self.viewport[0]}x{self.viewport[1]}",
            "viewport_name": self.viewport_name,
            "overall_verdict": self.overall_verdict,
            "overall_pass": self.overall_verdict == "PASS",
            "deterministic_verdict": self.deterministic_verdict,
            "total_duration_ms": round(self.total_duration_ms, 1),
            "cls_total": round(self.cls_total, 5),
            "max_cls": self.max_cls,
            "console_error_count": len(self.console_errors),
            "failed_request_count": len(self.failed_requests),
            "emoji_count": self.emoji_count,
            "emoji_samples": self.emoji_samples,
            "overflow_x_px": self.overflow_x_px,
            "slop_flag_count": self.slop_flag_count,
            "slop_flags": self.slop_flags,
            "console_errors": self.console_errors,
            "failed_requests": self.failed_requests,
            "findings": self.findings,
            "systemone": self.systemone.to_dict() if self.systemone else None,
            "steps": [s.to_dict() for s in self.steps],
        }
        if self.state_coverage and self.state_coverage.get("required"):
            out["state_coverage"] = self.state_coverage
        return out


def evaluate_step_budget(
    delta_ms: float,
    budget_ms: float | None,
    cls_delta: float = 0.0,
    max_cls_delta: float | None = None,
    action_error: str | None = None,
) -> tuple[str, bool, list[str]]:
    """Evaluate a single step's latency/CLS budget and return (status, budget_ok, notes)."""
    notes: list[str] = []
    budget_ok = True
    failed = False

    if action_error:
        failed = True
        notes.append(redact_urls_in_text(action_error))

    if budget_ms is not None and budget_ms > 0 and delta_ms > budget_ms:
        budget_ok = False
        failed = True
        notes.append(f"latency {delta_ms:.1f}ms exceeded budget {budget_ms:.0f}ms")

    if max_cls_delta is not None and max_cls_delta >= 0 and cls_delta > max_cls_delta:
        budget_ok = False
        failed = True
        notes.append(f"CLS delta {cls_delta:.4f} exceeded budget {max_cls_delta:.4f}")

    return ("FAIL" if failed else "PASS"), budget_ok, notes


def evaluate_flow_budgets(
    steps: list[FlowStepResult],
    cls_total: float,
    max_cls: float,
    console_errors: list[dict[str, Any]],
    max_console_errors: int,
    failed_requests: list[dict[str, Any]],
    max_failed_requests: int,
    max_emojis: int = 0,
    allow_emojis: bool = False,
    max_overflow_px: int = 0,
    check_overflow: bool = True,
    max_slop_flags: int = 0,
    check_slop: bool = True,
    required_states: tuple[str, ...] = (),
) -> tuple[str, list[str]]:
    """Evaluate deterministic flow-level budgets across steps, CLS, console, network, emojis, overflow, slop, and 5-state coverage."""
    findings: list[str] = []
    for s in steps:
        if s.status != "PASS":
            reason = f": {s.detail}" if s.detail else ""
            findings.append(f"Step {s.index} ({s.label}) FAILED{reason}")
    if cls_total > max_cls:
        findings.append(f"Total CLS {cls_total:.4f} exceeded budget {max_cls:.4f}")
    if len(console_errors) > max_console_errors:
        findings.append(f"{len(console_errors)} console error(s) exceeded limit {max_console_errors}")
    if len(failed_requests) > max_failed_requests:
        findings.append(f"{len(failed_requests)} failed HTTP request(s) exceeded limit {max_failed_requests}")
    if not allow_emojis:
        peak_emojis = max((s.emoji_count for s in steps), default=0)
        if peak_emojis > max_emojis:
            offending = [s for s in steps if s.emoji_count > max_emojis]
            sample_parts = [
                f"{item.get('codepoints', '?')}@{item.get('source', '?')}({item.get('el', '?')})"
                for item in (offending[0].emoji_samples[:3] if offending else [])
            ]
            detail = f" ({', '.join(sample_parts)})" if sample_parts else ""
            findings.append(
                f"{peak_emojis} emoji(s) rendered in user-facing UI exceeded limit {max_emojis}{detail}"
            )
    if check_overflow:
        peak_ovf = max((s.overflow_x_px for s in steps), default=0)
        if peak_ovf > max_overflow_px:
            findings.append(f"Horizontal overflow +{peak_ovf}px exceeded budget {max_overflow_px}px")
    if check_slop:
        peak_slop = max((s.slop_flag_count for s in steps), default=0)
        if peak_slop > max_slop_flags:
            offending = [s for s in steps if s.slop_flag_count > max_slop_flags]
            sample_parts = [
                f"{item.get('kind', 'slop')}@{item.get('el', '?')}"
                for item in (offending[0].slop_flags[:3] if offending else [])
                if isinstance(item, dict)
            ]
            detail = f" ({', '.join(sample_parts)})" if sample_parts else ""
            findings.append(
                f"[UI-T1-SLOP] {peak_slop} generic-AI-slop pattern(s) flagged exceeded limit {max_slop_flags}{detail}"
            )
    if required_states:
        cov = evaluate_flow_state_coverage(steps, required_states)
        findings.extend(list(cov.get("findings") or []))
    return ("FAIL" if findings else "PASS"), findings


def select_keyframes(steps: list[FlowStepResult], max_frames: int = 6) -> list[FlowStepResult]:
    """Select up to max_frames representative keyframes (preserving start, end, and FAIL frames)."""
    with_shots = [s for s in steps if s.screenshot_path and Path(s.screenshot_path).is_file()]
    if len(with_shots) <= max_frames or max_frames <= 0:
        return with_shots[: max(0, max_frames)]
    if max_frames == 1:
        return [with_shots[-1]]

    chosen_idx: set[int] = {0, len(with_shots) - 1}
    for i, s in enumerate(with_shots):
        if s.status == "FAIL" and len(chosen_idx) < max_frames:
            chosen_idx.add(i)

    # Fill remaining slots evenly across the timeline
    remaining = max_frames - len(chosen_idx)
    if remaining > 0:
        step_span = (len(with_shots) - 1) / (max_frames - 1)
        for k in range(1, max_frames - 1):
            if len(chosen_idx) >= max_frames:
                break
            cand = round(k * step_span)
            if cand not in chosen_idx:
                chosen_idx.add(cand)
        for i in range(len(with_shots)):
            if len(chosen_idx) >= max_frames:
                break
            chosen_idx.add(i)

    return [with_shots[i] for i in sorted(chosen_idx)[:max_frames]]


def _encode_keyframe_data_uri(path: Path, max_dim: int) -> str:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        if max_dim > 0 and max(rgb.size) > max_dim:
            rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="PNG", compress_level=1)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def evaluate_flow_systemone(
    report: FlowReport,
    cfg: GateConfig,
    max_frames: int = 6,
    max_frame_dim: int | None = None,
) -> SystemOneFlowResult:
    """Score a multi-step UX flow using up to 6 keyframes against /v1/systemone."""
    if not cfg.systemone_url:
        return SystemOneFlowResult(verdict="SKIP", elapsed_ms=0.0, findings=["UI_GATE_SYSTEMONE_URL unset"])

    keyframes = select_keyframes(report.steps, max_frames=max_frames)
    if not keyframes:
        return SystemOneFlowResult(verdict="SKIP", elapsed_ms=0.0, findings=["No keyframe PNGs available for System-One"])

    frame_dim = max_frame_dim if max_frame_dim is not None else int(os.environ.get("UI_GATE_FLOW_MAX_FRAME_DIM", "640"))
    media_items: list[dict[str, str]] = []
    keyframe_meta: list[dict[str, Any]] = []
    for idx, step in enumerate(keyframes, start=1):
        assert step.screenshot_path is not None
        media_items.append({
            "type": "image",
            "data": _encode_keyframe_data_uri(Path(step.screenshot_path), max_dim=frame_dim),
        })
        keyframe_meta.append({
            "frame": idx,
            "step": step.index,
            "action": step.action,
            "label": step.label,
            "state_name": step.state_name,
            "t_ms": round(step.t_ms, 1),
            "delta_ms": round(step.delta_ms, 1),
            "cls_delta": round(step.cls_delta, 4),
            "status": step.status,
            "image": f"<image:{idx}>",
        })

    payload = {
        "state": {
            "role": "Senior UX Flow & Interaction Timing Auditor",
            "flow_name": report.name,
            "viewport": f"{report.viewport[0]}x{report.viewport[1]}",
            "total_duration_ms": round(report.total_duration_ms, 1),
            "cls_total": round(report.cls_total, 4),
            "console_errors": len(report.console_errors),
            "failed_requests": len(report.failed_requests),
            "steps_summary": [
                {
                    "step": s.index,
                    "action": s.action,
                    "label": s.label,
                    "state_name": s.state_name,
                    "t_ms": round(s.t_ms, 1),
                    "delta_ms": round(s.delta_ms, 1),
                    "budget_ms": s.budget_ms,
                    "cls_delta": round(s.cls_delta, 4),
                    "status": s.status,
                }
                for s in report.steps
            ],
            "keyframes": keyframe_meta,
        },
        "media": media_items,
        "questions": FLOW_SYSTEMONE_QUESTIONS,
    }

    headers = {"Content-Type": "application/json"}
    if cfg.systemone_api_key:
        headers["Authorization"] = f"Bearer {cfg.systemone_api_key}"

    req = urllib.request.Request(
        f"{cfg.systemone_url.rstrip('/')}/v1/systemone",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=cfg.systemone_timeout_s) as resp:
            if getattr(resp, "status", 200) >= 400:
                return SystemOneFlowResult(
                    verdict="SKIP",
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    frames_sent=len(media_items),
                    findings=[f"System-One returned HTTP {resp.status}"],
                )
            body = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return SystemOneFlowResult(
            verdict="SKIP",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            frames_sent=len(media_items),
            findings=[f"System-One flow evaluation skipped: {exc}"],
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    answers = body.get("answers")
    if not isinstance(answers, dict) or not answers:
        return SystemOneFlowResult(
            verdict="SKIP",
            elapsed_ms=elapsed_ms,
            frames_sent=len(media_items),
            findings=["System-One response missing 'answers' payload"],
        )

    scores = {
        k: round(float(answers[k]["noul"]), 4)
        for k in FLOW_NOUL_KEYS
        if k in answers and isinstance(answers[k], dict) and "noul" in answers[k]
    }
    mean_noul = round(statistics.mean(scores.values()), 4) if scores else 0.0
    flow_completed = scores.get("flow_completed", mean_noul)

    friction_ans = answers.get("primary_flow_friction") or {}
    raw_probs = friction_ans.get("probabilities") or {}
    friction_probs = {str(k): round(float(v), 4) for k, v in raw_probs.items()} if isinstance(raw_probs, dict) else {}
    primary_friction = str(
        friction_ans.get("choice")
        or (max(friction_probs, key=friction_probs.get) if friction_probs else "none")
    )

    verdict = classify_verdict(
        mean_noul=mean_noul,
        ship_ready=flow_completed,
        top_defect=primary_friction,
        pass_mean=cfg.pass_mean_noul,
        pass_ship=cfg.pass_ship_noul,
        fail_mean=cfg.fail_mean_noul,
    )

    findings: list[str] = []
    if primary_friction != "none":
        findings.append(f"System-One flagged primary flow friction: '{primary_friction}'")
    if verdict == "ABSTAIN":
        findings.append(
            f"System-One borderline temporal confidence (mean_noul={mean_noul:.3f}, flow_completed={flow_completed:.3f})"
        )

    return SystemOneFlowResult(
        verdict=verdict,
        elapsed_ms=elapsed_ms,
        frames_sent=len(media_items),
        scores=scores,
        mean_noul=mean_noul,
        primary_flow_friction=primary_friction,
        friction_probabilities=friction_probs,
        findings=findings,
    )


def _parse_key_chord(key_spec: str) -> tuple[int, str, str, int, str]:
    """Parse 'Escape' or 'Control+a' -> (modifiers, key, code, vk, text)."""
    parts = [p.strip() for p in key_spec.split("+") if p.strip()]
    modifiers = 0
    for mod in parts[:-1]:
        modifiers |= _MODIFIER_FLAGS.get(mod.lower(), 0)
    main_key = parts[-1] if parts else key_spec

    if main_key in _KEY_SPECS:
        code, vk, txt = _KEY_SPECS[main_key]
        return modifiers, main_key, code, vk, txt

    if len(main_key) == 1:
        ch = main_key
        vk = ord(ch.upper())
        code = f"Key{ch.upper()}" if ch.isalpha() else (f"Digit{ch}" if ch.isdigit() else "")
        txt = "" if (modifiers & (2 | 4)) else ch
        return modifiers, ch, code, vk, txt

    return modifiers, main_key, main_key, 0, ""


async def _run_flow_async(
    spec: FlowSpec,
    cfg: GateConfig,
    out_dir: Path,
    url_override: str | None = None,
    viewport_override: str | None = None,
) -> FlowReport:
    import websockets

    out_dir.mkdir(parents=True, exist_ok=True)
    vp_name = (viewport_override or spec.viewport or "desktop").strip()
    vw, vh, is_mobile = resolve_viewport(vp_name)

    # Determine initial target URL for metadata (redacted!)
    raw_first_url = url_override or spec.url
    if not raw_first_url:
        for st in spec.steps:
            if st.action == "goto" and st.url:
                raw_first_url = st.url
                break
    redacted_target_url = redact_url(raw_first_url)

    port = _free_port()
    user_data_dir = tempfile.mkdtemp(prefix="ui-gate-chromium-")
    proc: subprocess.Popen[bytes] | None = None
    try:
        proc = subprocess.Popen(
            [
                cfg.chromium_bin,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-extensions",
                "--disable-background-networking",
                f"--user-data-dir={user_data_dir}",
                f"--remote-debugging-port={port}",
                f"--window-size={vw},{vh}",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        ws_url = None
        for _ in range(160):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=1) as r:
                    for t in json.loads(r.read()):
                        if t.get("type") == "page":
                            ws_url = t["webSocketDebuggerUrl"]
                            break
                if ws_url:
                    break
            except Exception:
                await asyncio.sleep(0.15)
        if not ws_url:
            raise RuntimeError(f"Chromium CDP failed to start (binary={cfg.chromium_bin})")

        cid = 0
        all_console_errors: list[dict[str, Any]] = []
        all_failed_requests: list[dict[str, Any]] = []
        request_meta: dict[str, dict[str, Any]] = {}
        current_step_idx = 0
        is_offline = False
        step_req_count = 0
        step_console_errors: list[dict[str, Any]] = []
        step_failed_requests: list[dict[str, Any]] = []
        load_event_fired = False

        async with websockets.connect(ws_url, max_size=50 * 1024 * 1024) as ws:
            def handle_event(msg: dict[str, Any]) -> None:
                nonlocal step_req_count, load_event_fired
                method = msg.get("method")
                params = msg.get("params") or {}
                if method == "Page.loadEventFired":
                    load_event_fired = True
                elif method == "Runtime.consoleAPICalled":
                    if params.get("type") == "error":
                        args = params.get("args") or []
                        parts = [
                            str(a.get("value") if a.get("value") is not None else a.get("description", ""))
                            for a in args
                        ]
                        entry = {
                            "step": current_step_idx,
                            "source": "console",
                            "message": redact_urls_in_text(" ".join(p for p in parts if p))[:400],
                            "offline": is_offline,
                        }
                        all_console_errors.append(entry)
                        step_console_errors.append(entry)
                elif method == "Runtime.exceptionThrown":
                    details = params.get("exceptionDetails") or {}
                    exc_obj = details.get("exception") or {}
                    text = exc_obj.get("description") or details.get("text") or "Uncaught exception"
                    entry = {
                        "step": current_step_idx,
                        "source": "exception",
                        "message": redact_urls_in_text(str(text))[:400],
                        "offline": is_offline,
                    }
                    all_console_errors.append(entry)
                    step_console_errors.append(entry)
                elif method == "Log.entryAdded":
                    log_entry = params.get("entry") or {}
                    if log_entry.get("level") == "error":
                        entry = {
                            "step": current_step_idx,
                            "source": str(log_entry.get("source", "log")),
                            "message": redact_urls_in_text(str(log_entry.get("text", "")))[:400],
                            "url": redact_url(str(log_entry.get("url", ""))),
                            "offline": is_offline,
                        }
                        all_console_errors.append(entry)
                        step_console_errors.append(entry)
                elif method == "Network.requestWillBeSent":
                    req_id = str(params.get("requestId", ""))
                    req_obj = params.get("request") or {}
                    req_url = redact_url(str(req_obj.get("url", "")))
                    if req_url.startswith(("http://", "https://")):
                        step_req_count += 1
                    request_meta[req_id] = {
                        "url": req_url,
                        "method": str(req_obj.get("method", "GET")),
                    }
                elif method == "Network.responseReceived":
                    req_id = str(params.get("requestId", ""))
                    resp = params.get("response") or {}
                    status = int(resp.get("status", 0))
                    if status >= 400:
                        meta = request_meta.get(req_id, {})
                        url = redact_url(str(resp.get("url", meta.get("url", ""))))
                        entry = {
                            "step": current_step_idx,
                            "status": status,
                            "method": meta.get("method", "GET"),
                            "url": url,
                            "offline": is_offline,
                        }
                        all_failed_requests.append(entry)
                        step_failed_requests.append(entry)
                elif method == "Network.loadingFailed":
                    if params.get("canceled"):
                        return
                    req_id = str(params.get("requestId", ""))
                    meta = request_meta.get(req_id, {})
                    req_url = meta.get("url", "")
                    if not req_url.startswith(("http://", "https://")):
                        return
                    entry = {
                        "step": current_step_idx,
                        "status": 0,
                        "method": meta.get("method", "GET"),
                        "url": req_url,
                        "error": redact_urls_in_text(str(params.get("errorText", "loadingFailed"))),
                        "offline": is_offline,
                    }
                    all_failed_requests.append(entry)
                    step_failed_requests.append(entry)

            async def send(method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
                nonlocal cid
                cid += 1
                my_id = cid
                await ws.send(json.dumps({"id": my_id, "method": method, "params": params or {}}))
                while True:
                    msg = json.loads(await ws.recv())
                    if msg.get("id") == my_id:
                        if "error" in msg:
                            raise RuntimeError(f"CDP {method} error: {msg['error']}")
                        return msg.get("result", {})
                    if "method" in msg:
                        handle_event(msg)

            async def drain(duration_s: float) -> None:
                deadline = time.perf_counter() + max(0.0, duration_s)
                while time.perf_counter() < deadline:
                    rem = max(0.01, min(0.08, deadline - time.perf_counter()))
                    try:
                        msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=rem))
                        if "method" in msg:
                            handle_event(msg)
                    except asyncio.TimeoutError:
                        pass

            async def eval_js(expr: str, await_promise: bool = False) -> Any:
                res = await send(
                    "Runtime.evaluate",
                    {
                        "expression": expr,
                        "returnByValue": True,
                        "awaitPromise": await_promise,
                    },
                )
                if "exceptionDetails" in res:
                    exc = res["exceptionDetails"]
                    desc = (exc.get("exception") or {}).get("description") or exc.get("text") or "JS evaluation error"
                    raise RuntimeError(redact_urls_in_text(str(desc)))
                return (res.get("result") or {}).get("value")

            async def wait_paint() -> None:
                await eval_js(
                    "new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r(true))))",
                    await_promise=True,
                )

            async def read_cls() -> float:
                try:
                    val = await eval_js("Number(window.__uiGateCls || 0)")
                    return float(val or 0.0)
                except Exception:
                    return 0.0

            await send("Page.enable")
            await send("Runtime.enable")
            await send("Network.enable")
            await send("Log.enable")
            await send("Network.setCacheDisabled", {"cacheDisabled": True})
            await send("Page.addScriptToEvaluateOnNewDocument", {"source": _CLS_OBSERVER_JS})
            if cfg.auth_header and cfg.auth_token:
                await send("Network.setExtraHTTPHeaders", {"headers": {cfg.auth_header: cfg.auth_token}})

            dpr = 2 if is_mobile else 1
            await send(
                "Emulation.setDeviceMetricsOverride",
                {"width": vw, "height": vh, "deviceScaleFactor": dpr, "mobile": is_mobile},
            )

            flow_t0 = time.perf_counter()
            step_results: list[FlowStepResult] = []
            last_state = "Start"
            goto_seen = False

            for idx, step in enumerate(spec.steps, start=1):
                current_step_idx = idx
                step_req_count = 0
                step_console_errors = []
                step_failed_requests = []
                cls_before = await read_cls()
                state_name = step.state_name or (step.label if step.should_capture else last_state)
                action_error: str | None = None
                extra_detail = ""

                step_t0 = time.perf_counter()
                try:
                    if step.action == "goto":
                        raw_url = (url_override if (url_override and not goto_seen) else None) or step.url or url_override or spec.url
                        goto_seen = True
                        if not raw_url:
                            raise RuntimeError("goto step has no URL and no --url override")
                        nav_url = _apply_auth_query(raw_url, cfg.auth_query_param, cfg.auth_token)
                        load_event_fired = False
                        await send("Page.navigate", {"url": nav_url})
                        timeout_s = max(1.0, (step.timeout_ms or 15000) / 1000.0)
                        deadline = time.perf_counter() + timeout_s
                        while not load_event_fired and time.perf_counter() < deadline:
                            await drain(0.05)
                        settle_ms = step.ms if step.ms is not None else 400
                        if settle_ms > 0:
                            await drain(settle_ms / 1000.0)
                        await eval_js(_CLS_OBSERVER_JS)
                        extra_detail = f"navigated to {redact_url(raw_url)}"

                    elif step.action == "click":
                        sel_js = json.dumps(step.selector)
                        loc = await eval_js(
                            f"""(() => {{
                                const el = document.querySelector({sel_js});
                                if (!el) return {{found: false}};
                                el.scrollIntoView({{block: 'center', inline: 'center', behavior: 'instant'}});
                                const r = el.getBoundingClientRect();
                                const st = getComputedStyle(el);
                                const visible = r.width > 0 && r.height > 0 && st.visibility !== 'hidden' && st.display !== 'none';
                                return {{
                                    found: true,
                                    visible,
                                    x: r.left + r.width / 2,
                                    y: r.top + r.height / 2
                                }};
                            }})()"""
                        )
                        if not loc or not loc.get("found"):
                            raise RuntimeError(f"Element not found for click: {step.selector}")
                        # Measure click-to-paint latency cleanly from input dispatch
                        step_t0 = time.perf_counter()
                        if loc.get("visible"):
                            cx, cy = float(loc["x"]), float(loc["y"])
                            await send(
                                "Input.dispatchMouseEvent",
                                {"type": "mousePressed", "x": cx, "y": cy, "button": "left", "clickCount": 1},
                            )
                            await send(
                                "Input.dispatchMouseEvent",
                                {"type": "mouseReleased", "x": cx, "y": cy, "button": "left", "clickCount": 1},
                            )
                        else:
                            await eval_js(f"document.querySelector({sel_js}).click()")
                        await wait_paint()

                    elif step.action == "type":
                        sel_js = json.dumps(step.selector)
                        focused = await eval_js(
                            f"""(() => {{
                                const el = document.querySelector({sel_js});
                                if (!el) return false;
                                el.scrollIntoView({{block: 'center', inline: 'center', behavior: 'instant'}});
                                el.focus();
                                if ({'true' if (step.clear or step.text == '') else 'false'}) {{
                                    if ('value' in el) {{
                                        el.value = '';
                                    }} else if (el.isContentEditable) {{
                                        el.textContent = '';
                                    }}
                                    el.dispatchEvent(new Event('input', {{bubbles: true}}));
                                    el.dispatchEvent(new Event('change', {{bubbles: true}}));
                                }}
                                return true;
                            }})()"""
                        )
                        if not focused:
                            raise RuntimeError(f"Element not found for type: {step.selector}")
                        if step.text:
                            await send("Input.insertText", {"text": step.text})
                        await wait_paint()

                    elif step.action == "press":
                        if step.selector:
                            sel_js = json.dumps(step.selector)
                            await eval_js(f"document.querySelector({sel_js})?.focus()")
                        modifiers, key_val, code, vk, txt = _parse_key_chord(step.key)
                        down_params: dict[str, Any] = {
                            "type": "rawKeyDown",
                            "modifiers": modifiers,
                            "key": key_val,
                            "code": code,
                            "windowsVirtualKeyCode": vk,
                            "nativeVirtualKeyCode": vk,
                        }
                        if txt:
                            down_params["text"] = txt
                            down_params["unmodifiedText"] = txt
                        await send("Input.dispatchKeyEvent", down_params)
                        if txt and key_val in ("Enter", "Space", "Tab"):
                            await send("Input.dispatchKeyEvent", {"type": "char", "modifiers": modifiers, "text": txt})
                        await send(
                            "Input.dispatchKeyEvent",
                            {
                                "type": "keyUp",
                                "modifiers": modifiers,
                                "key": key_val,
                                "code": code,
                                "windowsVirtualKeyCode": vk,
                                "nativeVirtualKeyCode": vk,
                            },
                        )
                        await wait_paint()

                    elif step.action == "wait_for":
                        deadline = time.perf_counter() + max(0.05, step.timeout_ms / 1000.0)
                        matched = False
                        while time.perf_counter() < deadline:
                            if step.selector:
                                sel_js = json.dumps(step.selector)
                                check_vis = "true" if step.visible else "false"
                                ok = await eval_js(
                                    f"""(() => {{
                                        const el = document.querySelector({sel_js});
                                        if (!el) return false;
                                        if (!{check_vis}) return true;
                                        const r = el.getBoundingClientRect();
                                        const st = getComputedStyle(el);
                                        return r.width > 0 && r.height > 0 && st.display !== 'none' && st.visibility !== 'hidden';
                                    }})()"""
                                )
                            else:
                                ok = await eval_js(f"Boolean({step.expr})", await_promise=True)
                            if ok:
                                matched = True
                                break
                            await drain(0.04)
                        if not matched:
                            target = step.selector or step.expr
                            raise RuntimeError(f"Timed out after {step.timeout_ms}ms waiting for {target}")

                    elif step.action == "sleep":
                        await drain((step.ms if step.ms is not None else 250) / 1000.0)

                    elif step.action == "assert_dom":
                        ok = await eval_js(f"Boolean({step.expr})", await_promise=True)
                        if not ok:
                            raise RuntimeError(f"DOM assertion failed: {step.expr}")

                    elif step.action == "set_offline":
                        is_offline = bool(step.offline)
                        await send(
                            "Network.emulateNetworkConditions",
                            {
                                "offline": is_offline,
                                "latency": 0,
                                "downloadThroughput": -1,
                                "uploadThroughput": -1,
                            },
                        )
                        await drain(0.12)
                        extra_detail = "offline=true" if is_offline else "offline=false"

                    elif step.action == "screenshot":
                        await drain(0.05)

                except Exception as exc:
                    action_error = str(exc)

                step_delta_ms = (time.perf_counter() - step_t0) * 1000.0
                t_ms = (time.perf_counter() - flow_t0) * 1000.0

                # Brief drain so any layout-shift entries triggered by the step flush into PerformanceObserver
                await drain(0.04)
                cls_after = await read_cls()
                cls_delta = max(0.0, cls_after - cls_before)

                status, budget_ok, notes = evaluate_step_budget(
                    delta_ms=step_delta_ms,
                    budget_ms=step.budget_ms,
                    cls_delta=cls_delta,
                    max_cls_delta=step.max_cls_delta,
                    action_error=action_error,
                )

                screenshot_path: str | None = None
                step_emoji_count = 0
                step_emoji_samples: list[dict[str, Any]] = []
                step_overflow_x_px = 0
                step_slop_count = 0
                step_slop_flags: list[dict[str, Any]] = []
                resolved_ui_state = (
                    normalize_ui_state(step.ui_state)
                    or step.ui_state.strip().lower()
                    or normalize_ui_state(state_name)
                    or normalize_ui_state(step.label)
                    or ""
                )
                if step.should_capture:
                    try:
                        emoji_res = await eval_js(build_emoji_probe_js(cfg.emoji_ignore_selector))
                        if isinstance(emoji_res, dict):
                            step_emoji_count = int(emoji_res.get("emojiCount") or 0)
                            step_emoji_samples = list(emoji_res.get("emojiSample") or [])
                            if not cfg.allow_emojis and step_emoji_count > spec.max_emojis:
                                status = "FAIL"
                                budget_ok = False
                                preview = ", ".join(
                                    f"{item.get('codepoints', '?')}@{item.get('source', '?')}"
                                    for item in step_emoji_samples[:3]
                                )
                                notes.append(f"{step_emoji_count} UI emoji(s) detected ({preview})")
                    except Exception:
                        pass
                    if spec.check_overflow:
                        try:
                            ovf_val = await eval_js(
                                f"""(() => {{
                                    const vpMeta = (document.querySelector('meta[name="viewport" i]')?.getAttribute('content') || '').toLowerCase();
                                    const rawVw = window.innerWidth;
                                    const vw = vpMeta.includes('width=device-width') ? Math.min(rawVw, {int(vw)}) : rawVw;
                                    return Math.max(0, document.documentElement.scrollWidth - vw, rawVw - vw);
                                }})()"""
                            )
                            step_overflow_x_px = int(ovf_val or 0)
                            if step_overflow_x_px > spec.max_overflow_px:
                                status = "FAIL"
                                budget_ok = False
                                notes.append(
                                    f"horizontal overflow +{step_overflow_x_px}px exceeded budget {spec.max_overflow_px}px"
                                )
                        except Exception:
                            pass
                    if spec.check_slop and cfg.slop_check:
                        try:
                            ignore_parts = [p for p in (cfg.slop_ignore_selector, cfg.emoji_ignore_selector) if p]
                            slop_res = await eval_js(
                                build_slop_probe_js(
                                    ", ".join(ignore_parts),
                                    max_gradient_text=cfg.max_gradient_text,
                                    max_neon_glows=cfg.max_neon_glows,
                                    max_glass_surfaces=cfg.max_glass_surfaces,
                                    max_nested_boxes=cfg.max_nested_boxes,
                                    max_badge_cluster=cfg.max_badge_cluster,
                                    max_font_families=cfg.max_font_families,
                                    max_non_composited_animations=cfg.max_non_composited_animations,
                                )
                            )
                            if isinstance(slop_res, dict):
                                step_slop_count = int(slop_res.get("slopFlagCount") or 0)
                                step_slop_flags = list(slop_res.get("slopFlags") or [])
                                if step_slop_count > spec.max_slop_flags:
                                    status = "FAIL"
                                    budget_ok = False
                                    preview = ", ".join(
                                        f"{item.get('kind', 'slop')}@{item.get('el', '?')}"
                                        for item in step_slop_flags[:3]
                                        if isinstance(item, dict)
                                    )
                                    notes.append(f"[UI-T1-SLOP] {step_slop_count} slop pattern(s) ({preview})")
                        except Exception:
                            pass
                    try:
                        shot = await send("Page.captureScreenshot", {"format": "png"})
                        fname = f"step_{idx:02d}_{_slugify(state_name or step.label)}.png"
                        sp = out_dir / fname
                        sp.write_bytes(base64.b64decode(shot["data"]))
                        screenshot_path = str(sp)
                    except Exception as shot_exc:
                        notes.append(f"screenshot failed: {shot_exc}")

                detail = "; ".join(notes) if notes else extra_detail
                step_results.append(
                    FlowStepResult(
                        index=idx,
                        action=step.action,
                        label=step.label,
                        state_name=state_name,
                        t_ms=t_ms,
                        delta_ms=step_delta_ms,
                        budget_ms=step.budget_ms,
                        budget_ok=budget_ok,
                        cls_total=cls_after,
                        cls_delta=cls_delta,
                        status=status,
                        detail=redact_urls_in_text(detail),
                        screenshot_path=screenshot_path,
                        network_requests=step_req_count,
                        failed_requests=list(step_failed_requests),
                        console_errors=list(step_console_errors),
                        emoji_count=step_emoji_count,
                        emoji_samples=step_emoji_samples,
                        overflow_x_px=step_overflow_x_px,
                        slop_flag_count=step_slop_count,
                        slop_flags=step_slop_flags,
                        ui_state=resolved_ui_state,
                        offline=is_offline,
                    )
                )
                last_state = state_name

            total_duration_ms = (time.perf_counter() - flow_t0) * 1000.0
            cls_total = await read_cls()
            req_states = spec.required_states or parse_required_states(
                cfg.required_states,
                require_five_states=cfg.require_five_states,
            )
            flow_cov = evaluate_flow_state_coverage(step_results, req_states) if req_states else None
            det_verdict, findings = evaluate_flow_budgets(
                steps=step_results,
                cls_total=cls_total,
                max_cls=spec.max_cls,
                console_errors=all_console_errors,
                max_console_errors=spec.max_console_errors,
                failed_requests=all_failed_requests,
                max_failed_requests=spec.max_failed_requests,
                max_emojis=spec.max_emojis,
                allow_emojis=cfg.allow_emojis,
                max_overflow_px=spec.max_overflow_px,
                check_overflow=spec.check_overflow,
                max_slop_flags=spec.max_slop_flags,
                check_slop=spec.check_slop and cfg.slop_check,
                required_states=req_states,
            )

            peak_emoji_count = max((s.emoji_count for s in step_results), default=0)
            peak_overflow_x = max((s.overflow_x_px for s in step_results), default=0)
            peak_slop_count = max((s.slop_flag_count for s in step_results), default=0)
            all_emoji_samples: list[dict[str, Any]] = []
            all_slop_flags: list[dict[str, Any]] = []
            for s in step_results:
                for item in s.emoji_samples:
                    if len(all_emoji_samples) < 8:
                        all_emoji_samples.append({"step": s.index, **item})
                for item in s.slop_flags:
                    if len(all_slop_flags) < 12:
                        all_slop_flags.append({"step": s.index, **item})

            return FlowReport(
                name=spec.name,
                description=spec.description,
                target_url=redacted_target_url,
                viewport=(vw, vh),
                viewport_name=vp_name,
                overall_verdict=det_verdict,
                deterministic_verdict=det_verdict,
                total_duration_ms=total_duration_ms,
                cls_total=cls_total,
                max_cls=spec.max_cls,
                steps=step_results,
                console_errors=all_console_errors,
                failed_requests=all_failed_requests,
                emoji_count=peak_emoji_count,
                emoji_samples=all_emoji_samples,
                overflow_x_px=peak_overflow_x,
                slop_flag_count=peak_slop_count,
                slop_flags=all_slop_flags,
                state_coverage=flow_cov,
                findings=findings,
            )
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except Exception:
                proc.kill()
                try:
                    proc.wait(timeout=2)
                except Exception:
                    pass
        shutil.rmtree(user_data_dir, ignore_errors=True)


def run_flow(
    spec: FlowSpec,
    cfg: GateConfig,
    out_dir: Path,
    url_override: str | None = None,
    viewport_override: str | None = None,
    use_systemone: bool = True,
) -> FlowReport:
    """Execute a declarative UX flow in headless Chromium and optionally score via /v1/systemone."""
    report = asyncio.run(
        _run_flow_async(
            spec=spec,
            cfg=cfg,
            out_dir=out_dir,
            url_override=url_override,
            viewport_override=viewport_override,
        )
    )

    if use_systemone:
        s1 = evaluate_flow_systemone(report, cfg)
        report.systemone = s1
        report.findings.extend(s1.findings)
        report.overall_verdict = aggregate_verdict([report.deterministic_verdict, s1.verdict])
    else:
        report.systemone = SystemOneFlowResult(verdict="SKIP", elapsed_ms=0.0, findings=["Disabled via --no-systemone"])

    return report
