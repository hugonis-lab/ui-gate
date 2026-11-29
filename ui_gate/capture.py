"""Headless Chromium CDP multi-viewport capture with optional CSS override, DOM probing, and interactive state sweeps."""
from __future__ import annotations

import asyncio
import base64
import json
import re
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from .config import GateConfig
from .core import ScreenSample
from .tiers.tier1_dom import build_tier1_dom_probe_js
from .tiers.tier1_guardrails import (
    PERF_INIT_INSTRUMENTATION_JS,
    READ_PERF_METRICS_JS,
    build_slop_probe_js,
    normalize_ui_state,
    parse_required_states,
)
from .tiers.tier1_runtime import (
    RULE_DOM_CHURN,
    RULE_EVENT_IDEMPOTENCY,
    RULE_SCROLL_STABILITY,
    RUNTIME_INIT_INSTRUMENTATION_JS,
    RuntimeChecksConfig,
    build_dom_churn_probe_js,
    build_event_idempotency_probe_js,
    build_scroll_stability_probe_js,
    summarize_runtime_metrics,
)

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

_SENSITIVE_PARAM_EXACT: frozenset[str] = frozenset({
    "token", "key", "apikey", "api_key", "secret", "password", "passwd", "pwd",
    "auth", "authorization", "access_token", "refresh_token", "id_token",
    "session", "session_id", "sid", "sig", "signature", "jwt", "bearer",
    "credential", "credentials", "cookie", "code",
})

_SENSITIVE_PARAM_SUFFIXES: tuple[str, ...] = (
    "_token", "_key", "_secret", "_password", "_passwd", "_auth", "_sig", "_signature", "_jwt",
)

_SENSITIVE_TEXT_RE = re.compile(
    r"([?&#](?:[A-Za-z0-9._-]*(?:token|key|secret|pass(?:wd|word)?|auth|jwt|sig(?:nature)?|bearer|session|cookie)[A-Za-z0-9._-]*)=)([^&#\s\"'<>]+)",
    re.IGNORECASE,
)

VALID_STATE_ACTIONS: frozenset[str] = frozenset({
    "click",
    "hotkey",
    "press",
    "wait_for",
    "sleep",
    "scroll_to",
    "eval",
})


def _is_sensitive_param(name: str) -> bool:
    low = name.strip().lower()
    if low in _SENSITIVE_PARAM_EXACT:
        return True
    return any(low.endswith(sfx) for sfx in _SENSITIVE_PARAM_SUFFIXES)


def redact_url(url: str) -> str:
    """Redact sensitive query/fragment parameters and userinfo credentials from a URL."""
    if not url:
        return url
    try:
        parts = urllib.parse.urlsplit(url)
    except Exception:
        return _SENSITIVE_TEXT_RE.sub(r"\1REDACTED", url)

    netloc = parts.netloc
    if "@" in netloc:
        userinfo, hostport = netloc.rsplit("@", 1)
        if ":" in userinfo:
            user, _ = userinfo.split(":", 1)
            netloc = f"{user}:REDACTED@{hostport}"
        else:
            netloc = f"REDACTED@{hostport}"

    def _redact_kv(raw: str) -> str:
        if not raw or "=" not in raw:
            return raw
        pairs = urllib.parse.parse_qsl(raw, keep_blank_values=True)
        if not pairs:
            return raw
        return urllib.parse.urlencode(
            [(k, "REDACTED" if _is_sensitive_param(k) else v) for k, v in pairs],
            safe=":/",
        )

    query = _redact_kv(parts.query)
    fragment = _redact_kv(parts.fragment) if "=" in parts.fragment else parts.fragment
    return urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, query, fragment))


def parse_key_chord(key_spec: str) -> tuple[int, str, str, int, str]:
    """Parse 'Escape' or 'Control+k' -> (modifiers, key, code, vk, text)."""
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


def _slugify(text: str, fallback: str = "state") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", (text or "").strip().lower()).strip("-")
    return cleaned[:40] or fallback


@dataclass(frozen=True)
class StateAction:
    """One declarative UI interaction step inside a StateSpec."""

    action: str
    selector: str = ""
    key: str = ""
    expr: str = ""
    ms: int = 200
    timeout_ms: int = 2500
    visible: bool = True

    def __post_init__(self) -> None:
        norm = self.action.strip().lower()
        object.__setattr__(self, "action", norm)
        if norm not in VALID_STATE_ACTIONS:
            raise ValueError(f"Unknown state action {norm!r}; valid: {sorted(VALID_STATE_ACTIONS)}")
        if norm in ("click", "scroll_to") and not self.selector:
            raise ValueError(f"State action {norm!r} requires non-empty 'selector'")
        if norm in ("hotkey", "press") and not self.key:
            raise ValueError(f"State action {norm!r} requires non-empty 'key'")
        if norm == "wait_for" and not self.selector and not self.expr:
            raise ValueError("State action 'wait_for' requires 'selector' or 'expr'")
        if norm == "eval" and not self.expr:
            raise ValueError("State action 'eval' requires non-empty 'expr'")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StateAction":
        if not isinstance(data, dict):
            raise ValueError("State action must be a JSON object")
        return cls(
            action=str(data.get("action", "")),
            selector=str(data.get("selector", "")),
            key=str(data.get("key", "")),
            expr=str(data.get("expr", "")),
            ms=int(data.get("ms", 200)),
            timeout_ms=int(data.get("timeout_ms", 2500)),
            visible=bool(data.get("visible", True)),
        )


@dataclass(frozen=True)
class StateSpec:
    """Declarative interactive UI state (modal, drawer, tab, popover, or 5-state view) to capture and audit."""

    name: str
    label: str = ""
    ui_state: str = ""
    actions: tuple[StateAction, ...] = ()
    settle_ms: int = 300
    budget_ms: float | None = None
    max_cls_delta: float | None = None
    close_key: str = ""
    close_click: str = ""
    close_actions: tuple[StateAction, ...] = ()
    optional: bool = False
    viewports: tuple[str, ...] = ()
    runtime_checks: dict[str, Any] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any], index: int = 1) -> "StateSpec":
        if not isinstance(data, dict):
            raise ValueError("State spec must be a JSON object")
        raw_name = str(data.get("name") or data.get("slug") or f"state-{index}").strip()
        name = _slugify(raw_name, fallback=f"state-{index}")
        label = str(data.get("label") or raw_name or name).strip()
        raw_ui_state = str(data.get("ui_state") or data.get("state_kind") or "").strip()
        ui_state = normalize_ui_state(raw_ui_state) or raw_ui_state.lower() or (normalize_ui_state(name) or normalize_ui_state(label) or "")

        actions: list[StateAction] = []
        raw_actions = data.get("actions")
        if isinstance(raw_actions, list):
            for item in raw_actions:
                actions.append(StateAction.from_dict(item))
        else:
            if data.get("click"):
                actions.append(StateAction(action="click", selector=str(data["click"])))
            if data.get("hotkey"):
                actions.append(StateAction(action="hotkey", key=str(data["hotkey"]), selector=str(data.get("focus", ""))))
            if data.get("press"):
                actions.append(StateAction(action="press", key=str(data["press"]), selector=str(data.get("focus", ""))))
            if data.get("scroll_to"):
                actions.append(StateAction(action="scroll_to", selector=str(data["scroll_to"])))
            if data.get("eval"):
                actions.append(StateAction(action="eval", expr=str(data["eval"])))
            if data.get("wait_for") or data.get("wait_for_expr"):
                actions.append(
                    StateAction(
                        action="wait_for",
                        selector=str(data.get("wait_for", "")),
                        expr=str(data.get("wait_for_expr", "")),
                        timeout_ms=int(data.get("wait_timeout_ms", 2500)),
                        visible=bool(data.get("wait_visible", True)),
                    )
                )

        close_actions: list[StateAction] = []
        if isinstance(data.get("close_actions"), list):
            for item in data["close_actions"]:
                close_actions.append(StateAction.from_dict(item))

        vps_raw = data.get("viewports") or []
        vps = tuple(str(v).strip().lower() for v in vps_raw if str(v).strip())
        raw_rt = data.get("runtime_checks")
        rt_dict = dict(raw_rt) if isinstance(raw_rt, dict) else None
        budget_raw = data.get("budget_ms")
        cls_delta_raw = data.get("max_cls_delta")

        return cls(
            name=name,
            label=label,
            ui_state=ui_state,
            actions=tuple(actions),
            settle_ms=int(data.get("settle_ms", 300)),
            budget_ms=float(budget_raw) if budget_raw is not None else None,
            max_cls_delta=float(cls_delta_raw) if cls_delta_raw is not None else None,
            close_key=str(data.get("close_key", "")).strip(),
            close_click=str(data.get("close_click", "")).strip(),
            close_actions=tuple(close_actions),
            optional=bool(data.get("optional", False)),
            viewports=vps,
            runtime_checks=rt_dict,
        )


@dataclass(frozen=True)
class StateSweepConfig:
    """Ordered collection of interactive states to sweep per viewport."""

    states: tuple[StateSpec, ...] = ()
    include_default: bool = True
    default_label: str = "default"
    default_ui_state: str = ""
    require_five_states: bool = False
    required_states: tuple[str, ...] = ()
    runtime_checks: dict[str, Any] | None = None
    default_runtime_checks: dict[str, Any] | None = None

    @classmethod
    def from_obj(cls, data: Any) -> "StateSweepConfig":
        if isinstance(data, list):
            raw_states = data
            include_default = True
            default_label = "default"
            default_ui_state = ""
            require_five_states = False
            required_states: tuple[str, ...] = ()
            rt_dict = None
            default_rt_dict = None
        elif isinstance(data, dict):
            raw_states = data.get("states")
            if not isinstance(raw_states, list):
                raise ValueError("States config object must contain a 'states' list")
            include_default = bool(data.get("include_default", True))
            default_label = str(data.get("default_label", "default")).strip() or "default"
            raw_def_state = str(data.get("default_ui_state") or "").strip()
            default_ui_state = normalize_ui_state(raw_def_state) or raw_def_state.lower() or (normalize_ui_state(default_label) or "")
            require_five_states = bool(data.get("require_five_states", False))
            required_states = parse_required_states(
                data.get("required_states"),
                require_five_states=require_five_states,
            )
            raw_rt = data.get("runtime_checks")
            rt_dict = dict(raw_rt) if isinstance(raw_rt, dict) else None
            raw_def_rt = data.get("default_runtime_checks")
            default_rt_dict = dict(raw_def_rt) if isinstance(raw_def_rt, dict) else None
        else:
            raise ValueError("States config must be a JSON list or an object with a 'states' list")

        specs = tuple(StateSpec.from_dict(item, index=i) for i, item in enumerate(raw_states, start=1))
        return cls(
            states=specs,
            include_default=include_default,
            default_label=default_label,
            default_ui_state=default_ui_state,
            require_five_states=require_five_states,
            required_states=required_states,
            runtime_checks=rt_dict,
            default_runtime_checks=default_rt_dict,
        )


def load_states_file(path: str | Path) -> StateSweepConfig:
    """Load and validate a generic interactive state-sweep JSON configuration."""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    return StateSweepConfig.from_obj(raw)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


DEFAULT_FOLDABLE_TABLET_VIEWPORTS = "374x844,768x720,820x1180,1024x768,1280x800"

VIEWPORT_PRESETS: dict[str, tuple[int, int, bool]] = {
    "mobile": (390, 844, True),
    "fold-cover": (374, 844, True),
    "foldable": (374, 844, True),
    "foldable-folded": (374, 844, True),
    "fold-inner": (768, 720, True),
    "foldable-unfolded": (768, 720, True),
    "tablet": (820, 1180, True),
    "tablet-portrait": (820, 1180, True),
    "tablet-landscape": (1024, 768, False),
    "desktop": (1280, 800, False),
}

VIEWPORT_BUNDLES: dict[str, tuple[str, ...]] = {
    "foldable-tablet": ("fold-cover", "fold-inner", "tablet-portrait", "tablet-landscape", "desktop"),
    "responsive": ("fold-cover", "fold-inner", "tablet-portrait", "tablet-landscape", "desktop"),
}


def parse_viewports(spec: str) -> list[tuple[int, int, bool]]:
    """Parse '390x844,1280x800' or named presets ('fold-cover,fold-inner,tablet,desktop', 'foldable-tablet')."""
    out: list[tuple[int, int, bool]] = []
    seen: set[tuple[int, int, bool]] = set()

    def _add(vp: tuple[int, int, bool]) -> None:
        if vp not in seen:
            seen.add(vp)
            out.append(vp)

    for raw_item in (s.strip() for s in spec.split(",") if s.strip()):
        key = raw_item.lower()
        if key in VIEWPORT_BUNDLES:
            for preset_name in VIEWPORT_BUNDLES[key]:
                _add(VIEWPORT_PRESETS[preset_name])
            continue
        if key in VIEWPORT_PRESETS:
            _add(VIEWPORT_PRESETS[key])
            continue
        w_s, sep, h_s = key.partition("x")
        if not sep:
            valid = sorted((*VIEWPORT_PRESETS.keys(), *VIEWPORT_BUNDLES.keys()))
            raise ValueError(f"Invalid viewport {raw_item!r}; expected WxH or preset ({', '.join(valid)})")
        w, h = int(w_s), int(h_s)
        if w <= 0 or h <= 0:
            raise ValueError(f"Viewport dimensions must be positive: {raw_item!r}")
        _add((w, h, w < 900))
    if not out:
        raise ValueError("At least one viewport is required")
    return out


def _apply_auth_query(url: str, param: str, token: str) -> str:
    if not param or not token:
        return url
    parts = urllib.parse.urlsplit(url)
    qs = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
    qs = [(k, v) for k, v in qs if k != param] + [(param, token)]
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path, urllib.parse.urlencode(qs), parts.fragment))


def _build_probe_for_cfg(cfg: GateConfig, viewport_width: int = 0, viewport_height: int = 0) -> str:
    return build_tier1_dom_probe_js(
        cfg.emoji_ignore_selector,
        min_apca_body_lc=cfg.min_apca_body_lc,
        min_apca_large_lc=cfg.min_apca_large_lc,
        min_modal_apca_body_lc=cfg.min_modal_apca_body_lc,
        min_modal_apca_large_lc=cfg.min_modal_apca_large_lc,
        min_modal_opacity=cfg.min_modal_opacity,
        min_modal_bg_alpha=cfg.min_modal_bg_alpha,
        min_modal_backdrop_alpha=cfg.min_modal_backdrop_alpha,
        vertical_clip_tolerance_px=cfg.vertical_clip_tolerance_px,
        horizontal_clip_tolerance_px=cfg.horizontal_clip_tolerance_px,
        max_overlap_area_px=cfg.max_overlap_area_px,
        viewport_width=viewport_width,
        viewport_height=viewport_height,
    )


def _build_slop_probe_for_cfg(cfg: GateConfig) -> str:
    ignore_parts = [p for p in (cfg.slop_ignore_selector, cfg.emoji_ignore_selector) if p]
    return build_slop_probe_js(
        ", ".join(ignore_parts),
        max_gradient_text=cfg.max_gradient_text,
        max_neon_glows=cfg.max_neon_glows,
        max_glass_surfaces=cfg.max_glass_surfaces,
        max_nested_boxes=cfg.max_nested_boxes,
        max_badge_cluster=cfg.max_badge_cluster,
        max_font_families=cfg.max_font_families,
        max_non_composited_animations=cfg.max_non_composited_animations,
    )


async def _capture_async(
    url: str,
    out_dir: Path,
    cfg: GateConfig,
    viewports: list[tuple[int, int, bool]],
    click_selectors: list[tuple[str, str]],
    state_sweep: StateSweepConfig | None,
    override_css: Path | None,
    override_pattern: str,
    settle_s: float,
    runtime_checks: RuntimeChecksConfig | None = None,
    disable_runtime_checks: bool = False,
) -> list[ScreenSample]:
    import websockets

    out_dir.mkdir(parents=True, exist_ok=True)
    css_b64 = base64.b64encode(override_css.read_bytes()).decode("ascii") if override_css else None
    nav_url = _apply_auth_query(url, cfg.auth_query_param, cfg.auth_token)
    probe_js = _build_probe_for_cfg(cfg)

    base_rt = RuntimeChecksConfig() if disable_runtime_checks else (
        runtime_checks if runtime_checks is not None else RuntimeChecksConfig.from_gate_config(cfg)
    )
    sweep_rt = base_rt if (disable_runtime_checks or state_sweep is None) else RuntimeChecksConfig.from_dict(
        state_sweep.runtime_checks,
        base=base_rt,
    )

    def _resolve_state_rt(state_override: dict[str, Any] | None = None) -> RuntimeChecksConfig:
        if disable_runtime_checks:
            return RuntimeChecksConfig()
        return RuntimeChecksConfig.from_dict(state_override, base=sweep_rt)

    any_runtime_enabled = False
    if not disable_runtime_checks:
        if sweep_rt.enabled:
            any_runtime_enabled = True
        elif state_sweep is not None:
            if RuntimeChecksConfig.from_dict(state_sweep.default_runtime_checks, base=sweep_rt).enabled:
                any_runtime_enabled = True
            elif any(RuntimeChecksConfig.from_dict(st.runtime_checks, base=sweep_rt).enabled for st in state_sweep.states):
                any_runtime_enabled = True

    port = _free_port()
    first_w, first_h, first_is_mobile = viewports[0]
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
                f"--window-size={first_w},{first_h}",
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
        console_errors: list[dict[str, str]] = []
        load_event_fired = False

        def record_cdp_event(msg: dict) -> None:
            nonlocal load_event_fired
            method = msg.get("method")
            params = msg.get("params") or {}
            if method == "Page.loadEventFired":
                load_event_fired = True
                return
            if method == "Runtime.consoleAPICalled":
                if str(params.get("type") or "").lower() == "error":
                    parts: list[str] = []
                    for arg in params.get("args") or []:
                        if not isinstance(arg, dict):
                            continue
                        val = arg.get("value")
                        if val is None:
                            val = arg.get("description") or arg.get("unserializableValue") or arg.get("type")
                        if val is not None:
                            parts.append(str(val))
                    text = " ".join(parts).strip()[:300] or "console.error"
                    if len(console_errors) < 64:
                        console_errors.append({"source": "console", "text": text})
            elif method == "Runtime.exceptionThrown":
                details = params.get("exceptionDetails") or {}
                exc_obj = details.get("exception") or {}
                text = str(
                    exc_obj.get("description")
                    or exc_obj.get("value")
                    or details.get("text")
                    or "Uncaught exception"
                ).strip()[:300]
                if len(console_errors) < 64:
                    console_errors.append({"source": "exception", "text": text})

        async with websockets.connect(ws_url, max_size=50 * 1024 * 1024) as ws:
            async def handle_paused(msg: dict) -> None:
                nonlocal cid
                rid = msg["params"]["requestId"]
                req_url = msg["params"]["request"]["url"]
                cid += 1
                if css_b64 is not None and override_pattern.strip("*") in req_url:
                    await ws.send(json.dumps({
                        "id": cid,
                        "method": "Fetch.fulfillRequest",
                        "params": {
                            "requestId": rid,
                            "responseCode": 200,
                            "responseHeaders": [
                                {"name": "Content-Type", "value": "text/css; charset=utf-8"},
                                {"name": "Cache-Control", "value": "no-store"},
                            ],
                            "body": css_b64,
                        },
                    }))
                else:
                    await ws.send(json.dumps({
                        "id": cid,
                        "method": "Fetch.continueRequest",
                        "params": {"requestId": rid},
                    }))

            async def send(method: str, params: dict | None = None) -> dict:
                nonlocal cid
                cid += 1
                my_id = cid
                await ws.send(json.dumps({"id": my_id, "method": method, "params": params or {}}))
                while True:
                    msg = json.loads(await ws.recv())
                    if msg.get("method") == "Fetch.requestPaused":
                        await handle_paused(msg)
                        continue
                    if "method" in msg:
                        record_cdp_event(msg)
                    if msg.get("id") == my_id:
                        if "error" in msg:
                            raise RuntimeError(f"CDP {method} error: {msg['error']}")
                        return msg.get("result", {})

            async def drain(duration_s: float) -> None:
                deadline = time.perf_counter() + max(0.0, duration_s)
                while time.perf_counter() < deadline:
                    rem = max(0.02, min(0.15, deadline - time.perf_counter()))
                    try:
                        msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=rem))
                        if msg.get("method") == "Fetch.requestPaused":
                            await handle_paused(msg)
                        elif "method" in msg:
                            record_cdp_event(msg)
                    except asyncio.TimeoutError:
                        pass

            async def eval_js(expr: str, await_promise: bool = False) -> Any:
                res = await send(
                    "Runtime.evaluate",
                    {"expression": expr, "returnByValue": True, "awaitPromise": await_promise},
                )
                if "exceptionDetails" in res:
                    exc = res["exceptionDetails"]
                    desc = (exc.get("exception") or {}).get("description") or exc.get("text") or "JS evaluation error"
                    raise RuntimeError(str(desc))
                return (res.get("result") or {}).get("value")

            async def wait_paint() -> None:
                await eval_js(
                    "new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r(true))))",
                    await_promise=True,
                )

            async def dispatch_key(key_spec: str, focus_selector: str = "") -> None:
                if focus_selector:
                    await eval_js(f"document.querySelector({json.dumps(focus_selector)})?.focus()")
                modifiers, key_val, code, vk, txt = parse_key_chord(key_spec)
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

            async def run_state_action(act: StateAction) -> bool:
                """Execute one declarative StateAction. Returns False if a target was missing/falsy."""
                if act.action == "click":
                    sel_js = json.dumps(act.selector)
                    loc = await eval_js(
                        f"""(() => {{
                            const el = document.querySelector({sel_js});
                            if (!el) return {{found: false}};
                            const st = getComputedStyle(el);
                            if (st.display === 'none' || st.visibility === 'hidden') return {{found: true, visible: false}};
                            el.scrollIntoView({{block: 'center', inline: 'center', behavior: 'instant'}});
                            const r = el.getBoundingClientRect();
                            return {{
                                found: true,
                                visible: r.width > 0 && r.height > 0,
                                x: r.left + r.width / 2,
                                y: r.top + r.height / 2
                            }};
                        }})()"""
                    )
                    if not loc or not loc.get("found"):
                        raise LookupError(f"Element not found for click: {act.selector}")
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
                        raise LookupError(f"Element not visible for click: {act.selector}")
                    await wait_paint()
                    return True

                if act.action in ("hotkey", "press"):
                    await dispatch_key(act.key, focus_selector=act.selector)
                    await wait_paint()
                    return True

                if act.action == "scroll_to":
                    sel_js = json.dumps(act.selector)
                    found = await eval_js(
                        f"""(() => {{
                            const el = document.querySelector({sel_js});
                            if (!el) return false;
                            el.scrollIntoView({{block: 'start', inline: 'nearest', behavior: 'instant'}});
                            return true;
                        }})()"""
                    )
                    if not found:
                        raise LookupError(f"Element not found for scroll_to: {act.selector}")
                    await wait_paint()
                    return True

                if act.action == "wait_for":
                    deadline = time.perf_counter() + max(0.05, act.timeout_ms / 1000.0)
                    while time.perf_counter() < deadline:
                        if act.selector:
                            sel_js = json.dumps(act.selector)
                            check_vis = "true" if act.visible else "false"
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
                            ok = await eval_js(f"Boolean({act.expr})", await_promise=True)
                        if ok:
                            return True
                        await drain(0.04)
                    target = act.selector or act.expr
                    raise TimeoutError(f"Timed out after {act.timeout_ms}ms waiting for {target}")

                if act.action == "sleep":
                    await drain(max(0, act.ms) / 1000.0)
                    return True

                if act.action == "eval":
                    try:
                        await eval_js("if (window.__uiGatePerf) window.__uiGatePerf.lastHarnessInputMs = performance.now();")
                    except Exception:
                        pass
                    res = await eval_js(act.expr, await_promise=True)
                    await wait_paint()
                    return bool(res) if res is not None else True

                return True

            async def run_runtime_invariants(rt_cfg: RuntimeChecksConfig) -> dict[str, Any]:
                if not rt_cfg.enabled:
                    return {}
                results: dict[str, Any] = {}
                if rt_cfg.has_rule(RULE_DOM_CHURN):
                    try:
                        res = await eval_js(build_dom_churn_probe_js(rt_cfg), await_promise=True)
                        results[RULE_DOM_CHURN] = res if isinstance(res, dict) else {
                            "rule": RULE_DOM_CHURN, "verdict": "FAIL", "error": "Invalid probe result",
                        }
                    except Exception as exc:
                        results[RULE_DOM_CHURN] = {
                            "rule": RULE_DOM_CHURN, "verdict": "FAIL", "addedNodes": 0, "removedNodes": 0,
                            "totalChurn": 0, "error": str(exc),
                        }
                if rt_cfg.has_rule(RULE_SCROLL_STABILITY):
                    try:
                        res = await eval_js(build_scroll_stability_probe_js(rt_cfg), await_promise=True)
                        results[RULE_SCROLL_STABILITY] = res if isinstance(res, dict) else {
                            "rule": RULE_SCROLL_STABILITY, "verdict": "FAIL", "violationCount": 1,
                            "error": "Invalid probe result",
                        }
                    except Exception as exc:
                        results[RULE_SCROLL_STABILITY] = {
                            "rule": RULE_SCROLL_STABILITY, "verdict": "FAIL", "violationCount": 1,
                            "scrollViolations": [{"el": "probe", "error": str(exc)}], "error": str(exc),
                        }
                if rt_cfg.has_rule(RULE_EVENT_IDEMPOTENCY):
                    try:
                        res = await eval_js(build_event_idempotency_probe_js(rt_cfg), await_promise=True)
                        results[RULE_EVENT_IDEMPOTENCY] = res if isinstance(res, dict) else {
                            "rule": RULE_EVENT_IDEMPOTENCY, "verdict": "FAIL", "violationCount": 1,
                            "error": "Invalid probe result",
                        }
                    except Exception as exc:
                        results[RULE_EVENT_IDEMPOTENCY] = {
                            "rule": RULE_EVENT_IDEMPOTENCY, "verdict": "FAIL", "violationCount": 1,
                            "violations": [{"kind": "probe_error", "target": "probe", "error": str(exc)}],
                            "error": str(exc),
                        }
                return summarize_runtime_metrics(results)

            async def read_perf() -> dict[str, Any]:
                try:
                    await eval_js(PERF_INIT_INSTRUMENTATION_JS)
                    res = await eval_js(READ_PERF_METRICS_JS)
                    return res if isinstance(res, dict) else {}
                except Exception:
                    return {}

            async def capture_one(
                idx_num: int,
                tab_slug: str,
                label: str,
                vw: int,
                vh: int,
                err_slice_start: int = 0,
                state_name: str = "",
                ui_state: str = "",
                action_error: str = "",
                state_rt: RuntimeChecksConfig | None = None,
                cls_before: float = 0.0,
                nav_latency_ms: float | None = None,
                state_action_ms: float | None = None,
                state_budget_ms: float | None = None,
                state_max_cls_delta: float | None = None,
            ) -> ScreenSample:
                slug = f"{idx_num:02d}-{tab_slug}-{vw}x{vh}"
                ev = await send(
                    "Runtime.evaluate",
                    {"expression": _build_probe_for_cfg(cfg, viewport_width=vw, viewport_height=vh), "returnByValue": True},
                )
                dom_metrics = ev.get("result", {}).get("value", {}) or {}
                if state_name:
                    dom_metrics["stateName"] = state_name
                resolved_ui_state = ui_state or normalize_ui_state(state_name) or normalize_ui_state(label) or ""
                if resolved_ui_state:
                    dom_metrics["uiState"] = resolved_ui_state
                if action_error:
                    dom_metrics["stateActionError"] = action_error

                # CDP performance & CLS metrics
                await wait_paint()
                perf = await read_perf()
                if perf:
                    cls_total = float(perf.get("clsTotal") or 0.0)
                    dom_metrics["clsTotal"] = round(cls_total, 6)
                    dom_metrics["clsDelta"] = round(max(0.0, cls_total - float(cls_before or 0.0)), 6)
                    dom_metrics["clsEntries"] = list(perf.get("clsEntries") or [])
                    if perf.get("fcpMs") is not None:
                        dom_metrics["fcpMs"] = float(perf["fcpMs"])
                    if perf.get("lcpMs") is not None:
                        dom_metrics["lcpMs"] = float(perf["lcpMs"])
                    if perf.get("domContentLoadedMs") is not None:
                        dom_metrics["domContentLoadedMs"] = float(perf["domContentLoadedMs"])
                    if perf.get("loadEventMs") is not None:
                        dom_metrics["loadEventMs"] = float(perf["loadEventMs"])
                    if perf.get("ttfbMs") is not None:
                        dom_metrics["ttfbMs"] = float(perf["ttfbMs"])
                    dom_metrics["longTaskCount"] = int(perf.get("longTaskCount") or 0)
                    dom_metrics["maxLongTaskMs"] = float(perf.get("maxLongTaskMs") or 0.0)
                if nav_latency_ms is not None:
                    dom_metrics["navLatencyMs"] = round(float(nav_latency_ms), 1)
                if state_action_ms is not None:
                    dom_metrics["stateActionMs"] = round(float(state_action_ms), 1)
                if state_budget_ms is not None:
                    dom_metrics["stateBudgetMs"] = float(state_budget_ms)
                if state_max_cls_delta is not None:
                    dom_metrics["stateMaxClsDelta"] = float(state_max_cls_delta)

                # Deterministic generic-AI-slop DOM/CSS/copy probe
                if cfg.slop_check:
                    try:
                        slop_ev = await send(
                            "Runtime.evaluate",
                            {"expression": _build_slop_probe_for_cfg(cfg), "returnByValue": True},
                        )
                        slop_metrics = slop_ev.get("result", {}).get("value", {}) or {}
                        if isinstance(slop_metrics, dict):
                            dom_metrics.update(slop_metrics)
                    except Exception:
                        pass

                shot = await send("Page.captureScreenshot", {"format": "png"})
                raw_path = out_dir / f"{slug}.png"
                raw_path.write_bytes(base64.b64decode(shot["data"]))

                with Image.open(raw_path) as im:
                    rgb = im.convert("RGB")
                    if cfg.max_image_dim > 0 and max(rgb.size) > cfg.max_image_dim:
                        rgb.thumbnail((cfg.max_image_dim, cfg.max_image_dim), Image.Resampling.LANCZOS)
                    norm_path = out_dir / f"{slug}_norm.png"
                    rgb.save(norm_path, format="PNG", compress_level=1)

                effective_rt = state_rt if state_rt is not None else sweep_rt
                if effective_rt.enabled and not action_error:
                    rt_metrics = await run_runtime_invariants(effective_rt)
                    if rt_metrics:
                        dom_metrics.update(rt_metrics)

                relevant_errs = console_errors[err_slice_start:]
                dom_metrics["consoleErrorCount"] = len(relevant_errs)
                dom_metrics["consoleErrors"] = list(relevant_errs[:10])

                return ScreenSample(
                    slug=slug,
                    label=label,
                    viewport=(vw, vh),
                    raw_path=raw_path,
                    norm_path=norm_path,
                    dom_metrics=dom_metrics,
                )

            await send("Page.enable")
            await send("Runtime.enable")
            await send("Network.enable")
            await send("Network.setCacheDisabled", {"cacheDisabled": True})
            await send(
                "Page.addScriptToEvaluateOnNewDocument",
                {"source": PERF_INIT_INSTRUMENTATION_JS},
            )
            if any_runtime_enabled:
                await send(
                    "Page.addScriptToEvaluateOnNewDocument",
                    {"source": RUNTIME_INIT_INSTRUMENTATION_JS},
                )
            if cfg.auth_header and cfg.auth_token:
                await send("Network.setExtraHTTPHeaders", {"headers": {cfg.auth_header: cfg.auth_token}})
            if css_b64 is not None:
                await send("Fetch.enable", {"patterns": [{"urlPattern": override_pattern}]})

            dpr = 2 if first_is_mobile else 1
            await send("Emulation.setDeviceMetricsOverride", {
                "width": first_w, "height": first_h, "deviceScaleFactor": dpr, "mobile": first_is_mobile,
            })
            load_event_fired = False
            nav_t0 = time.perf_counter()
            await send("Page.navigate", {"url": nav_url})
            load_wait_deadline = nav_t0 + max(1.0, settle_s + 5.0)
            while not load_event_fired and time.perf_counter() < load_wait_deadline:
                await drain(0.05)
            nav_latency_ms = (time.perf_counter() - nav_t0) * 1000.0
            remaining_settle = max(0.0, settle_s - (time.perf_counter() - nav_t0))
            if remaining_settle > 0:
                await drain(remaining_settle)

            samples: list[ScreenSample] = []
            idx = 0
            for vp_idx, (vw, vh, is_mobile) in enumerate(viewports):
                vp_key = f"{vw}x{vh}"
                if vp_idx > 0:
                    try:
                        await eval_js("if (window.__uiGatePerf) window.__uiGatePerf.suppressCls = true;")
                    except Exception:
                        pass
                    await send("Emulation.setDeviceMetricsOverride", {
                        "width": vw, "height": vh, "deviceScaleFactor": 2 if is_mobile else 1, "mobile": is_mobile,
                    })
                    await drain(0.35)
                    await wait_paint()
                    try:
                        await eval_js(
                            "if (typeof window.__uiGatePerfFlush === 'function') window.__uiGatePerfFlush();"
                            "if (window.__uiGatePerf) { window.__uiGatePerf.cls = 0; window.__uiGatePerf.clsEntries = []; window.__uiGatePerf.suppressCls = false; }"
                        )
                    except Exception:
                        pass
                vp_base_cls = 0.0

                if state_sweep is not None:
                    if state_sweep.include_default:
                        idx += 1
                        samples.append(
                            await capture_one(
                                idx,
                                _slugify(state_sweep.default_label, "default"),
                                f"{state_sweep.default_label} ({vp_key})",
                                vw,
                                vh,
                                err_slice_start=0 if idx == 1 else len(console_errors),
                                state_name=state_sweep.default_label,
                                ui_state=state_sweep.default_ui_state,
                                state_rt=_resolve_state_rt(state_sweep.default_runtime_checks),
                                cls_before=vp_base_cls,
                                nav_latency_ms=nav_latency_ms if idx == 1 else None,
                            )
                        )
                    for st in state_sweep.states:
                        if st.viewports and vp_key.lower() not in st.viewports:
                            continue
                        err_start = len(console_errors)
                        skipped_optional = False
                        action_error = ""
                        cls_before_state = float((await read_perf()).get("clsTotal") or 0.0)
                        action_active_ms = 0.0
                        try:
                            for act in st.actions:
                                act_t0 = time.perf_counter()
                                ok = await run_state_action(act)
                                if act.action != "sleep":
                                    action_active_ms += (time.perf_counter() - act_t0) * 1000.0
                                if not ok and st.optional:
                                    skipped_optional = True
                                    break
                        except Exception as exc:
                            if st.optional:
                                skipped_optional = True
                            else:
                                action_error = str(exc)

                        if not skipped_optional:
                            if st.settle_ms > 0:
                                await drain(st.settle_ms / 1000.0)
                            await wait_paint()
                            idx += 1
                            samples.append(
                                await capture_one(
                                    idx,
                                    st.name,
                                    f"{st.label} ({vp_key})",
                                    vw,
                                    vh,
                                    err_slice_start=err_start,
                                    state_name=st.name,
                                    ui_state=st.ui_state,
                                    action_error=action_error,
                                    state_rt=_resolve_state_rt(st.runtime_checks),
                                    cls_before=cls_before_state,
                                    nav_latency_ms=nav_latency_ms if idx == 1 else None,
                                    state_action_ms=action_active_ms if st.actions else None,
                                    state_budget_ms=st.budget_ms,
                                    state_max_cls_delta=st.max_cls_delta,
                                )
                            )

                        # Best-effort teardown: close overlays via key/click first, then run any post-close restore actions
                        if st.close_actions or st.close_key or st.close_click:
                            try:
                                await eval_js("if (window.__uiGatePerf) window.__uiGatePerf.suppressCls = true;")
                            except Exception:
                                pass
                            try:
                                if st.close_key:
                                    await dispatch_key(st.close_key)
                                    await drain(0.1)
                                if st.close_click:
                                    await eval_js(f"document.querySelector({json.dumps(st.close_click)})?.click()")
                                    await drain(0.15)
                                for c_act in st.close_actions:
                                    await run_state_action(c_act)
                                await drain(0.25)
                                await wait_paint()
                            except Exception:
                                pass
                            finally:
                                try:
                                    await eval_js(
                                        "if (typeof window.__uiGatePerfFlush === 'function') window.__uiGatePerfFlush();"
                                        "if (window.__uiGatePerf) window.__uiGatePerf.suppressCls = false;"
                                    )
                                except Exception:
                                    pass
                else:
                    views = click_selectors or [("default", "")]
                    for tab_slug, selector in views:
                        tab_cls_before = vp_base_cls
                        tab_action_ms: float | None = None
                        if selector:
                            tab_cls_before = float((await read_perf()).get("clsTotal") or 0.0)
                            sel_js = json.dumps(selector)
                            tab_t0 = time.perf_counter()
                            await send("Runtime.evaluate", {"expression": f"document.querySelector({sel_js})?.click()"})
                            await wait_paint()
                            tab_action_ms = (time.perf_counter() - tab_t0) * 1000.0
                            await drain(0.6)
                        idx += 1
                        samples.append(
                            await capture_one(
                                idx,
                                tab_slug,
                                f"{tab_slug} ({vp_key})",
                                vw,
                                vh,
                                err_slice_start=0,
                                state_name=tab_slug,
                                cls_before=tab_cls_before,
                                nav_latency_ms=nav_latency_ms if idx == 1 else None,
                                state_action_ms=tab_action_ms,
                            )
                        )
            return samples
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


def capture_screens(
    url: str,
    out_dir: Path,
    cfg: GateConfig,
    viewports: list[tuple[int, int, bool]],
    click_selectors: list[tuple[str, str]] | None = None,
    state_sweep: StateSweepConfig | None = None,
    override_css: Path | None = None,
    override_pattern: str = "*styles.css*",
    settle_s: float = 2.0,
    runtime_checks: RuntimeChecksConfig | None = None,
    disable_runtime_checks: bool = False,
) -> list[ScreenSample]:
    return asyncio.run(
        _capture_async(
            url=url,
            out_dir=out_dir,
            cfg=cfg,
            viewports=viewports,
            click_selectors=click_selectors or [],
            state_sweep=state_sweep,
            override_css=override_css,
            override_pattern=override_pattern,
            settle_s=settle_s,
            runtime_checks=runtime_checks,
            disable_runtime_checks=disable_runtime_checks,
        )
    )
