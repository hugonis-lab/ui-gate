"""Unit tests for ui_gate.capture (all mocked, zero real Chromium or network)."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from PIL import Image

from ui_gate.capture import (
    StateAction,
    StateSpec,
    StateSweepConfig,
    _apply_auth_query,
    _is_sensitive_param,
    _slugify,
    capture_screens,
    load_states_file,
    parse_key_chord,
    parse_viewports,
    redact_url,
)
from ui_gate.config import GateConfig
from ui_gate.tiers.tier1_runtime import (
    RULE_DOM_CHURN,
    RULE_EVENT_IDEMPOTENCY,
    RULE_SCROLL_STABILITY,
    RuntimeChecksConfig,
)


def _png_b64(size=(400, 200), mode="RGBA") -> str:
    buf = io.BytesIO()
    Image.new(mode, size, (180, 40, 40, 128) if mode == "RGBA" else (180, 40, 40)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _css_b64(content="body { color: #111; }") -> str:
    return base64.b64encode(content.encode("utf-8")).decode("ascii")


def _default_perf():
    return {
        "clsTotal": 0.02, "clsEntries": [], "fcpMs": 900.0, "lcpMs": 1100.0,
        "longTaskCount": 1, "maxLongTaskMs": 50.0, "domContentLoadedMs": 100.0,
        "loadEventMs": 150.0, "ttfbMs": 80.0,
    }


def _first_cdp_list_resp():
    return b'[{"type": "page", "webSocketDebuggerUrl": "ws://127.0.0.1:9999/devtools/page/1"}]'


class FakeResp:
    def __init__(self, body: bytes):
        self.body = body

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeProc:
    def __init__(self, wait_raises: bool = False):
        self.terminate_calls = 0
        self.kill_calls = 0
        self.wait_calls: list = []
        self.wait_raises = wait_raises

    def terminate(self):
        self.terminate_calls += 1

    def wait(self, timeout=None):
        self.wait_calls.append(timeout)
        if self.wait_raises:
            raise subprocess.TimeoutExpired("chromium", 3)
        return 0

    def kill(self):
        self.kill_calls += 1


class FakeWS:
    """Async context-manager websocket replacing websockets.connect."""

    def __init__(self, events: list | None = None, handler=None, *, emit_load_on_navigate: bool = True):
        self.sent: list = []
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.handler = handler or _default_handler()
        self._post_nav_events = list(events or [])
        self._emit_load_on_navigate = emit_load_on_navigate

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def send(self, raw):
        msg = json.loads(raw)
        self.sent.append(msg)
        method = msg.get("method")
        rid = msg.get("id")
        if method == "Page.navigate":
            for ev in self._post_nav_events:
                self.inbox.put_nowait(json.dumps(ev))
            self._post_nav_events.clear()
            if self._emit_load_on_navigate:
                self.inbox.put_nowait(json.dumps({"method": "Page.loadEventFired", "params": {}}))
        resp = self.handler(method, msg.get("params") or {}, rid)
        if resp is not None:
            self.inbox.put_nowait(json.dumps(resp))

    async def recv(self):
        return await asyncio.wait_for(self.inbox.get(), timeout=0.005)


def _eval_ok(rid, value):
    return {"id": rid, "result": {"result": {"value": value}}}


def _default_handler(
    *,
    probe=None,
    slop=None,
    perf=None,
    loc=None,
    wait_for_result=True,
    eval_result=True,
    dom_churn=None,
    scroll_stab=None,
    idemp=None,
    shot_data=None,
    error_overrides=None,
):
    perf_value = perf if perf is not None else _default_perf()

    def handler(method, params, rid):
        if error_overrides and method in error_overrides:
            ov = error_overrides[method]
            if callable(ov):
                return ov(rid, params)
            return {"id": rid, **ov}
        if method == "Runtime.evaluate":
            expr = str(params.get("expression") or "")
            if "const CFG = " in expr and "maxChurn" in expr:
                value = dom_churn if dom_churn is not None else {"rule": RULE_DOM_CHURN, "verdict": "PASS", "addedNodes": 0, "removedNodes": 0, "totalChurn": 0}
                if callable(value):
                    return value(rid)
                return _eval_ok(rid, value)
            if "const CFG = " in expr and "tolerancePx" in expr:
                value = scroll_stab if scroll_stab is not None else {"rule": RULE_SCROLL_STABILITY, "verdict": "PASS", "violationCount": 0}
                if callable(value):
                    return value(rid)
                return _eval_ok(rid, value)
            if "const CFG = " in expr and "pasteSelector" in expr:
                value = idemp if idemp is not None else {"rule": RULE_EVENT_IDEMPOTENCY, "verdict": "PASS", "violationCount": 0}
                if callable(value):
                    return value(rid)
                return _eval_ok(rid, value)
            if "const CFG = " in expr and "maxGradientText" in expr:
                if callable(slop):
                    return slop(rid)
                return _eval_ok(rid, slop if slop is not None else {"slopCount": 0})
            if "const CFG = " in expr:
                return _eval_ok(rid, probe if probe is not None else {"domProbe": True})
            if "__uiGatePerf" in expr:
                return _eval_ok(rid, perf_value)
            if expr.strip().startswith("new Promise"):
                return _eval_ok(rid, True)
            if "getBoundingClientRect" in expr and "visible:" in expr:
                return _eval_ok(rid, loc if loc is not None else {"found": True, "visible": True, "x": 10.0, "y": 20.0})
            if "scrollIntoView" in expr and "return true" in expr:
                return _eval_ok(rid, True)
            if "r.width > 0" in expr:
                if callable(wait_for_result):
                    return _eval_ok(rid, wait_for_result())
                return _eval_ok(rid, wait_for_result)
            if "Boolean(" in expr:
                return _eval_ok(rid, eval_result)
            return _eval_ok(rid, None)
        if method == "Page.captureScreenshot":
            return {"id": rid, "result": {"data": shot_data or _png_b64()}}
        return {"id": rid, "result": {}}

    return handler


def _run_capture(
    *,
    out_dir,
    viewports,
    cfg=None,
    events=None,
    handler=None,
    settle_s=0.01,
    proc=None,
    urlopen_body=None,
    urlopen_raises=False,
    state_sweep=None,
    click_selectors=None,
    override_css=None,
    override_pattern="*styles.css*",
    runtime_checks=None,
    disable_runtime_checks=False,
    url="https://example.com/page?token=example-token&view=1",
):
    cfg = cfg or GateConfig(chromium_bin="/usr/bin/chromium", slop_check=False)
    proc = proc or FakeProc()
    ws = handler if isinstance(handler, FakeWS) else FakeWS(events or [], handler or _default_handler())
    urlopen_resp = FakeResp(urlopen_body if urlopen_body is not None else _first_cdp_list_resp())

    def _urlopen(url_, timeout=1):
        if urlopen_raises:
            raise OSError("no cdp")
        return urlopen_resp

    with mock.patch("ui_gate.capture.asyncio.sleep", new=mock.AsyncMock()), \
         mock.patch("ui_gate.capture.subprocess.Popen", return_value=proc) as popen_mock, \
         mock.patch("ui_gate.capture.urllib.request.urlopen", side_effect=_urlopen), \
         mock.patch("websockets.connect", return_value=ws):
        samples = capture_screens(
            url=url,
            out_dir=Path(out_dir),
            cfg=cfg,
            viewports=list(viewports),
            click_selectors=click_selectors or [],
            state_sweep=state_sweep,
            override_css=override_css,
            override_pattern=override_pattern,
            settle_s=settle_s,
            runtime_checks=runtime_checks,
            disable_runtime_checks=disable_runtime_checks,
        )
    return samples, ws, proc, popen_mock


class TestRedactUrl(unittest.TestCase):
    def test_empty_passthrough(self):
        self.assertEqual(redact_url(""), "")

    def test_sensitive_exact_params(self):
        url = "https://example.com/x?token=a&password=b&jwt=c&session_id=d&cookie=e&code=f&api_key=g&view=2"
        out = redact_url(url)
        for name in ("token", "password", "jwt", "session_id", "cookie", "code", "api_key"):
            self.assertIn(f"{name}=REDACTED", out)
        self.assertIn("view=2", out)

    def test_sensitive_suffix_params(self):
        url = "https://example.com/x?custom_token=a&client_secret=b&oauth_sig=c&app_key=d&page=3"
        out = redact_url(url)
        for name in ("custom_token", "client_secret", "oauth_sig", "app_key"):
            self.assertIn(f"{name}=REDACTED", out)
        self.assertIn("page=3", out)

    def test_userinfo_credentials(self):
        self.assertEqual(
            redact_url("https://alice:pw@example.com/x"),
            "https://alice:REDACTED@example.com/x",
        )
        self.assertEqual(
            redact_url("https://onlysecret@example.com/x"),
            "https://REDACTED@example.com/x",
        )

    def test_fragment_kv_redacted_but_plain_fragment_kept(self):
        self.assertEqual(
            redact_url("https://example.com/x#access_token=abc&tab=2"),
            "https://example.com/x#access_token=REDACTED&tab=2",
        )
        self.assertEqual(redact_url("https://example.com/x#overview"), "https://example.com/x#overview")

    def test_fallback_regex_path_when_urlsplit_raises(self):
        with mock.patch("urllib.parse.urlsplit", side_effect=ValueError("bad url")):
            out = redact_url("https://example.com/x?token=a&view=1")
        self.assertIn("token=REDACTED", out)
        self.assertIn("view=1", out)

    def test_is_sensitive_param(self):
        self.assertTrue(_is_sensitive_param("token"))
        self.assertTrue(_is_sensitive_param("CUSTOM_TOKEN"))
        self.assertTrue(_is_sensitive_param("client_secret"))
        self.assertTrue(_is_sensitive_param("oauth_sig"))
        self.assertTrue(_is_sensitive_param("app_key"))
        self.assertFalse(_is_sensitive_param("view"))
        self.assertFalse(_is_sensitive_param("page"))


class TestApplyAuthQuery(unittest.TestCase):
    def test_empty_param_or_token_passthrough(self):
        self.assertEqual(_apply_auth_query("https://example.com/x", "", "tok"), "https://example.com/x")
        self.assertEqual(_apply_auth_query("https://example.com/x", "token", ""), "https://example.com/x")

    def test_appends_param_keeping_fragment_and_existing_query(self):
        out = _apply_auth_query("https://example.com/x?view=1#frag", "session_id", "secret123")
        self.assertIn("view=1", out)
        self.assertIn("session_id=secret123", out)
        self.assertIn("#frag", out)

    def test_replaces_existing_param_without_duplication(self):
        out = _apply_auth_query("https://example.com/x?session_id=old&view=1", "session_id", "secret123")
        self.assertIn("session_id=secret123", out)
        self.assertNotIn("old", out)
        self.assertEqual(out.count("session_id"), 1)
        self.assertIn("view=1", out)


class TestParseViewports(unittest.TestCase):
    def test_explicit_dimensions_with_mobile_heuristic(self):
        self.assertEqual(parse_viewports("390x844"), [(390, 844, True)])
        self.assertEqual(parse_viewports("899x600"), [(899, 600, True)])
        self.assertEqual(parse_viewports("900x600"), [(900, 600, False)])
        self.assertEqual(parse_viewports("1280x800"), [(1280, 800, False)])

    def test_named_presets(self):
        self.assertEqual(parse_viewports("mobile"), [(390, 844, True)])
        self.assertEqual(parse_viewports("fold-cover"), [(374, 844, True)])
        self.assertEqual(parse_viewports("fold-inner"), [(768, 720, True)])
        self.assertEqual(parse_viewports("tablet"), [(820, 1180, True)])
        self.assertEqual(parse_viewports("tablet-landscape"), [(1024, 768, False)])
        self.assertEqual(parse_viewports("desktop"), [(1280, 800, False)])

    def test_bundles(self):
        bundle = [(374, 844, True), (768, 720, True), (820, 1180, True), (1024, 768, False), (1280, 800, False)]
        self.assertEqual(parse_viewports("foldable-tablet"), bundle)
        self.assertEqual(parse_viewports("responsive"), bundle)

    def test_dedup_across_aliases_and_dimensions(self):
        self.assertEqual(
            parse_viewports("mobile,fold-cover,390x844"),
            [(390, 844, True), (374, 844, True)],
        )
        self.assertEqual(
            parse_viewports("foldable-tablet,tablet-portrait,desktop"),
            [(374, 844, True), (768, 720, True), (820, 1180, True), (1024, 768, False), (1280, 800, False)],
        )

    def test_errors(self):
        for bad in ("", ",", "nope", "axb", "0x800", "-10x500"):
            with self.assertRaises(ValueError, msg=f"expected ValueError for {bad!r}"):
                parse_viewports(bad)


class TestParseKeyChord(unittest.TestCase):
    def test_named_keys(self):
        self.assertEqual(parse_key_chord("Enter"), (0, "Enter", "Enter", 13, "\r"))
        self.assertEqual(parse_key_chord("Tab"), (0, "Tab", "Tab", 9, "\t"))
        self.assertEqual(parse_key_chord("Escape"), (0, "Escape", "Escape", 27, ""))
        self.assertEqual(parse_key_chord("Space"), (0, "Space", "Space", 32, " "))
        self.assertEqual(parse_key_chord("ArrowDown"), (0, "ArrowDown", "ArrowDown", 40, ""))

    def test_single_char_alpha_digit_punctuation(self):
        self.assertEqual(parse_key_chord("k"), (0, "k", "KeyK", ord("K"), "k"))
        self.assertEqual(parse_key_chord("7"), (0, "7", "Digit7", ord("7"), "7"))
        self.assertEqual(parse_key_chord("/"), (0, "/", "", ord("/"), "/"))

    def test_modifier_suppresses_text_except_shift(self):
        self.assertEqual(parse_key_chord("Control+k"), (2, "k", "KeyK", ord("K"), ""))
        self.assertEqual(parse_key_chord("Meta+k"), (4, "k", "KeyK", ord("K"), ""))
        self.assertEqual(parse_key_chord("Shift+a"), (8, "a", "KeyA", ord("A"), "a"))

    def test_multi_modifier_combination(self):
        mods, key, code, vk, txt = parse_key_chord("Control+Shift+Alt+Meta+k")
        self.assertEqual(mods, 15)
        self.assertEqual((key, code, vk, txt), ("k", "KeyK", ord("K"), ""))

    def test_unknown_multi_char_key(self):
        self.assertEqual(parse_key_chord("F12"), (0, "F12", "F12", 0, ""))


class TestSlugify(unittest.TestCase):
    def test_normalization_lowercase_and_punctuation(self):
        self.assertEqual(_slugify("Hello World!"), "hello-world")
        self.assertEqual(_slugify("  --FOO__bar--  "), "foo-bar")

    def test_truncation_and_empty_fallback(self):
        self.assertEqual(_slugify("a" * 60), "a" * 40)
        self.assertEqual(_slugify("!!!", fallback="state"), "state")
        self.assertEqual(_slugify("   "), "state")


class TestStateAction(unittest.TestCase):
    def test_from_dict_normalizes_action(self):
        action = StateAction.from_dict({"action": "CLICK", "selector": "#btn"})
        self.assertEqual(action.action, "click")

    def test_non_dict_value_error(self):
        with self.assertRaises(ValueError):
            StateAction.from_dict("not-a-dict")

    def test_unknown_action_value_error(self):
        with self.assertRaises(ValueError):
            StateAction(action="bogus", selector="#x")

    def test_required_fields(self):
        with self.assertRaises(ValueError):
            StateAction(action="click")
        with self.assertRaises(ValueError):
            StateAction(action="scroll_to")
        with self.assertRaises(ValueError):
            StateAction(action="hotkey")
        with self.assertRaises(ValueError):
            StateAction(action="press")
        with self.assertRaises(ValueError):
            StateAction(action="wait_for")
        with self.assertRaises(ValueError):
            StateAction(action="eval")

    def test_wait_for_selector_or_expr(self):
        self.assertEqual(StateAction(action="wait_for", selector="#x").selector, "#x")
        self.assertEqual(StateAction(action="wait_for", expr="ok()").expr, "ok()")

    def test_values_round_trip(self):
        action = StateAction.from_dict({"action": "sleep", "ms": 50, "visible": False})
        self.assertEqual(action.ms, 50)
        self.assertFalse(action.visible)


class TestStateSpec(unittest.TestCase):
    def test_non_dict_value_error(self):
        with self.assertRaises(ValueError):
            StateSpec.from_dict("nope")

    def test_shorthand_click(self):
        spec = StateSpec.from_dict({"name": "cta", "click": "#cta"})
        self.assertEqual([a.action for a in spec.actions], ["click"])
        self.assertEqual(spec.actions[0].selector, "#cta")

    def test_shorthand_hotkey_and_press_with_focus(self):
        spec = StateSpec.from_dict({"name": "kbd", "hotkey": "Enter", "focus": "#input"})
        self.assertEqual(spec.actions[0].action, "hotkey")
        self.assertEqual(spec.actions[0].key, "Enter")
        self.assertEqual(spec.actions[0].selector, "#input")
        spec2 = StateSpec.from_dict({"name": "kbd", "press": "Enter", "focus": "#input"})
        self.assertEqual(spec2.actions[0].action, "press")
        self.assertEqual(spec2.actions[0].selector, "#input")

    def test_shorthand_scroll_to_and_eval(self):
        spec = StateSpec.from_dict({"name": "s", "scroll_to": "#el"})
        self.assertEqual(spec.actions[0].action, "scroll_to")
        self.assertEqual(spec.actions[0].selector, "#el")
        spec2 = StateSpec.from_dict({"name": "s", "eval": "1+1"})
        self.assertEqual(spec2.actions[0].action, "eval")
        self.assertEqual(spec2.actions[0].expr, "1+1")

    def test_shorthand_wait_for_and_wait_for_expr(self):
        spec = StateSpec.from_dict({"name": "s", "wait_for": "#el", "wait_timeout_ms": 100, "wait_visible": False})
        self.assertEqual(spec.actions[0].timeout_ms, 100)
        self.assertFalse(spec.actions[0].visible)
        spec2 = StateSpec.from_dict({"name": "s", "wait_for_expr": "ready()"})
        self.assertEqual(spec2.actions[0].expr, "ready()")

    def test_explicit_actions_list(self):
        spec = StateSpec.from_dict({"name": "s", "actions": [{"action": "click", "selector": "#a"}, {"action": "sleep", "ms": 20}]})
        self.assertEqual([a.action for a in spec.actions], ["click", "sleep"])

    def test_close_fields_viewports_budgets_and_runtime_checks(self):
        spec = StateSpec.from_dict({
            "name": "s",
            "close_key": "Escape",
            "close_click": "#close",
            "close_actions": [{"action": "sleep", "ms": 10}],
            "viewports": ["390X844", "1280x800"],
            "budget_ms": 120,
            "max_cls_delta": 0.02,
            "runtime_checks": {"rules": ["dom_churn"]},
        })
        self.assertEqual(spec.close_key, "Escape")
        self.assertEqual(spec.close_click, "#close")
        self.assertEqual(len(spec.close_actions), 1)
        self.assertEqual(spec.viewports, ("390x844", "1280x800"))
        self.assertEqual(spec.budget_ms, 120.0)
        self.assertEqual(spec.max_cls_delta, 0.02)
        self.assertEqual(spec.runtime_checks, {"rules": ["dom_churn"]})

    def test_ui_state_normalization_and_fallback(self):
        spec = StateSpec.from_dict({"name": "Loading"})
        self.assertEqual(spec.ui_state, "loading")
        spec2 = StateSpec.from_dict({"name": "bogus-thing", "label": "junk"})
        self.assertEqual(spec2.ui_state, "")
        spec3 = StateSpec.from_dict({"name": "s", "ui_state": "error"})
        self.assertEqual(spec3.ui_state, "error")


class TestStateSweepConfig(unittest.TestCase):
    def test_list_form(self):
        cfg = StateSweepConfig.from_obj([{"name": "modal", "click": "#ok"}])
        self.assertEqual(len(cfg.states), 1)
        self.assertTrue(cfg.include_default)
        self.assertEqual(cfg.default_label, "default")
        self.assertEqual(cfg.required_states, ())
        self.assertFalse(cfg.require_five_states)

    def test_dict_form_full(self):
        cfg = StateSweepConfig.from_obj({
            "states": [{"name": "modal", "click": "#ok"}],
            "include_default": False,
            "default_label": "main",
            "default_ui_state": "dense",
            "require_five_states": True,
            "required_states": ["loading", "error"],
            "runtime_checks": {"rules": ["dom_churn"]},
            "default_runtime_checks": {"rules": ["dom_churn"]},
        })
        self.assertEqual(len(cfg.states), 1)
        self.assertFalse(cfg.include_default)
        self.assertEqual(cfg.default_label, "main")
        self.assertEqual(cfg.default_ui_state, "dense")
        self.assertTrue(cfg.require_five_states)
        self.assertIn("loading", cfg.required_states)
        self.assertIn("error", cfg.required_states)
        self.assertIn("dense", cfg.required_states)
        self.assertEqual(cfg.runtime_checks, {"rules": ["dom_churn"]})
        self.assertEqual(cfg.default_runtime_checks, {"rules": ["dom_churn"]})

    def test_errors_and_required_states_defaults(self):
        with self.assertRaises(ValueError):
            StateSweepConfig.from_obj({"states": "not-a-list"})
        with self.assertRaises(ValueError):
            StateSweepConfig.from_obj({"no_states": []})
        with self.assertRaises(ValueError):
            StateSweepConfig.from_obj(42)

    def test_load_states_file_round_trip(self):
        with TemporaryDirectory() as td:
            path = Path(td) / "states.json"
            path.write_text(json.dumps([{"name": "a", "click": "#x"}, {"name": "b", "click": "#y"}]), encoding="utf-8")
            cfg = load_states_file(path)
            self.assertEqual(len(cfg.states), 2)
            path.write_text(json.dumps({"states": [{"name": "a", "click": "#x"}], "include_default": False}), encoding="utf-8")
            cfg2 = load_states_file(path)
            self.assertFalse(cfg2.include_default)


class TestCaptureScreensBasics(unittest.TestCase):
    def test_paths_created_and_image_normalization(self):
        with TemporaryDirectory() as td:
            out_dir = Path(td) / "nested" / "capture"
            handler = _default_handler(shot_data=_png_b64((400, 200)))
            samples, ws, proc, popen_mock = _run_capture(
                out_dir=out_dir,
                viewports=((1280, 800, False),),
                cfg=GateConfig(chromium_bin="/usr/bin/chromium", slop_check=False, max_image_dim=100),
                handler=handler,
            )
            self.assertTrue(out_dir.is_dir(), "out_dir must be created if missing")
            self.assertEqual(len(samples), 1)
            s = samples[0]
            self.assertEqual(s.raw_path.name, "01-default-1280x800.png")
            self.assertEqual(s.norm_path.name, "01-default-1280x800_norm.png")
            self.assertTrue(s.raw_path.is_file())
            self.assertTrue(s.norm_path.is_file())
            with Image.open(s.raw_path) as im:
                raw_size = im.size
            with Image.open(s.norm_path) as im:
                norm_size = im.size
                norm_mode = im.mode
            self.assertEqual(raw_size, (400, 200))
            self.assertLessEqual(max(norm_size), 100)
            self.assertEqual(norm_mode, "RGB")

    def test_popen_command_args(self):
        with TemporaryDirectory() as td:
            samples, ws, proc, popen_mock = _run_capture(
                out_dir=Path(td) / "capture",
                viewports=((1280, 800, False),),
                cfg=GateConfig(chromium_bin="/usr/bin/chromium", slop_check=False),
                handler=_default_handler(shot_data=_png_b64()),
            )
            args = popen_mock.call_args.args[0]
            self.assertEqual(args[0], "/usr/bin/chromium")
            self.assertIn("--headless=new", args)
            self.assertIn("--disable-dev-shm-usage", args)
            self.assertTrue(any(a.startswith("--user-data-dir=") for a in args))
            self.assertTrue(any(a.startswith("--remote-debugging-port=") for a in args))
            self.assertIn("--window-size=1280,800", args)
            self.assertEqual(args[-1], "about:blank")

    def test_auth_query_and_header_applied(self):
        with TemporaryDirectory() as td:
            tok = "example-placeholder-token"
            cfg = GateConfig(
                chromium_bin="/usr/bin/chromium",
                slop_check=False,
                auth_query_param="token",
                auth_token=tok,
                auth_header="X-Auth-Token",
            )
            samples, ws, proc, popen_mock = _run_capture(
                out_dir=Path(td) / "capture",
                viewports=((1280, 800, False),),
                cfg=cfg,
                handler=_default_handler(shot_data=_png_b64()),
            )
            args = popen_mock.call_args.args[0]
            self.assertEqual(args[0], "/usr/bin/chromium")
            self.assertEqual(args[-1], "about:blank")
            nav = [m for m in ws.sent if m.get("method") == "Page.navigate"]
            self.assertEqual(len(nav), 1)
            self.assertIn(f"token={tok}", nav[0]["params"]["url"])
            headers = [m for m in ws.sent if m.get("method") == "Network.setExtraHTTPHeaders"]
            self.assertEqual(len(headers), 1)
            self.assertEqual(headers[0]["params"]["headers"], {"X-Auth-Token": tok})

    def test_startup_timeout_and_force_kill(self):
        with TemporaryDirectory() as td:
            proc = FakeProc(wait_raises=True)
            with self.assertRaises(RuntimeError) as ctx:
                _run_capture(
                    out_dir=Path(td) / "capture",
                    viewports=((1280, 800, False),),
                    cfg=GateConfig(chromium_bin="/usr/bin/chromium", slop_check=False),
                    proc=proc,
                    urlopen_raises=True,
                )
            self.assertIn("Chromium CDP failed to start", str(ctx.exception))
            self.assertEqual(proc.terminate_calls, 1)
            self.assertEqual(proc.wait_calls, [3, 2])
            self.assertEqual(proc.kill_calls, 1, "proc.kill() must be called on wait timeout")

    def test_startup_timeout_non_page_list(self):
        with TemporaryDirectory() as td:
            proc = FakeProc()
            with self.assertRaises(RuntimeError):
                _run_capture(
                    out_dir=Path(td) / "capture",
                    viewports=((1280, 800, False),),
                    cfg=GateConfig(chromium_bin="/usr/bin/chromium", slop_check=False),
                    proc=proc,
                    urlopen_body=b'[{"type": "other"}]',
                )
            self.assertEqual(proc.terminate_calls, 1)
            self.assertEqual(proc.wait_calls, [3])

    def test_cdp_error_propagates_and_terminates_proc(self):
        with TemporaryDirectory() as td:
            def handler(method, params, rid):
                if method == "Page.captureScreenshot":
                    return {"id": rid, "error": {"code": -32000, "message": "Target closed"}}
                return _default_handler()(method, params, rid)
            proc = FakeProc()
            with self.assertRaises(RuntimeError) as ctx:
                _run_capture(
                    out_dir=Path(td) / "capture",
                    viewports=((1280, 800, False),),
                    cfg=GateConfig(chromium_bin="/usr/bin/chromium", slop_check=False),
                    handler=handler,
                    proc=proc,
                )
            self.assertIn("Page.captureScreenshot", str(ctx.exception))
            self.assertEqual(proc.terminate_calls, 1)


class TestFetchCssOverride(unittest.TestCase):
    def test_fetch_enable_fulfill_and_continue(self):
        with TemporaryDirectory() as td:
            css = Path(td) / "styles.css"
            css.write_text("body { color: #111; }", encoding="utf-8")
            events = [
                {"method": "Fetch.requestPaused", "params": {"requestId": 1, "request": {"url": "https://example.com/main/styles.css"}}},
                {"method": "Fetch.requestPaused", "params": {"requestId": 2, "request": {"url": "https://example.com/photo.png"}}},
            ]
            handler = _default_handler(shot_data=_png_b64())
            samples, ws, proc, _ = _run_capture(
                out_dir=Path(td) / "capture",
                viewports=((1280, 800, False),),
                cfg=GateConfig(chromium_bin="/usr/bin/chromium", slop_check=False),
                events=events,
                handler=handler,
                override_css=css,
                override_pattern="*styles.css*",
            )
            enable = [m for m in ws.sent if m.get("method") == "Fetch.enable"]
            self.assertTrue(enable, "Fetch.enable must be sent")
            self.assertEqual(enable[0]["params"]["patterns"], [{"urlPattern": "*styles.css*"}])
            fulfills = [m for m in ws.sent if m.get("method") == "Fetch.fulfillRequest"]
            self.assertEqual(len(fulfills), 1)
            self.assertEqual(fulfills[0]["params"]["requestId"], 1)
            self.assertEqual(fulfills[0]["params"]["body"], _css_b64("body { color: #111; }"))
            continue_reqs = [m for m in ws.sent if m.get("method") == "Fetch.continueRequest"]
            self.assertEqual(len(continue_reqs), 1)
            self.assertEqual(continue_reqs[0]["params"]["requestId"], 2)


class TestConsoleErrors(unittest.TestCase):
    def test_console_and_exceptions_recorded(self):
        with TemporaryDirectory() as td:
            events = [
                {"method": "Runtime.consoleAPICalled", "params": {"type": "error", "args": [
                    {"value": "err-1"},
                    {"description": "desc-2"},
                    {"unserializableValue": "unserial-3"},
                ]}},
                {"method": "Runtime.consoleAPICalled", "params": {"type": "log", "args": [{"value": "ignored"}]}},
                {"method": "Runtime.exceptionThrown", "params": {"exceptionDetails": {"exception": {"description": "Uncaught boom"}}}},
            ]
            samples, ws, proc, _ = _run_capture(
                out_dir=Path(td) / "capture",
                viewports=((1280, 800, False),),
                cfg=GateConfig(chromium_bin="/usr/bin/chromium", slop_check=False),
                events=events,
                handler=_default_handler(shot_data=_png_b64()),
            )
            s = samples[0]
            self.assertEqual(s.dom_metrics["consoleErrorCount"], 2)
            sources = [e["source"] for e in s.dom_metrics["consoleErrors"]]
            self.assertEqual(sources, ["console", "exception"])
            self.assertIn("err-1", s.dom_metrics["consoleErrors"][0]["text"])
            self.assertIn("desc-2", s.dom_metrics["consoleErrors"][0]["text"])
            self.assertIn("unserial-3", s.dom_metrics["consoleErrors"][0]["text"])
            self.assertIn("Uncaught boom", s.dom_metrics["consoleErrors"][1]["text"])


def _sweep(states, *, include_default=False):
    body = {"states": states, "include_default": include_default}
    return StateSweepConfig.from_obj(body)


class TestStateSweepActions(unittest.TestCase):
    def _capture(self, state_sweep, *, viewports=((1280, 800, False),), handler=None, events=None):
        with TemporaryDirectory() as td:
            samples, ws, proc, _ = _run_capture(
                out_dir=Path(td) / "capture",
                viewports=viewports,
                cfg=GateConfig(chromium_bin="/usr/bin/chromium", slop_check=False),
                events=events,
                handler=handler,
                state_sweep=state_sweep,
            )
        return samples, ws

    def test_click_visible_dispatches_pressed_released(self):
        sweep = _sweep([{"name": "modal", "click": "#ok", "settle_ms": 5}])
        samples, ws = self._capture(sweep)
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0].dom_metrics.get("stateName"), "modal")
        mouse = [m for m in ws.sent if m.get("method") == "Input.dispatchMouseEvent"]
        self.assertEqual([m["params"]["type"] for m in mouse], ["mousePressed", "mouseReleased"])
        self.assertTrue(all(m["params"]["button"] == "left" for m in mouse))

    def test_click_missing_required_records_error(self):
        sweep = _sweep([{"name": "modal", "click": "#missing", "settle_ms": 5}])
        handler = _default_handler(loc={"found": False}, shot_data=_png_b64())
        samples, _ = self._capture(sweep, handler=handler)
        self.assertEqual(len(samples), 1)
        self.assertIn("Element not found for click: #missing", samples[0].dom_metrics["stateActionError"])

    def test_click_hidden_optional_skipped(self):
        sweep = _sweep([{"name": "modal", "click": "#el", "optional": True, "settle_ms": 5}])
        handler = _default_handler(loc={"found": True, "visible": False}, shot_data=_png_b64())
        samples, _ = self._capture(sweep, handler=handler)
        self.assertEqual(len(samples), 0, "optional hidden state must be skipped")

    def test_hotkey_dispatches_raw_key_down_char_key_up(self):
        sweep = _sweep([{"name": "kbd", "hotkey": "Enter", "focus": "#input", "settle_ms": 5}])
        samples, ws = self._capture(sweep)
        self.assertEqual(len(samples), 1)
        key_events = [m for m in ws.sent if m.get("method") == "Input.dispatchKeyEvent"]
        self.assertEqual([m["params"]["type"] for m in key_events], ["rawKeyDown", "char", "keyUp"])
        self.assertEqual(key_events[0]["params"]["key"], "Enter")
        self.assertEqual(key_events[0]["params"]["unmodifiedText"], "\r")
        self.assertEqual(key_events[1]["params"]["text"], "\r")
        focus = [m for m in ws.sent if m.get("method") == "Runtime.evaluate" and "#input" in str(m.get("params", {}).get("expression", ""))]
        self.assertTrue(focus, "focus selector query must be sent")

    def test_scroll_to_found_and_missing(self):
        sweep = _sweep([{"name": "s", "scroll_to": "#el", "settle_ms": 5}])
        samples, _ = self._capture(sweep)
        self.assertEqual(len(samples), 1)
        self.assertNotIn("stateActionError", samples[0].dom_metrics)

        sweep2 = _sweep([{"name": "s2", "scroll_to": "#missing", "settle_ms": 5}])

        def scroll_missing_handler(method, params, rid):
            if method == "Runtime.evaluate" and "scrollIntoView" in str(params.get("expression", "")):
                return _eval_ok(rid, False)
            return _default_handler(shot_data=_png_b64())(method, params, rid)

        samples, _ = self._capture(sweep2, handler=scroll_missing_handler)
        self.assertEqual(len(samples), 1)
        self.assertIn("Element not found for scroll_to: #missing", samples[0].dom_metrics["stateActionError"])

    def test_wait_for_selector_expr_and_timeout(self):
        attempts = {"n": 0}

        def wait_on_second_try():
            attempts["n"] += 1
            return attempts["n"] >= 2

        sweep = _sweep([{"name": "s", "wait_for": "#el", "wait_timeout_ms": 200, "settle_ms": 5}])
        samples, _ = self._capture(sweep, handler=_default_handler(wait_for_result=wait_on_second_try, shot_data=_png_b64()))
        self.assertEqual(len(samples), 1)
        self.assertGreaterEqual(attempts["n"], 2)
        self.assertNotIn("stateActionError", samples[0].dom_metrics)

        sweep2 = _sweep([{"name": "s", "wait_for_expr": "Boolean(true)", "settle_ms": 5}])
        samples, _ = self._capture(sweep2)
        self.assertEqual(len(samples), 1)

        sweep3 = _sweep([{"name": "s", "wait_for": "#slow", "wait_timeout_ms": 50, "settle_ms": 5}])
        handler = _default_handler(wait_for_result=False, shot_data=_png_b64())
        samples, _ = self._capture(sweep3, handler=handler)
        self.assertEqual(len(samples), 1)
        self.assertIn("Timed out", samples[0].dom_metrics["stateActionError"])

        sweep4 = _sweep([{"name": "opt-slow", "wait_for": "#slow", "wait_timeout_ms": 50, "optional": True, "settle_ms": 5}])
        samples, _ = self._capture(sweep4, handler=handler)
        self.assertEqual(len(samples), 0)

    def test_eval_and_sleep_actions(self):
        sweep = _sweep([{"name": "combo", "actions": [{"action": "eval", "expr": "Boolean(true)"}, {"action": "sleep", "ms": 10}], "settle_ms": 5}])
        samples, _ = self._capture(sweep)
        self.assertEqual(len(samples), 1)
        self.assertNotIn("stateActionError", samples[0].dom_metrics)

    def test_viewports_filter_and_teardown(self):
        sweep = _sweep([{
            "name": "s1",
            "click": "#el",
            "viewports": ["390x844"],
            "close_key": "Escape",
            "close_click": "#close",
            "close_actions": [{"action": "eval", "expr": "window.__cleanup = true"}],
            "settle_ms": 5,
        }])
        samples, ws = self._capture(sweep, viewports=((390, 844, True), (1280, 800, False)))
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0].viewport, (390, 844))
        key_events = [m for m in ws.sent if m.get("method") == "Input.dispatchKeyEvent"]
        self.assertTrue(any(m["params"].get("key") == "Escape" for m in key_events), "close_key Escape must be dispatched")
        close_click = [m for m in ws.sent if m.get("method") == "Runtime.evaluate" and "#close" in str(m.get("params", {}).get("expression", ""))]
        self.assertTrue(close_click, "close_click selector must be evaluated")
        cleanup_eval = [m for m in ws.sent if m.get("method") == "Runtime.evaluate" and "window.__cleanup" in str(m.get("params", {}).get("expression", ""))]
        self.assertTrue(cleanup_eval, "close_actions must be executed during teardown")


class TestRuntimeInvariants(unittest.TestCase):
    def test_errors_recorded_cleanly(self):
        rt = RuntimeChecksConfig.from_dict({"rules": ["dom_churn", "scroll_stability", "event_idempotency"]})

        def dom_churn_raiser(rid):
            return {"id": rid, "result": {"exceptionDetails": {"text": "churn boom"}}}

        def idemp_non_dict(rid):
            return _eval_ok(rid, "not-a-dict")

        handler = _default_handler(dom_churn=dom_churn_raiser, scroll_stab={"rule": RULE_SCROLL_STABILITY, "verdict": "PASS", "violationCount": 0}, idemp=idemp_non_dict, shot_data=_png_b64())
        with TemporaryDirectory() as td:
            samples, ws, proc, _ = _run_capture(
                out_dir=Path(td) / "capture",
                viewports=((1280, 800, False),),
                cfg=GateConfig(chromium_bin="/usr/bin/chromium", slop_check=False),
                events=None,
                handler=handler,
                runtime_checks=rt,
            )
        s = samples[0]
        rt_metrics = s.dom_metrics["runtimeInvariants"]
        self.assertEqual(rt_metrics[RULE_DOM_CHURN]["verdict"], "FAIL")
        self.assertIn("churn boom", rt_metrics[RULE_DOM_CHURN].get("error", ""))
        self.assertEqual(rt_metrics[RULE_SCROLL_STABILITY]["verdict"], "PASS")
        self.assertEqual(rt_metrics[RULE_EVENT_IDEMPOTENCY]["verdict"], "FAIL")
        self.assertEqual(rt_metrics[RULE_EVENT_IDEMPOTENCY]["error"], "Invalid probe result")

    def test_slop_probe_merged_and_resilient_to_exception(self):
        with TemporaryDirectory() as td:
            samples, _, _, _ = _run_capture(
                out_dir=Path(td) / "slop_ok",
                viewports=((1280, 800, False),),
                cfg=GateConfig(chromium_bin="/usr/bin/chromium", slop_check=True),
                handler=_default_handler(slop={"slopCount": 2, "slopFlags": ["neon-glow"]}, shot_data=_png_b64()),
            )
            self.assertEqual(samples[0].dom_metrics["slopCount"], 2)
            self.assertEqual(samples[0].dom_metrics["slopFlags"], ["neon-glow"])

            def slop_boom(rid):
                return {"id": rid, "error": {"code": -32000, "message": "slop fail"}}

            samples_err, _, _, _ = _run_capture(
                out_dir=Path(td) / "slop_err",
                viewports=((1280, 800, False),),
                cfg=GateConfig(chromium_bin="/usr/bin/chromium", slop_check=True),
                handler=_default_handler(slop=slop_boom, shot_data=_png_b64()),
            )
            self.assertEqual(len(samples_err), 1)
            self.assertNotIn("slopCount", samples_err[0].dom_metrics)


class TestMultiViewportAndClickSelectors(unittest.TestCase):
    def test_second_viewport_metrics_and_state_action_ms(self):
        handler = _default_handler(shot_data=_png_b64())
        with TemporaryDirectory() as td:
            samples, ws, proc, _ = _run_capture(
                out_dir=Path(td) / "capture",
                viewports=((390, 844, True), (1280, 800, False)),
                cfg=GateConfig(chromium_bin="/usr/bin/chromium", slop_check=False),
                events=None,
                handler=handler,
                click_selectors=[("chat", "#chat")],
            )
        self.assertEqual(len(samples), 2)
        self.assertEqual(samples[0].slug, "01-chat-390x844")
        self.assertEqual(samples[0].viewport, (390, 844))
        self.assertEqual(samples[1].slug, "02-chat-1280x800")
        self.assertEqual(samples[1].viewport, (1280, 800))
        emulator = [m for m in ws.sent if m.get("method") == "Emulation.setDeviceMetricsOverride"]
        self.assertEqual(len(emulator), 2)
        flush_msgs = [m for m in ws.sent if m.get("method") == "Runtime.evaluate" and "__uiGatePerfFlush" in str(m.get("params", {}).get("expression", ""))]
        self.assertTrue(flush_msgs, "CLS reset flush must be sent for the second viewport")
        self.assertIsNotNone(samples[0].dom_metrics.get("stateActionMs"))
        self.assertIsNotNone(samples[1].dom_metrics.get("stateActionMs"))
        self.assertTrue(any(m.get("method") == "Runtime.evaluate" and "#chat" in str(m.get("params", {}).get("expression", "")) for m in ws.sent))


class TestAuthQueryOnNavigate(unittest.TestCase):
    def test_auth_applied_to_navigate(self):
        with TemporaryDirectory() as td:
            tok = "example-placeholder-token"
            cfg = GateConfig(
                chromium_bin="/usr/bin/chromium",
                slop_check=False,
                auth_query_param="session_id",
                auth_token=tok,
            )
            samples, ws, proc, _ = _run_capture(
                out_dir=Path(td) / "capture",
                viewports=((1280, 800, False),),
                cfg=cfg,
                handler=_default_handler(shot_data=_png_b64()),
                url="https://example.com/page",
            )
            nav = [m for m in ws.sent if m.get("method") == "Page.navigate"]
            self.assertEqual(len(nav), 1)
            self.assertIn(f"session_id={tok}", nav[0]["params"]["url"])


if __name__ == "__main__":
    unittest.main()
