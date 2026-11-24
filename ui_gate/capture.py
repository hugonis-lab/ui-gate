"""Headless Chromium CDP multi-viewport capture with optional CSS override and DOM probing."""
from __future__ import annotations

import asyncio
import base64
import json
import socket
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

from .config import GateConfig
from .core import ScreenSample
from .tiers.tier1_dom import build_tier1_dom_probe_js


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def parse_viewports(spec: str) -> list[tuple[int, int, bool]]:
    """Parse '390x844,1280x800' -> [(390, 844, True), (1280, 800, False)]."""
    out = []
    for item in (s.strip() for s in spec.split(",") if s.strip()):
        w_s, _, h_s = item.lower().partition("x")
        w, h = int(w_s), int(h_s)
        out.append((w, h, w < 900))
    return out


def _apply_auth_query(url: str, param: str, token: str) -> str:
    if not param or not token:
        return url
    parts = urllib.parse.urlsplit(url)
    qs = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
    qs = [(k, v) for k, v in qs if k != param] + [(param, token)]
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path, urllib.parse.urlencode(qs), parts.fragment))


async def _capture_async(
    url: str,
    out_dir: Path,
    cfg: GateConfig,
    viewports: list[tuple[int, int, bool]],
    click_selectors: list[tuple[str, str]],
    override_css: Path | None,
    override_pattern: str,
    settle_s: float,
) -> list[ScreenSample]:
    import websockets

    out_dir.mkdir(parents=True, exist_ok=True)
    css_b64 = base64.b64encode(override_css.read_bytes()).decode("ascii") if override_css else None
    nav_url = _apply_auth_query(url, cfg.auth_query_param, cfg.auth_token)

    port = _free_port()
    first_w, first_h, _ = viewports[0]
    proc = subprocess.Popen(
        [
            cfg.chromium_bin,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            f"--remote-debugging-port={port}",
            f"--window-size={first_w},{first_h}",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        ws_url = None
        for _ in range(50):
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

        def record_cdp_event(msg: dict) -> None:
            method = msg.get("method")
            params = msg.get("params") or {}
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
                    if len(console_errors) < 16:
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
                if len(console_errors) < 16:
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
                deadline = time.perf_counter() + duration_s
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

            await send("Page.enable")
            await send("Runtime.enable")
            await send("Network.enable")
            await send("Network.setCacheDisabled", {"cacheDisabled": True})
            if cfg.auth_header and cfg.auth_token:
                await send("Network.setExtraHTTPHeaders", {"headers": {cfg.auth_header: cfg.auth_token}})
            if css_b64 is not None:
                await send("Fetch.enable", {"patterns": [{"urlPattern": override_pattern}]})

            dpr = 2 if first_w < 900 else 1
            await send("Emulation.setDeviceMetricsOverride", {
                "width": first_w, "height": first_h, "deviceScaleFactor": dpr, "mobile": first_w < 900,
            })
            await send("Page.navigate", {"url": nav_url})
            await drain(settle_s)

            samples: list[ScreenSample] = []
            views = click_selectors or [("default", "")]
            idx = 0
            for vw, vh, is_mobile in viewports:
                await send("Emulation.setDeviceMetricsOverride", {
                    "width": vw, "height": vh, "deviceScaleFactor": 2 if is_mobile else 1, "mobile": is_mobile,
                })
                await drain(0.35)
                for tab_slug, selector in views:
                    if selector:
                        sel_js = json.dumps(selector)
                        await send("Runtime.evaluate", {"expression": f"document.querySelector({sel_js})?.click()"})
                        await drain(0.6)
                    idx += 1
                    slug = f"{idx:02d}-{tab_slug}-{vw}x{vh}"
                    label = f"{tab_slug} ({vw}x{vh})"
                    ev = await send(
                        "Runtime.evaluate",
                        {"expression": build_tier1_dom_probe_js(cfg.emoji_ignore_selector), "returnByValue": True},
                    )
                    dom_metrics = ev.get("result", {}).get("value", {}) or {}
                    dom_metrics["consoleErrorCount"] = len(console_errors)
                    dom_metrics["consoleErrors"] = list(console_errors[:10])
                    shot = await send("Page.captureScreenshot", {"format": "png"})
                    raw_path = out_dir / f"{slug}.png"
                    raw_path.write_bytes(base64.b64decode(shot["data"]))

                    with Image.open(raw_path) as im:
                        rgb = im.convert("RGB")
                        if cfg.max_image_dim > 0 and max(rgb.size) > cfg.max_image_dim:
                            rgb.thumbnail((cfg.max_image_dim, cfg.max_image_dim), Image.Resampling.LANCZOS)
                        norm_path = out_dir / f"{slug}_norm.png"
                        rgb.save(norm_path, format="PNG", compress_level=1)

                    samples.append(ScreenSample(
                        slug=slug,
                        label=label,
                        viewport=(vw, vh),
                        raw_path=raw_path,
                        norm_path=norm_path,
                        dom_metrics=dom_metrics,
                    ))
            return samples
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except Exception:
            proc.kill()


def capture_screens(
    url: str,
    out_dir: Path,
    cfg: GateConfig,
    viewports: list[tuple[int, int, bool]],
    click_selectors: list[tuple[str, str]] | None = None,
    override_css: Path | None = None,
    override_pattern: str = "*styles.css*",
    settle_s: float = 2.0,
) -> list[ScreenSample]:
    return asyncio.run(
        _capture_async(
            url=url,
            out_dir=out_dir,
            cfg=cfg,
            viewports=viewports,
            click_selectors=click_selectors or [],
            override_css=override_css,
            override_pattern=override_pattern,
            settle_s=settle_s,
        )
    )
