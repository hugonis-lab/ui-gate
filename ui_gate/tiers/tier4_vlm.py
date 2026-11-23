"""Tier 4: System-Two Multimodal VLM Sign-Off & Position-Swapped Pairwise Judge."""
from __future__ import annotations

import base64
import json
import time
import urllib.request
from pathlib import Path
from typing import Any

from ..config import GateConfig
from ..core import GateContext, ScreenSample, TierResult


def _strip_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else s[3:]
        if "```" in s:
            s = s.rsplit("```", 1)[0]
    return s.strip()


def _call_openai_vlm(cfg: GateConfig, content: list[dict[str, Any]]) -> tuple[float, dict[str, Any]]:
    payload: dict[str, Any] = {
        "model": cfg.vlm_model,
        "temperature": 1.0,
        "top_p": 0.95,
        "max_tokens": cfg.vlm_max_tokens,
        "messages": [{"role": "user", "content": content}],
    }
    if cfg.vlm_reasoning_effort:
        payload["reasoning_effort"] = cfg.vlm_reasoning_effort

    headers = {"Content-Type": "application/json"}
    if cfg.vlm_api_key:
        headers["Authorization"] = f"Bearer {cfg.vlm_api_key}"

    url = cfg.vlm_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=cfg.vlm_timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    raw_txt = body["choices"][0]["message"].get("content") or ""
    cleaned = _strip_fences(raw_txt)
    try:
        return elapsed_ms, json.loads(cleaned)
    except Exception:
        return elapsed_ms, {"raw": cleaned[:400]}


def judge_pairwise(
    cfg: GateConfig,
    label: str,
    before_png: Path,
    after_png: Path,
) -> dict[str, Any]:
    """Position-swapped pairwise judging ([Before, After] and [After, Before]) to eliminate position bias."""
    if not cfg.vlm_url or not cfg.vlm_model:
        raise RuntimeError("UI_GATE_VLM_URL and UI_GATE_VLM_MODEL must be set for Tier 4 pairwise judging")

    b_b64 = base64.b64encode(before_png.read_bytes()).decode("ascii")
    a_b64 = base64.b64encode(after_png.read_bytes()).decode("ascii")
    prompt = (
        f"Compare two UI screenshots of '{label}' (Image A vs Image B) on visual legibility, "
        "APCA contrast, touch target ergonomics, layout balance, and freedom from overlaps/clutter.\n"
        'Return ONLY raw JSON (no fences): {"winner": "A"|"B"|"TIE", "reason": "1 concise sentence"}'
    )

    def _ask(i1: str, i2: str) -> tuple[float, dict[str, Any]]:
        return _call_openai_vlm(
            cfg,
            [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{i1}"}},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{i2}"}},
            ],
        )

    ms1, r1 = _ask(b_b64, a_b64)
    ms2, r2 = _ask(a_b64, b_b64)
    w1 = "AFTER" if r1.get("winner") == "B" else ("BEFORE" if r1.get("winner") == "A" else str(r1.get("winner", "ERR")))
    w2 = "AFTER" if r2.get("winner") == "A" else ("BEFORE" if r2.get("winner") == "B" else str(r2.get("winner", "ERR")))
    consensus = w1 if w1 == w2 else "SPLIT/TIE"
    return {
        "label": label,
        "consensus": consensus,
        "pass1_before_after": w1,
        "pass2_after_before": w2,
        "elapsed_ms": round(ms1 + ms2, 1),
        "r1": r1,
        "r2": r2,
    }


class Tier4VlmPlugin:
    """Runs on every screen in mode='signoff', or selectively on Tier 3 ABSTAIN/FAIL in mode='fast'."""
    name = "tier4_vlm"
    order = 40

    def run(self, sample: ScreenSample, ctx: GateContext) -> TierResult:
        cfg = ctx.config
        if not cfg.vlm_url or not cfg.vlm_model:
            return TierResult(tier=self.name, verdict="SKIP", elapsed_ms=0.0, findings=["UI_GATE_VLM_URL/MODEL unset"])

        t3 = sample.tier_results.get("tier3_systemone")
        if ctx.mode != "signoff" and t3 is not None and t3.verdict == "PASS":
            return TierResult(tier=self.name, verdict="SKIP", elapsed_ms=0.0, findings=["Tier 3 PASS (fast mode)"])

        t1 = sample.tier_results.get("tier1_dom")
        b64 = base64.b64encode(sample.norm_path.read_bytes()).decode("ascii")
        prompt = (
            "You are performing a final Tier-4 pre-commit UI/UX design sign-off pass.\n"
            f"Screen: {sample.label}\n"
            f"Tier-1 deterministic DOM telemetry: {json.dumps(t1.metrics if t1 else {})}\n"
            f"Tier-3 System-One calibrated probabilities: {json.dumps(t3.metrics if t3 else {})}\n\n"
            "Inspect the screenshot against UI first principles (visual hierarchy, Gestalt grouping, "
            "Fitts touch ergonomics, APCA legibility, data-ink ratio, optical alignment, and zero emojis "
            "in user-facing UI chrome — flag any rendered emoji glyph as REQUEST_CHANGES in favor of "
            "crisp monochrome SVG icons or plain typography).\n"
            "Return ONLY valid raw JSON (no markdown fences) with keys:\n"
            '  "signoff": "APPROVE" | "APPROVE_WITH_NITS" | "REQUEST_CHANGES",\n'
            '  "score_10": number (1-10),\n'
            '  "strengths": [up to 2 short strings],\n'
            '  "issues": [up to 3 concrete localized defects with specific UI elements & suggested CSS/layout fix]\n'
        )
        try:
            elapsed_ms, parsed = _call_openai_vlm(
                cfg,
                [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            )
        except Exception as exc:
            return TierResult(tier=self.name, verdict="SKIP", elapsed_ms=0.0, findings=[f"Tier 4 VLM error: {exc}"])

        signoff = str(parsed.get("signoff", "APPROVE_WITH_NITS"))
        verdict = "FAIL" if signoff == "REQUEST_CHANGES" else "PASS"
        findings = [str(x) for x in (parsed.get("issues") or [])]
        return TierResult(
            tier=self.name,
            verdict=verdict,
            elapsed_ms=elapsed_ms,
            metrics={
                "signoff": signoff,
                "score_10": parsed.get("score_10"),
                "strengths": parsed.get("strengths") or [],
            },
            findings=findings,
        )
