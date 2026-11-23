"""Tier 3: Calibrated System-One Multimodal Gate (/v1/systemone, e.g. OneJev1.6 + Flide)."""
from __future__ import annotations

import base64
import json
import statistics
import time
import urllib.request
from typing import Any

from ..core import GateContext, ScreenSample, TierResult

DEFAULT_UI_QUESTIONS: dict[str, dict[str, Any]] = {
    "clear_hierarchy": {
        "type": "noul",
        "instructions": "The UI has a clear, scannable visual hierarchy where primary focus and supporting elements are easy to distinguish.",
    },
    "legible_contrast": {
        "type": "noul",
        "instructions": "All visible text and interactive controls have strong, comfortable contrast and are easy to read without straining.",
    },
    "clean_layout": {
        "type": "noul",
        "instructions": "Elements are cleanly aligned with balanced spacing and no unintended overlaps, broken clipping, or horizontal overflow.",
    },
    "low_clutter": {
        "type": "noul",
        "instructions": "The interface has low visual clutter with restrained borders, colors, and chrome rather than chaotic noise.",
    },
    "touch_ergonomics": {
        "type": "noul",
        "instructions": "Buttons, tabs, and controls look appropriately sized and spaced for comfortable tapping or clicking.",
    },
    "ship_ready": {
        "type": "noul",
        "instructions": "This UI screenshot meets a high polish bar and is acceptable to ship to end users without blocking visual defects.",
    },
    "primary_defect": {
        "type": "choice",
        "instructions": "What is the single most prominent visual defect in this UI screenshot, if any?",
        "criteria": {
            "none": "No major visual defect; clean, legible, well-structured UI",
            "contrast_clutter": "Poor text contrast, harsh/noisy borders, or severe visual clutter",
            "overlap_overflow": "Overlapping cards/controls, broken clipping, overflow, or tiny broken targets",
            "broken_hierarchy": "Broken typography, crushed line-height, or screaming/flattened visual hierarchy",
        },
    },
    "design_quality": {
        "type": "score",
        "instructions": "Rate the overall visual design, readability, layout craft, and polish of this UI screenshot.",
        "criteria": [
            "broken or unusable",
            "poor polish with major defects",
            "acceptable functional UI",
            "clean well-crafted UI",
            "exceptional polished UI",
        ],
    },
}

NOUL_KEYS = (
    "clear_hierarchy",
    "legible_contrast",
    "clean_layout",
    "low_clutter",
    "touch_ergonomics",
    "ship_ready",
)


def classify_verdict(
    mean_noul: float,
    ship_ready: float,
    top_defect: str,
    pass_mean: float = 0.62,
    pass_ship: float = 0.55,
    fail_mean: float = 0.40,
) -> str:
    """Selective abstention decision rule over calibrated System-One probabilities."""
    if top_defect != "none" or mean_noul < fail_mean:
        return "FAIL"
    if mean_noul >= pass_mean and ship_ready >= pass_ship:
        return "PASS"
    return "ABSTAIN"


class Tier3SystemOnePlugin:
    name = "tier3_systemone"
    order = 30

    def __init__(self, questions: dict[str, dict[str, Any]] | None = None) -> None:
        self.questions = questions or DEFAULT_UI_QUESTIONS

    def run(self, sample: ScreenSample, ctx: GateContext) -> TierResult:
        cfg = ctx.config
        if not cfg.systemone_url:
            return TierResult(tier=self.name, verdict="SKIP", elapsed_ms=0.0, findings=["UI_GATE_SYSTEMONE_URL unset"])

        if ctx.media_root and sample.norm_path.is_relative_to(ctx.media_root):
            media_item: dict[str, str] = {
                "type": "image",
                "path": str(sample.norm_path.relative_to(ctx.media_root)),
            }
        else:
            b64 = base64.b64encode(sample.norm_path.read_bytes()).decode("ascii")
            media_item = {"type": "image", "data": f"data:image/png;base64,{b64}"}

        payload = {
            "state": {
                "role": "Senior UI/UX Design Gate Auditor",
                "screen_context": sample.label,
                "screenshot": "<image:1>",
            },
            "media": [media_item],
            "questions": self.questions,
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
                body = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            return TierResult(
                tier=self.name,
                verdict="SKIP",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                findings=[f"System-One endpoint unavailable: {exc}"],
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        answers = body.get("answers", {})
        nouls = {k: round(float(answers[k]["noul"]), 4) for k in NOUL_KEYS if k in answers and "noul" in answers[k]}
        mean_noul = round(statistics.mean(nouls.values()), 4) if nouls else 0.0
        ship_ready = nouls.get("ship_ready", mean_noul)
        defect_ans = answers.get("primary_defect", {})
        probs = defect_ans.get("probabilities") or {}
        top_defect = defect_ans.get("choice") or (max(probs, key=probs.get) if probs else "none")
        score_raw = answers.get("design_quality", {}).get("score")
        design_score = round(float(score_raw), 3) if score_raw is not None else None

        verdict = classify_verdict(
            mean_noul=mean_noul,
            ship_ready=ship_ready,
            top_defect=top_defect,
            pass_mean=cfg.pass_mean_noul,
            pass_ship=cfg.pass_ship_noul,
            fail_mean=cfg.fail_mean_noul,
        )
        findings: list[str] = []
        if top_defect != "none":
            findings.append(f"Primary visual defect classified as '{top_defect}'")
        if verdict == "ABSTAIN":
            findings.append(f"Borderline confidence (mean_noul={mean_noul:.3f}, ship_ready={ship_ready:.3f}); escalate to Tier 4")

        return TierResult(
            tier=self.name,
            verdict=verdict,
            elapsed_ms=elapsed_ms,
            metrics={
                "mean_noul": mean_noul,
                "ship_ready": ship_ready,
                "design_score": design_score,
                "top_defect": top_defect,
                "nouls": nouls,
            },
            findings=findings,
        )
