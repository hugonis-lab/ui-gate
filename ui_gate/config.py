"""12-Factor environment-driven configuration for ui-gate (zero hardcoded hosts/paths)."""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path


def _xdg_cache_dir() -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "ui-gate"


def _detect_chromium() -> str:
    env_bin = os.environ.get("UI_GATE_CHROMIUM_BIN")
    if env_bin:
        return env_bin
    for candidate in ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable"):
        found = shutil.which(candidate)
        if found:
            return found
    return "chromium"


@dataclass(frozen=True)
class GateConfig:
    # Browser capture
    chromium_bin: str = field(default_factory=_detect_chromium)
    work_dir: Path = field(default_factory=_xdg_cache_dir)
    max_image_dim: int = int(os.environ.get("UI_GATE_MAX_DIM", "1024"))
    auth_header: str = os.environ.get("UI_GATE_AUTH_HEADER", "")
    auth_query_param: str = os.environ.get("UI_GATE_AUTH_QUERY_PARAM", "")
    auth_token: str = os.environ.get("UI_GATE_AUTH_TOKEN", "")

    # Tier 1 thresholds
    min_touch_px: int = int(os.environ.get("UI_GATE_MIN_TOUCH_PX", "44"))
    hard_min_touch_px: int = int(os.environ.get("UI_GATE_HARD_MIN_TOUCH_PX", "24"))
    min_apca_body_lc: int = int(os.environ.get("UI_GATE_MIN_APCA_BODY_LC", "60"))
    min_apca_large_lc: int = int(os.environ.get("UI_GATE_MIN_APCA_LARGE_LC", "45"))
    min_modal_apca_body_lc: int = int(os.environ.get("UI_GATE_MIN_MODAL_APCA_BODY_LC", "45"))
    min_modal_apca_large_lc: int = int(os.environ.get("UI_GATE_MIN_MODAL_APCA_LARGE_LC", "35"))
    min_modal_opacity: float = float(os.environ.get("UI_GATE_MIN_MODAL_OPACITY", "0.90"))
    min_modal_bg_alpha: float = float(os.environ.get("UI_GATE_MIN_MODAL_BG_ALPHA", "0.88"))
    min_modal_backdrop_alpha: float = float(os.environ.get("UI_GATE_MIN_MODAL_BACKDROP_ALPHA", "0.35"))
    vertical_clip_tolerance_px: int = int(os.environ.get("UI_GATE_VERTICAL_CLIP_TOLERANCE_PX", "1"))
    horizontal_clip_tolerance_px: int = int(os.environ.get("UI_GATE_HORIZONTAL_CLIP_TOLERANCE_PX", "2"))
    max_overlap_area_px: int = int(os.environ.get("UI_GATE_MAX_OVERLAP_PX", "16"))
    allow_emojis: bool = os.environ.get("UI_GATE_ALLOW_EMOJIS", "0").strip().lower() in ("1", "true", "yes")
    emoji_ignore_selector: str = os.environ.get("UI_GATE_EMOJI_IGNORE_SELECTOR", "").strip()
    max_console_errors: int = int(os.environ.get("UI_GATE_MAX_CONSOLE_ERRORS", "0"))

    # Tier 1 deterministic runtime invariants (scroll stability, DOM churn, event idempotency)
    runtime_checks: str = field(default_factory=lambda: os.environ.get("UI_GATE_RUNTIME_CHECKS", "").strip())
    scroll_tolerance_px: float = field(default_factory=lambda: float(os.environ.get("UI_GATE_SCROLL_TOLERANCE_PX", "2")))
    scroll_target_px: int = field(default_factory=lambda: int(os.environ.get("UI_GATE_SCROLL_TARGET_PX", "300")))
    poll_ticks: int = field(default_factory=lambda: int(os.environ.get("UI_GATE_POLL_TICKS", "2")))
    poll_tick_ms: int = field(default_factory=lambda: int(os.environ.get("UI_GATE_POLL_TICK_MS", "350")))
    poll_trigger_expr: str = field(default_factory=lambda: os.environ.get("UI_GATE_POLL_TRIGGER_EXPR", "").strip())
    max_dom_churn: int = field(default_factory=lambda: int(os.environ.get("UI_GATE_MAX_DOM_CHURN", "0")))
    dom_churn_ignore_selector: str = field(default_factory=lambda: os.environ.get("UI_GATE_DOM_CHURN_IGNORE_SELECTOR", "").strip())
    idempotency_paste_selector: str = field(default_factory=lambda: os.environ.get("UI_GATE_IDEMPOTENCY_PASTE_SELECTOR", "").strip())
    idempotency_attachment_selector: str = field(default_factory=lambda: os.environ.get("UI_GATE_IDEMPOTENCY_ATTACHMENT_SELECTOR", "").strip())
    idempotency_click_selector: str = field(default_factory=lambda: os.environ.get("UI_GATE_IDEMPOTENCY_CLICK_SELECTOR", "").strip())

    # Tier 3 System-One (/v1/systemone) endpoint & selective abstention bands
    systemone_url: str = os.environ.get("UI_GATE_SYSTEMONE_URL", "http://127.0.0.1:8082")
    systemone_api_key: str = os.environ.get("UI_GATE_SYSTEMONE_API_KEY", "")
    systemone_timeout_s: float = float(os.environ.get("UI_GATE_SYSTEMONE_TIMEOUT_S", "60"))
    pass_mean_noul: float = float(os.environ.get("UI_GATE_PASS_MEAN_NOUL", "0.62"))
    pass_ship_noul: float = float(os.environ.get("UI_GATE_PASS_SHIP_NOUL", "0.55"))
    fail_mean_noul: float = float(os.environ.get("UI_GATE_FAIL_MEAN_NOUL", "0.40"))

    # Tier 4 System-Two OpenAI-compatible multimodal endpoint
    vlm_url: str = os.environ.get("UI_GATE_VLM_URL", "")
    vlm_model: str = os.environ.get("UI_GATE_VLM_MODEL", "")
    vlm_api_key: str = os.environ.get("UI_GATE_VLM_API_KEY", "")
    vlm_reasoning_effort: str = os.environ.get("UI_GATE_VLM_REASONING_EFFORT", "low")
    vlm_max_tokens: int = int(os.environ.get("UI_GATE_VLM_MAX_TOKENS", "2048"))
    vlm_timeout_s: float = float(os.environ.get("UI_GATE_VLM_TIMEOUT_S", "120"))

    # Optional external plugins ("pkg.mod:factory,pkg2.mod:factory")
    plugins: str = os.environ.get("UI_GATE_PLUGINS", "")

    # Optional GPU power safety guard for local Flide serving (0 = disabled)
    max_gpu_watts: float = float(os.environ.get("UI_GATE_MAX_GPU_WATTS", "0"))
