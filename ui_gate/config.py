"""12-Factor environment-driven configuration for ui-gate (zero hardcoded hosts/paths)."""
from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path


def _xdg_cache_dir() -> Path:
    raw = os.environ.get("XDG_CACHE_HOME")
    base = Path(raw) if raw else Path.home() / ".cache"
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


def _env_str(name: str, default: str = "", *, strip: bool = False) -> Callable[[], str]:
    def _read() -> str:
        val = os.environ.get(name, default)
        return val.strip() if strip else val

    return _read


def _env_int(name: str, default: str) -> Callable[[], int]:
    return lambda: int(os.environ.get(name, default))


def _env_float(name: str, default: str) -> Callable[[], float]:
    return lambda: float(os.environ.get(name, default))


def _env_bool(name: str, *, default: bool = False) -> Callable[[], bool]:
    if default:
        return lambda: os.environ.get(name, "1").strip().lower() not in ("0", "false", "no", "off")
    return lambda: os.environ.get(name, "0").strip().lower() in ("1", "true", "yes")


@dataclass(frozen=True)
class GateConfig:
    # Browser capture
    chromium_bin: str = field(default_factory=_detect_chromium)
    work_dir: Path = field(default_factory=_xdg_cache_dir)
    max_image_dim: int = field(default_factory=_env_int("UI_GATE_MAX_DIM", "1024"))
    auth_header: str = field(default_factory=_env_str("UI_GATE_AUTH_HEADER"))
    auth_query_param: str = field(default_factory=_env_str("UI_GATE_AUTH_QUERY_PARAM"))
    auth_token: str = field(default_factory=_env_str("UI_GATE_AUTH_TOKEN"))

    # Tier 1 thresholds
    min_touch_px: int = field(default_factory=_env_int("UI_GATE_MIN_TOUCH_PX", "44"))
    hard_min_touch_px: int = field(default_factory=_env_int("UI_GATE_HARD_MIN_TOUCH_PX", "24"))
    min_apca_body_lc: int = field(default_factory=_env_int("UI_GATE_MIN_APCA_BODY_LC", "60"))
    min_apca_large_lc: int = field(default_factory=_env_int("UI_GATE_MIN_APCA_LARGE_LC", "45"))
    min_modal_apca_body_lc: int = field(default_factory=_env_int("UI_GATE_MIN_MODAL_APCA_BODY_LC", "45"))
    min_modal_apca_large_lc: int = field(default_factory=_env_int("UI_GATE_MIN_MODAL_APCA_LARGE_LC", "35"))
    min_modal_opacity: float = field(default_factory=_env_float("UI_GATE_MIN_MODAL_OPACITY", "0.90"))
    min_modal_bg_alpha: float = field(default_factory=_env_float("UI_GATE_MIN_MODAL_BG_ALPHA", "0.88"))
    min_modal_backdrop_alpha: float = field(default_factory=_env_float("UI_GATE_MIN_MODAL_BACKDROP_ALPHA", "0.35"))
    vertical_clip_tolerance_px: int = field(default_factory=_env_int("UI_GATE_VERTICAL_CLIP_TOLERANCE_PX", "1"))
    horizontal_clip_tolerance_px: int = field(default_factory=_env_int("UI_GATE_HORIZONTAL_CLIP_TOLERANCE_PX", "2"))
    max_overlap_area_px: int = field(default_factory=_env_int("UI_GATE_MAX_OVERLAP_PX", "16"))
    allow_emojis: bool = field(default_factory=_env_bool("UI_GATE_ALLOW_EMOJIS", default=False))
    emoji_ignore_selector: str = field(default_factory=_env_str("UI_GATE_EMOJI_IGNORE_SELECTOR", strip=True))
    max_console_errors: int = field(default_factory=_env_int("UI_GATE_MAX_CONSOLE_ERRORS", "0"))

    # Tier 1 deterministic CDP latency, CLS, 5-state coverage & generic-AI-slop guardrails
    max_cls: float = field(default_factory=_env_float("UI_GATE_MAX_CLS", "0.10"))
    max_cls_delta: float = field(default_factory=_env_float("UI_GATE_MAX_CLS_DELTA", "0.05"))
    max_load_ms: float = field(default_factory=_env_float("UI_GATE_MAX_LOAD_MS", "5000"))
    max_fcp_ms: float = field(default_factory=_env_float("UI_GATE_MAX_FCP_MS", "1800"))
    max_action_ms: float = field(default_factory=_env_float("UI_GATE_MAX_ACTION_MS", "1000"))
    slop_check: bool = field(default_factory=_env_bool("UI_GATE_SLOP_CHECK", default=True))
    max_slop_flags: int = field(default_factory=_env_int("UI_GATE_MAX_SLOP_FLAGS", "0"))
    slop_ignore_selector: str = field(default_factory=_env_str("UI_GATE_SLOP_IGNORE_SELECTOR", strip=True))
    max_gradient_text: int = field(default_factory=_env_int("UI_GATE_MAX_GRADIENT_TEXT", "0"))
    max_neon_glows: int = field(default_factory=_env_int("UI_GATE_MAX_NEON_GLOWS", "0"))
    max_glass_surfaces: int = field(default_factory=_env_int("UI_GATE_MAX_GLASS_SURFACES", "3"))
    max_nested_boxes: int = field(default_factory=_env_int("UI_GATE_MAX_NESTED_BOXES", "4"))
    max_badge_cluster: int = field(default_factory=_env_int("UI_GATE_MAX_BADGE_CLUSTER", "6"))
    max_font_families: int = field(default_factory=_env_int("UI_GATE_MAX_FONT_FAMILIES", "3"))
    max_non_composited_animations: int = field(default_factory=_env_int("UI_GATE_MAX_NON_COMPOSITED_ANIMATIONS", "0"))
    require_five_states: bool = field(default_factory=_env_bool("UI_GATE_REQUIRE_FIVE_STATES", default=False))
    required_states: str = field(default_factory=_env_str("UI_GATE_REQUIRED_STATES", strip=True))
    strict_merge_gate: bool = field(default_factory=_env_bool("UI_GATE_STRICT", default=False))

    # Tier 1 deterministic runtime invariants (scroll stability, DOM churn, event idempotency)
    runtime_checks: str = field(default_factory=_env_str("UI_GATE_RUNTIME_CHECKS", strip=True))
    scroll_tolerance_px: float = field(default_factory=_env_float("UI_GATE_SCROLL_TOLERANCE_PX", "2"))
    scroll_target_px: int = field(default_factory=_env_int("UI_GATE_SCROLL_TARGET_PX", "300"))
    poll_ticks: int = field(default_factory=_env_int("UI_GATE_POLL_TICKS", "2"))
    poll_tick_ms: int = field(default_factory=_env_int("UI_GATE_POLL_TICK_MS", "350"))
    poll_trigger_expr: str = field(default_factory=_env_str("UI_GATE_POLL_TRIGGER_EXPR", strip=True))
    max_dom_churn: int = field(default_factory=_env_int("UI_GATE_MAX_DOM_CHURN", "0"))
    dom_churn_ignore_selector: str = field(default_factory=_env_str("UI_GATE_DOM_CHURN_IGNORE_SELECTOR", strip=True))
    idempotency_paste_selector: str = field(default_factory=_env_str("UI_GATE_IDEMPOTENCY_PASTE_SELECTOR", strip=True))
    idempotency_attachment_selector: str = field(
        default_factory=_env_str("UI_GATE_IDEMPOTENCY_ATTACHMENT_SELECTOR", strip=True)
    )
    idempotency_click_selector: str = field(default_factory=_env_str("UI_GATE_IDEMPOTENCY_CLICK_SELECTOR", strip=True))

    # Tier 3 System-One (/v1/systemone) endpoint & selective abstention bands
    systemone_url: str = field(default_factory=_env_str("UI_GATE_SYSTEMONE_URL", "http://127.0.0.1:8082"))
    systemone_api_key: str = field(default_factory=_env_str("UI_GATE_SYSTEMONE_API_KEY"))
    systemone_timeout_s: float = field(default_factory=_env_float("UI_GATE_SYSTEMONE_TIMEOUT_S", "60"))
    pass_mean_noul: float = field(default_factory=_env_float("UI_GATE_PASS_MEAN_NOUL", "0.62"))
    pass_ship_noul: float = field(default_factory=_env_float("UI_GATE_PASS_SHIP_NOUL", "0.55"))
    fail_mean_noul: float = field(default_factory=_env_float("UI_GATE_FAIL_MEAN_NOUL", "0.40"))

    # Tier 4 System-Two OpenAI-compatible multimodal endpoint
    vlm_url: str = field(default_factory=_env_str("UI_GATE_VLM_URL"))
    vlm_model: str = field(default_factory=_env_str("UI_GATE_VLM_MODEL"))
    vlm_api_key: str = field(default_factory=_env_str("UI_GATE_VLM_API_KEY"))
    vlm_reasoning_effort: str = field(default_factory=_env_str("UI_GATE_VLM_REASONING_EFFORT", "low"))
    vlm_max_tokens: int = field(default_factory=_env_int("UI_GATE_VLM_MAX_TOKENS", "2048"))
    vlm_timeout_s: float = field(default_factory=_env_float("UI_GATE_VLM_TIMEOUT_S", "120"))

    # Optional external plugins ("pkg.mod:factory,pkg2.mod:factory")
    plugins: str = field(default_factory=_env_str("UI_GATE_PLUGINS"))

    # Optional GPU power safety guard for local Flide serving (0 = disabled)
    max_gpu_watts: float = field(default_factory=_env_float("UI_GATE_MAX_GPU_WATTS", "0"))
