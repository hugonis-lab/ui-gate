"""Direct unit tests for ui_gate.config (instantiation-time env reads & defaults)."""
from __future__ import annotations

import dataclasses
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from ui_gate.config import GateConfig, _detect_chromium, _xdg_cache_dir

# Exhaustive mapping of every env-backed GateConfig field (excluding chromium_bin and work_dir,
# which have dedicated fallback logic tested separately) to:
#   (env_var_name, expected_default, override_env_value, expected_override_value)
_ENV_FIELD_CASES: dict[str, tuple[str, object, str, object]] = {
    # Browser capture
    "max_image_dim": ("UI_GATE_MAX_DIM", 1024, "2048", 2048),
    "auth_header": ("UI_GATE_AUTH_HEADER", "", "X-Test-Auth", "X-Test-Auth"),
    "auth_query_param": ("UI_GATE_AUTH_QUERY_PARAM", "", "token", "token"),
    "auth_token": ("UI_GATE_AUTH_TOKEN", "", "demo-token-val", "demo-token-val"),
    # Tier 1 thresholds
    "min_touch_px": ("UI_GATE_MIN_TOUCH_PX", 44, "48", 48),
    "hard_min_touch_px": ("UI_GATE_HARD_MIN_TOUCH_PX", 24, "32", 32),
    "min_apca_body_lc": ("UI_GATE_MIN_APCA_BODY_LC", 60, "75", 75),
    "min_apca_large_lc": ("UI_GATE_MIN_APCA_LARGE_LC", 45, "50", 50),
    "min_modal_apca_body_lc": ("UI_GATE_MIN_MODAL_APCA_BODY_LC", 45, "55", 55),
    "min_modal_apca_large_lc": ("UI_GATE_MIN_MODAL_APCA_LARGE_LC", 35, "40", 40),
    "min_modal_opacity": ("UI_GATE_MIN_MODAL_OPACITY", 0.90, "0.95", 0.95),
    "min_modal_bg_alpha": ("UI_GATE_MIN_MODAL_BG_ALPHA", 0.88, "0.92", 0.92),
    "min_modal_backdrop_alpha": ("UI_GATE_MIN_MODAL_BACKDROP_ALPHA", 0.35, "0.50", 0.50),
    "vertical_clip_tolerance_px": ("UI_GATE_VERTICAL_CLIP_TOLERANCE_PX", 1, "4", 4),
    "horizontal_clip_tolerance_px": ("UI_GATE_HORIZONTAL_CLIP_TOLERANCE_PX", 2, "6", 6),
    "max_overlap_area_px": ("UI_GATE_MAX_OVERLAP_PX", 16, "32", 32),
    "allow_emojis": ("UI_GATE_ALLOW_EMOJIS", False, "1", True),
    "emoji_ignore_selector": ("UI_GATE_EMOJI_IGNORE_SELECTOR", "", "  .user-content  ", ".user-content"),
    "max_console_errors": ("UI_GATE_MAX_CONSOLE_ERRORS", 0, "3", 3),
    # Tier 1 CDP latency, CLS, 5-state coverage & slop guardrails
    "max_cls": ("UI_GATE_MAX_CLS", 0.10, "0.25", 0.25),
    "max_cls_delta": ("UI_GATE_MAX_CLS_DELTA", 0.05, "0.12", 0.12),
    "max_load_ms": ("UI_GATE_MAX_LOAD_MS", 5000.0, "3000", 3000.0),
    "max_fcp_ms": ("UI_GATE_MAX_FCP_MS", 1800.0, "1200", 1200.0),
    "max_action_ms": ("UI_GATE_MAX_ACTION_MS", 1000.0, "450", 450.0),
    "slop_check": ("UI_GATE_SLOP_CHECK", True, "0", False),
    "max_slop_flags": ("UI_GATE_MAX_SLOP_FLAGS", 0, "2", 2),
    "slop_ignore_selector": ("UI_GATE_SLOP_IGNORE_SELECTOR", "", " .hero ", ".hero"),
    "max_gradient_text": ("UI_GATE_MAX_GRADIENT_TEXT", 0, "1", 1),
    "max_neon_glows": ("UI_GATE_MAX_NEON_GLOWS", 0, "2", 2),
    "max_glass_surfaces": ("UI_GATE_MAX_GLASS_SURFACES", 3, "5", 5),
    "max_nested_boxes": ("UI_GATE_MAX_NESTED_BOXES", 4, "6", 6),
    "max_badge_cluster": ("UI_GATE_MAX_BADGE_CLUSTER", 6, "8", 8),
    "max_font_families": ("UI_GATE_MAX_FONT_FAMILIES", 3, "4", 4),
    "max_non_composited_animations": ("UI_GATE_MAX_NON_COMPOSITED_ANIMATIONS", 0, "2", 2),
    "require_five_states": ("UI_GATE_REQUIRE_FIVE_STATES", False, "true", True),
    "required_states": ("UI_GATE_REQUIRED_STATES", "", " empty,error ", "empty,error"),
    "strict_merge_gate": ("UI_GATE_STRICT", False, "yes", True),
    # Tier 1 runtime invariants
    "runtime_checks": ("UI_GATE_RUNTIME_CHECKS", "", " scroll,churn ", "scroll,churn"),
    "scroll_tolerance_px": ("UI_GATE_SCROLL_TOLERANCE_PX", 2.0, "5.5", 5.5),
    "scroll_target_px": ("UI_GATE_SCROLL_TARGET_PX", 300, "600", 600),
    "poll_ticks": ("UI_GATE_POLL_TICKS", 2, "4", 4),
    "poll_tick_ms": ("UI_GATE_POLL_TICK_MS", 350, "500", 500),
    "poll_trigger_expr": ("UI_GATE_POLL_TRIGGER_EXPR", "", " window.tick() ", "window.tick()"),
    "max_dom_churn": ("UI_GATE_MAX_DOM_CHURN", 0, "5", 5),
    "dom_churn_ignore_selector": ("UI_GATE_DOM_CHURN_IGNORE_SELECTOR", "", " .clock ", ".clock"),
    "idempotency_paste_selector": ("UI_GATE_IDEMPOTENCY_PASTE_SELECTOR", "", " textarea ", "textarea"),
    "idempotency_attachment_selector": ("UI_GATE_IDEMPOTENCY_ATTACHMENT_SELECTOR", "", " .attach ", ".attach"),
    "idempotency_click_selector": ("UI_GATE_IDEMPOTENCY_CLICK_SELECTOR", "", " button.send ", "button.send"),
    # Tier 3 System-One
    "systemone_url": ("UI_GATE_SYSTEMONE_URL", "http://127.0.0.1:8082", "http://127.0.0.1:9099", "http://127.0.0.1:9099"),
    "systemone_api_key": ("UI_GATE_SYSTEMONE_API_KEY", "", "s1-test-key", "s1-test-key"),
    "systemone_timeout_s": ("UI_GATE_SYSTEMONE_TIMEOUT_S", 60.0, "15.5", 15.5),
    "pass_mean_noul": ("UI_GATE_PASS_MEAN_NOUL", 0.62, "0.70", 0.70),
    "pass_ship_noul": ("UI_GATE_PASS_SHIP_NOUL", 0.55, "0.60", 0.60),
    "fail_mean_noul": ("UI_GATE_FAIL_MEAN_NOUL", 0.40, "0.35", 0.35),
    # Tier 4 VLM
    "vlm_url": ("UI_GATE_VLM_URL", "", "http://127.0.0.1:8083/v1", "http://127.0.0.1:8083/v1"),
    "vlm_model": ("UI_GATE_VLM_MODEL", "", "test-vision-model", "test-vision-model"),
    "vlm_api_key": ("UI_GATE_VLM_API_KEY", "", "vlm-test-key", "vlm-test-key"),
    "vlm_reasoning_effort": ("UI_GATE_VLM_REASONING_EFFORT", "low", "high", "high"),
    "vlm_max_tokens": ("UI_GATE_VLM_MAX_TOKENS", 2048, "4096", 4096),
    "vlm_timeout_s": ("UI_GATE_VLM_TIMEOUT_S", 120.0, "45.0", 45.0),
    # Plugins & GPU safety guard
    "plugins": ("UI_GATE_PLUGINS", "", "pkg.mod:factory", "pkg.mod:factory"),
    "max_gpu_watts": ("UI_GATE_MAX_GPU_WATTS", 0.0, "185.0", 185.0),
}


class TestGateConfigInstantiationTimeEnv(unittest.TestCase):
    def test_every_field_uses_default_factory_not_import_time_default(self) -> None:
        fields = dataclasses.fields(GateConfig)
        self.assertGreater(len(fields), 0)
        for f in fields:
            with self.subTest(field=f.name):
                self.assertIs(
                    f.default,
                    dataclasses.MISSING,
                    f"GateConfig.{f.name} has a class-body default instead of default_factory",
                )
                self.assertIsNot(
                    f.default_factory,
                    dataclasses.MISSING,
                    f"GateConfig.{f.name} must define a default_factory",
                )

    def test_case_table_covers_all_gate_config_fields(self) -> None:
        all_field_names = {f.name for f in dataclasses.fields(GateConfig)}
        covered = set(_ENV_FIELD_CASES) | {"chromium_bin", "work_dir"}
        self.assertEqual(covered, all_field_names)

    def test_all_env_fields_reread_after_import_and_revert_when_cleared(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            default_cfg = GateConfig()

        for field_name, (_env_name, expected_default, _override_raw, _expected_override) in _ENV_FIELD_CASES.items():
            with self.subTest(phase="default", field=field_name):
                self.assertEqual(getattr(default_cfg, field_name), expected_default)

        override_env = {env_name: override_raw for env_name, _d, override_raw, _e in _ENV_FIELD_CASES.values()}
        with mock.patch.dict(os.environ, override_env, clear=True):
            overridden_cfg = GateConfig()

        for field_name, (_env_name, _expected_default, _override_raw, expected_override) in _ENV_FIELD_CASES.items():
            with self.subTest(phase="override", field=field_name):
                self.assertEqual(getattr(overridden_cfg, field_name), expected_override)

        # Ensure subsequent instantiation sees reverted environment (no hidden caching).
        with mock.patch.dict(os.environ, {}, clear=True):
            reverted_cfg = GateConfig()

        for field_name, (_env_name, expected_default, _override_raw, _expected_override) in _ENV_FIELD_CASES.items():
            with self.subTest(phase="reverted", field=field_name):
                self.assertEqual(getattr(reverted_cfg, field_name), expected_default)

    def test_bool_env_parsing_variants(self) -> None:
        for raw in ("1", "true", "TRUE", " yes ", "Yes"):
            with mock.patch.dict(os.environ, {"UI_GATE_ALLOW_EMOJIS": raw}, clear=True):
                self.assertTrue(GateConfig().allow_emojis, msg=f"expected True for {raw!r}")

        for raw in ("0", "false", "FALSE", "no", "off", ""):
            with mock.patch.dict(os.environ, {"UI_GATE_ALLOW_EMOJIS": raw}, clear=True):
                self.assertFalse(GateConfig().allow_emojis, msg=f"expected False for {raw!r}")

        for raw in ("0", "false", "FALSE", "no", " off "):
            with mock.patch.dict(os.environ, {"UI_GATE_SLOP_CHECK": raw}, clear=True):
                self.assertFalse(GateConfig().slop_check, msg=f"expected False for {raw!r}")

        for raw in ("1", "true", "yes", ""):
            with mock.patch.dict(os.environ, {"UI_GATE_SLOP_CHECK": raw}, clear=True):
                self.assertTrue(GateConfig().slop_check, msg=f"expected True for {raw!r}")

    def test_explicit_kwargs_override_env_and_instance_is_frozen(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"UI_GATE_MAX_DIM": "2048", "UI_GATE_ALLOW_EMOJIS": "1", "UI_GATE_VLM_MODEL": "env-model"},
            clear=True,
        ):
            cfg = GateConfig(max_image_dim=512, allow_emojis=False, vlm_model="explicit-model")

        self.assertEqual(cfg.max_image_dim, 512)
        self.assertFalse(cfg.allow_emojis)
        self.assertEqual(cfg.vlm_model, "explicit-model")

        with self.assertRaises(dataclasses.FrozenInstanceError):
            cfg.max_image_dim = 1024  # type: ignore[misc]

    def test_work_dir_reads_xdg_cache_home_at_instantiation(self) -> None:
        with TemporaryDirectory() as td:
            custom_cache = Path(td) / "xdg-cache"
            with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": str(custom_cache)}, clear=True):
                self.assertEqual(GateConfig().work_dir, custom_cache / "ui-gate")
                self.assertEqual(_xdg_cache_dir(), custom_cache / "ui-gate")

            # Empty XDG_CACHE_HOME falls back to ~/.cache/ui-gate per XDG spec.
            with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": ""}, clear=True):
                self.assertEqual(GateConfig().work_dir, Path.home() / ".cache" / "ui-gate")

    def test_chromium_bin_reads_env_and_path_at_instantiation(self) -> None:
        with mock.patch.dict(os.environ, {"UI_GATE_CHROMIUM_BIN": "/opt/custom/chromium"}, clear=True):
            self.assertEqual(GateConfig().chromium_bin, "/opt/custom/chromium")

        with mock.patch.dict(os.environ, {}, clear=True), mock.patch(
            "ui_gate.config.shutil.which",
            side_effect=lambda name: "/usr/bin/google-chrome" if name == "google-chrome" else None,
        ):
            self.assertEqual(GateConfig().chromium_bin, "/usr/bin/google-chrome")

        with mock.patch.dict(os.environ, {}, clear=True), mock.patch("ui_gate.config.shutil.which", return_value=None):
            self.assertEqual(_detect_chromium(), "chromium")
            self.assertEqual(GateConfig().chromium_bin, "chromium")


if __name__ == "__main__":
    unittest.main()
