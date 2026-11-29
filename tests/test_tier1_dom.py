"""Direct unit tests for ui_gate.tiers.tier1_dom (zero external network, browser, or GPU required)."""
from __future__ import annotations

import json
import math
import re
import unittest
from pathlib import Path
from typing import Any

from ui_gate.config import GateConfig
from ui_gate.core import GateContext, ScreenSample, TierRegistry, run_pipeline
from ui_gate.tiers.tier1_dom import (
    TIER1_DOM_PROBE_JS,
    Tier1DomPlugin,
    apca_lc,
    build_emoji_probe_js,
    build_tier1_dom_probe_js,
)
from ui_gate.tiers.tier1_guardrails import RULE_CLS, RULE_LATENCY, RULE_SLOP
from ui_gate.tiers.tier1_runtime import (
    RULE_DOM_CHURN,
    RULE_EVENT_IDEMPOTENCY,
    RULE_SCROLL_STABILITY,
)


def _golden_metrics(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "viewport": "390x844",
        "docOverflowX": 0,
        "overflowCount": 0,
        "overflowSample": [],
        "interactiveCount": 12,
        "sub44Count": 0,
        "sub24Count": 0,
        "sub44Sample": [],
        "sub24Sample": [],
        "overlapCount": 0,
        "overlaps": [],
        "textChecked": 18,
        "lowApcaCount": 0,
        "lowApcaSample": [],
        "clippedCount": 0,
        "clippedSample": [],
        "verticalClippedCount": 0,
        "verticalClippedSample": [],
        "flexShrinkCount": 0,
        "flexShrinkSample": [],
        "modalCount": 0,
        "modalIssueCount": 0,
        "modalIssueSample": [],
        "modalLowApcaCount": 0,
        "modalLowApcaSample": [],
        "consoleErrorCount": 0,
        "consoleErrors": [],
        "emojiCount": 0,
        "emojiSample": [],
    }
    base.update(overrides)
    return base


def _make_sample(
    dom_metrics: dict[str, Any] | None,
    *,
    slug: str = "home",
    label: str = "home",
    viewport: tuple[int, int] = (390, 844),
) -> ScreenSample:
    dummy = Path("unused.png")
    return ScreenSample(
        slug=slug,
        label=label,
        viewport=viewport,
        raw_path=dummy,
        norm_path=dummy,
        dom_metrics=dom_metrics,  # type: ignore[arg-type]
    )


def _extract_probe_cfg(js: str) -> dict[str, Any]:
    match = re.search(r"const CFG = (\{.*?\});", js)
    if match is None:
        raise AssertionError("CFG JSON object not found in Tier 1 DOM probe JS")
    return json.loads(match.group(1))


class TestApcaLc(unittest.TestCase):
    def test_equal_and_near_equal_luminance_return_zero(self) -> None:
        for rgb in (
            (0, 0, 0),
            (24, 24, 24),
            (51, 51, 51),
            (52, 52, 52),
            (128, 128, 128),
            (255, 255, 255),
        ):
            self.assertEqual(apca_lc(rgb, rgb), 0.0)

        self.assertEqual(apca_lc((0, 0, 0), (1, 1, 1)), 0.0)
        self.assertEqual(apca_lc((1, 1, 1), (0, 0, 0)), 0.0)
        self.assertEqual(apca_lc((255, 0, 0), (134, 135, 120)), 0.0)
        self.assertEqual(apca_lc((134, 135, 120), (255, 0, 0)), 0.0)

    def test_white_and_black_thresholds_and_polarity_asymmetry(self) -> None:
        black_on_white = apca_lc((0, 0, 0), (255, 255, 255))
        white_on_black = apca_lc((255, 255, 255), (0, 0, 0))

        self.assertAlmostEqual(black_on_white, 106.040673, places=4)
        self.assertAlmostEqual(white_on_black, 107.884733, places=4)
        self.assertGreater(black_on_white, 105.0)
        self.assertGreater(white_on_black, black_on_white)

    def test_dark_soft_clamp_below_0_022_luminance_branch(self) -> None:
        unclamped_max_lc = (1.14 - 0.027) * 100.0
        self.assertLess(apca_lc((0, 0, 0), (255, 255, 255)), unclamped_max_lc - 5.0)
        self.assertLess(apca_lc((255, 255, 255), (0, 0, 0)), unclamped_max_lc - 3.0)

        self.assertEqual(apca_lc((0, 0, 0), (50, 50, 50)), 0.0)
        self.assertEqual(apca_lc((50, 50, 50), (0, 0, 0)), 0.0)

        weight_sum = 0.2126729 + 0.7151522 + 0.0721750
        y51 = weight_sum * (51 / 255.0) ** 2.4
        y52 = weight_sum * (52 / 255.0) ** 2.4
        y255 = weight_sum
        self.assertLess(y51, 0.022)
        self.assertGreaterEqual(y52, 0.022)

        clamped_y51 = y51 + (0.022 - y51) ** 1.414
        expected_51_on_white = abs(((y255**0.56 - clamped_y51**0.57) * 1.14 - 0.027) * 100.0)
        expected_52_on_white = abs(((y255**0.56 - y52**0.57) * 1.14 - 0.027) * 100.0)

        self.assertAlmostEqual(apca_lc((51, 51, 51), (255, 255, 255)), expected_51_on_white, places=9)
        self.assertAlmostEqual(apca_lc((52, 52, 52), (255, 255, 255)), expected_52_on_white, places=9)

        expected_white_on_51 = abs(((clamped_y51**0.65 - y255**0.62) * 1.14 + 0.027) * 100.0)
        expected_white_on_52 = abs(((y52**0.65 - y255**0.62) * 1.14 + 0.027) * 100.0)

        self.assertAlmostEqual(apca_lc((255, 255, 255), (51, 51, 51)), expected_white_on_51, places=9)
        self.assertAlmostEqual(apca_lc((255, 255, 255), (52, 52, 52)), expected_white_on_52, places=9)

    def test_low_sapc_cutoff_below_0_1_in_both_polarities(self) -> None:
        self.assertEqual(apca_lc((120, 120, 120), (135, 135, 135)), 0.0)
        self.assertEqual(apca_lc((135, 135, 135), (120, 120, 120)), 0.0)

        normal_above = apca_lc((120, 120, 120), (145, 145, 145))
        reverse_above = apca_lc((145, 145, 145), (120, 120, 120))
        self.assertAlmostEqual(normal_above, 10.030212, places=4)
        self.assertAlmostEqual(reverse_above, 11.339744, places=4)
        self.assertGreater(normal_above, 7.3)
        self.assertGreater(reverse_above, normal_above)

    def test_channel_luminance_weights_and_readability_ordering(self) -> None:
        black = (0, 0, 0)
        green_lc = apca_lc((0, 255, 0), black)
        red_lc = apca_lc((255, 0, 0), black)
        blue_lc = apca_lc((0, 0, 255), black)
        self.assertGreater(green_lc, red_lc)
        self.assertGreater(red_lc, blue_lc)
        self.assertGreater(blue_lc, 0.0)

        dark_bg = (19, 26, 41)
        dim_lc = apca_lc((118, 136, 168), dark_bg)
        body_lc = apca_lc((166, 183, 212), dark_bg)
        bright_lc = apca_lc((238, 244, 255), dark_bg)
        self.assertLess(dim_lc, 45.0)
        self.assertGreaterEqual(body_lc, 60.0)
        self.assertGreater(bright_lc, 90.0)
        self.assertLess(dim_lc, body_lc)
        self.assertLess(body_lc, bright_lc)

        for fg in ((0, 0, 0), (51, 102, 153), (200, 100, 50), (255, 255, 255)):
            for bg in ((0, 0, 0), (30, 40, 50), (180, 180, 180), (255, 255, 255)):
                val = apca_lc(fg, bg)
                self.assertTrue(math.isfinite(val))
                self.assertGreaterEqual(val, 0.0)


class TestTier1ProbeBuilders(unittest.TestCase):
    def test_default_dom_probe_matches_module_constant_and_embeds_default_cfg(self) -> None:
        js = build_tier1_dom_probe_js()
        self.assertEqual(js, TIER1_DOM_PROBE_JS)
        for token in ("__TIER1_PROBE_CONFIG__", "__EMOJI_SCANNER_BLOCK__", "__EMOJI_IGNORE_SELECTOR__"):
            self.assertNotIn(token, js)

        cfg = _extract_probe_cfg(js)
        self.assertEqual(
            cfg,
            {
                "minApcaBodyLc": 60,
                "minApcaLargeLc": 45,
                "minModalApcaBodyLc": 45,
                "minModalApcaLargeLc": 35,
                "minModalOpacity": 0.9,
                "minModalBgAlpha": 0.88,
                "minModalBackdropAlpha": 0.35,
                "verticalClipTolerancePx": 1,
                "horizontalClipTolerancePx": 2,
                "maxOverlapAreaPx": 16,
                "viewportWidth": 0,
                "viewportHeight": 0,
            },
        )
        self.assertIn('const emojiIgnoreSelector = "";', js)

    def test_dom_probe_config_overrides_and_selector_escaping(self) -> None:
        selector = '[data-user="1"], .msg\\:raw'
        js = build_tier1_dom_probe_js(
            emoji_ignore_selector=selector,
            min_apca_body_lc=65,
            min_apca_large_lc=50,
            min_modal_apca_body_lc=48,
            min_modal_apca_large_lc=38,
            min_modal_opacity=0.95,
            min_modal_bg_alpha=0.91,
            min_modal_backdrop_alpha=0.42,
            vertical_clip_tolerance_px=3,
            horizontal_clip_tolerance_px=4,
            max_overlap_area_px=24,
            viewport_width=374,
            viewport_height=844,
        )
        cfg = _extract_probe_cfg(js)
        self.assertEqual(
            cfg,
            {
                "minApcaBodyLc": 65,
                "minApcaLargeLc": 50,
                "minModalApcaBodyLc": 48,
                "minModalApcaLargeLc": 38,
                "minModalOpacity": 0.95,
                "minModalBgAlpha": 0.91,
                "minModalBackdropAlpha": 0.42,
                "verticalClipTolerancePx": 3,
                "horizontalClipTolerancePx": 4,
                "maxOverlapAreaPx": 24,
                "viewportWidth": 374,
                "viewportHeight": 844,
            },
        )
        self.assertIn(f"const emojiIgnoreSelector = {json.dumps(selector)};", js)

    def test_dom_probe_contains_metric_keys_and_algorithm_invariants(self) -> None:
        expected_return_keys = (
            "docOverflowX",
            "overflowCount",
            "overflowSample",
            "interactiveCount",
            "sub44Count",
            "sub24Count",
            "sub44Sample",
            "sub24Sample",
            "overlapCount",
            "overlaps",
            "textChecked",
            "lowApcaCount",
            "lowApcaSample",
            "clippedCount",
            "clippedSample",
            "verticalClippedCount",
            "verticalClippedSample",
            "flexShrinkCount",
            "flexShrinkSample",
            "modalCount",
            "modalIssueCount",
            "modalIssueSample",
            "modalLowApcaCount",
            "modalLowApcaSample",
            "emojiCount",
            "emojiSample",
        )
        for key in expected_return_keys:
            self.assertIn(key, TIER1_DOM_PROBE_JS)

        for invariant in (
            "0.2126729",
            "0.7151522",
            "0.0721750",
            "0.022",
            "1.414",
            "0.0005",
            "1.14",
            "0.027",
            "w < 44 || h < 44",
            "w < 24 || h < 24",
            "visibleClipRect",
            "elementFromPoint",
            "isIntentionalEllipsisOrClamp",
            "findObscuringBackdrop",
            "scanUiEmojis",
        ):
            self.assertIn(invariant, TIER1_DOM_PROBE_JS)

    def test_emoji_probe_builder_escaping_and_scan_surfaces(self) -> None:
        default_js = build_emoji_probe_js()
        self.assertNotIn("__EMOJI_IGNORE_SELECTOR__", default_js)
        self.assertIn('const emojiIgnoreSelector = "";', default_js)
        self.assertTrue(default_js.lstrip().startswith("(() => {"))
        self.assertIn("return scanUiEmojis(labelOf);", default_js)

        selector = '[data-role="chat-body"], .user\\"raw'
        custom_js = build_emoji_probe_js(emoji_ignore_selector=selector)
        self.assertIn(f"const emojiIgnoreSelector = {json.dumps(selector)};", custom_js)

        for surface in (
            "document.title",
            "NodeFilter.SHOW_TEXT",
            "'::before'",
            "'::after'",
            "'placeholder'",
            "'title'",
            "'aria-label'",
            "el.tagName === 'INPUT'",
            "tp === 'button' || tp === 'submit' || tp === 'reset'",
            "\\p{Emoji_Presentation}",
            "\\p{Extended_Pictographic}",
            "\\p{Regional_Indicator}",
        ):
            self.assertIn(surface, default_js)


class TestTier1DomPluginGoldenSamples(unittest.TestCase):
    def setUp(self) -> None:
        self.plugin = Tier1DomPlugin()
        self.ctx = GateContext(config=GateConfig())

    def test_plugin_metadata_and_empty_metrics_skip(self) -> None:
        self.assertEqual(self.plugin.name, "tier1_dom")
        self.assertEqual(self.plugin.order, 10)

        for empty_metrics in ({}, None):
            res = self.plugin.run(_make_sample(empty_metrics), self.ctx)
            self.assertEqual(res.tier, "tier1_dom")
            self.assertEqual(res.verdict, "SKIP")
            self.assertEqual(res.elapsed_ms, 0.0)
            self.assertEqual(res.findings, ["No DOM metrics captured"])

    def test_golden_clean_sample_passes_without_spurious_rule_maps(self) -> None:
        metrics = _golden_metrics()
        snapshot = dict(metrics)
        res = self.plugin.run(_make_sample(metrics), self.ctx)

        self.assertEqual(res.tier, "tier1_dom")
        self.assertEqual(res.verdict, "PASS")
        self.assertEqual(res.findings, [])
        self.assertGreaterEqual(res.elapsed_ms, 0.0)
        self.assertNotIn("guardrailRules", res.metrics)
        self.assertNotIn("runtimeRules", res.metrics)
        self.assertEqual(metrics, snapshot)

    def test_state_action_error_hard_fails(self) -> None:
        res = self.plugin.run(
            _make_sample(_golden_metrics(stateActionError="Timed out waiting for #drawer")),
            self.ctx,
        )
        self.assertEqual(res.verdict, "FAIL")
        self.assertEqual(res.findings, ["Interactive state action failed: Timed out waiting for #drawer"])

    def test_horizontal_overflow_formatting_and_preview_cap(self) -> None:
        res_with_sample = self.plugin.run(
            _make_sample(
                _golden_metrics(
                    docOverflowX=48,
                    overflowCount=4,
                    overflowSample=[
                        {"el": "div#a", "overflowPx": 48, "right": 438, "vw": 390},
                        "ignored-non-dict",
                        {"el": "div#b", "overflowPx": 24, "right": 414, "vw": 390},
                        {"el": "div#c", "overflowPx": 12, "right": 402, "vw": 390},
                    ],
                )
            ),
            self.ctx,
        )
        self.assertEqual(res_with_sample.verdict, "FAIL")
        self.assertEqual(len(res_with_sample.findings), 1)
        finding = res_with_sample.findings[0]
        self.assertIn("Horizontal document overflow: +48px:", finding)
        self.assertIn("div#a(+48px,right=438>390px)", finding)
        self.assertIn("div#b(+24px,right=414>390px)", finding)
        self.assertNotIn("div#c", finding)

        res_no_sample = self.plugin.run(_make_sample(_golden_metrics(docOverflowX=16)), self.ctx)
        self.assertEqual(res_no_sample.verdict, "FAIL")
        self.assertEqual(res_no_sample.findings, ["Horizontal document overflow: +16px"])

    def test_interactive_overlap_hard_fails_and_caps_preview_at_two(self) -> None:
        res = self.plugin.run(
            _make_sample(
                _golden_metrics(
                    overlapCount=3,
                    overlaps=[
                        {"a": "button#one", "b": "button#two", "area": 120},
                        {"a": "button#two", "b": "button#three", "area": 64},
                        {"a": "button#three", "b": "button#four", "area": 32},
                    ],
                )
            ),
            self.ctx,
        )
        self.assertEqual(res.verdict, "FAIL")
        self.assertEqual(len(res.findings), 1)
        self.assertIn("3 interactive overlap(s):", res.findings[0])
        self.assertIn("button#one", res.findings[0])
        self.assertIn("button#two", res.findings[0])
        self.assertNotIn("button#four", res.findings[0])

    def test_horizontal_and_vertical_clipping_hard_fail(self) -> None:
        res_h = self.plugin.run(
            _make_sample(
                _golden_metrics(
                    clippedCount=4,
                    clippedSample=[
                        {"el": "button#run", "scrollW": 140, "clientW": 72},
                        {"el": "span.tag", "scrollW": 98, "clientW": 60},
                        {"el": "a.nav", "scrollW": 110, "clientW": 80},
                        {"el": "p.fourth", "scrollW": 200, "clientW": 100},
                    ],
                )
            ),
            self.ctx,
        )
        self.assertEqual(res_h.verdict, "FAIL")
        self.assertIn("4 silent clipped text node(s):", res_h.findings[0])
        self.assertIn("button#run(140>72px)", res_h.findings[0])
        self.assertIn("a.nav(110>80px)", res_h.findings[0])
        self.assertNotIn("p.fourth", res_h.findings[0])

        res_h_empty = self.plugin.run(_make_sample(_golden_metrics(clippedCount=1)), self.ctx)
        self.assertEqual(res_h_empty.findings, ["1 silent clipped text node(s)"])

        res_v = self.plugin.run(
            _make_sample(
                _golden_metrics(
                    verticalClippedCount=2,
                    verticalClippedSample=[
                        {"el": "div.card", "scrollH": 64, "clientH": 28, "overflowY": "hidden"},
                        {"el": "p.summary", "scrollH": 48, "clientH": 20, "overflowY": "clip"},
                    ],
                )
            ),
            self.ctx,
        )
        self.assertEqual(res_v.verdict, "FAIL")
        self.assertIn("2 vertically clipped element(s):", res_v.findings[0])
        self.assertIn("div.card(64>28px,hidden)", res_v.findings[0])
        self.assertIn("p.summary(48>20px,clip)", res_v.findings[0])

        res_v_empty = self.plugin.run(_make_sample(_golden_metrics(verticalClippedCount=1)), self.ctx)
        self.assertEqual(res_v_empty.findings, ["1 vertically clipped element(s)"])

    def test_flex_shrink_formats_y_explicit_x_and_inferred_x_axes(self) -> None:
        res = self.plugin.run(
            _make_sample(
                _golden_metrics(
                    flexShrinkCount=4,
                    flexShrinkSample=[
                        {"el": "div.row-y", "scrollH": 56, "clientH": 24, "flexShrink": 1},
                        {"el": "button.tab-x", "axis": "x", "scrollW": 130, "clientW": 64, "flexShrink": 1},
                        {"el": "span.inferred-x", "scrollW": 92, "clientW": 40, "flexShrink": 2},
                        {"el": "div.dropped-fourth", "scrollH": 44, "clientH": 20, "flexShrink": 1},
                    ],
                )
            ),
            self.ctx,
        )
        self.assertEqual(res.verdict, "FAIL")
        finding = res.findings[0]
        self.assertIn("4 flex-shrink collapsed element(s):", finding)
        self.assertIn("div.row-y(56>24px,shrink=1)", finding)
        self.assertIn("button.tab-x(130>64px,axis=x,shrink=1)", finding)
        self.assertIn("span.inferred-x(92>40px,axis=x,shrink=2)", finding)
        self.assertNotIn("div.dropped-fourth", finding)

        res_non_dict = self.plugin.run(
            _make_sample(_golden_metrics(flexShrinkCount=1, flexShrinkSample=["bad-item"])),
            self.ctx,
        )
        self.assertEqual(res_non_dict.verdict, "FAIL")
        self.assertEqual(res_non_dict.findings, ["1 flex-shrink collapsed element(s)"])

    def test_modal_surface_issues_and_modal_low_apca_hard_fail(self) -> None:
        res = self.plugin.run(
            _make_sample(
                _golden_metrics(
                    modalCount=1,
                    modalIssueCount=1,
                    modalIssueSample=[
                        {
                            "el": "div.drawer",
                            "reasons": ["opacity=0.80<0.9", "missing_obscuring_backdrop"],
                        }
                    ],
                    modalLowApcaCount=1,
                    modalLowApcaSample=[{"el": "p.hint", "lc": 22, "minLc": 45}],
                )
            ),
            self.ctx,
        )
        self.assertEqual(res.verdict, "FAIL")
        self.assertEqual(len(res.findings), 2)
        self.assertIn(
            "1 modal/drawer surface/backdrop bleed-through issue(s): "
            "div.drawer[opacity=0.80<0.9,missing_obscuring_backdrop]",
            res.findings[0],
        )
        self.assertIn("1 low-APCA text node(s) inside active modal/drawer: p.hint(Lc=22<45)", res.findings[1])

        res_empty = self.plugin.run(
            _make_sample(_golden_metrics(modalIssueCount=1, modalLowApcaCount=1)),
            self.ctx,
        )
        self.assertEqual(
            res_empty.findings,
            [
                "1 modal/drawer surface/backdrop bleed-through issue(s)",
                "1 low-APCA text node(s) inside active modal/drawer",
            ],
        )

    def test_console_errors_threshold_default_source_and_80_char_truncation(self) -> None:
        long_msg = "E" * 120
        metrics = _golden_metrics(
            consoleErrorCount=2,
            consoleErrors=[
                {"text": long_msg},
                {"source": "pageerror", "text": "TypeError: x is undefined"},
                {"source": "console", "text": "third"},
                {"source": "console", "text": "fourth-omitted"},
            ],
        )
        res_fail = self.plugin.run(_make_sample(metrics), self.ctx)
        self.assertEqual(res_fail.verdict, "FAIL")
        finding = res_fail.findings[0]
        self.assertIn("2 console/page error(s):", finding)
        self.assertIn(f"console:{'E' * 80} | pageerror:TypeError: x is undefined | console:third", finding)
        self.assertNotIn("E" * 81, finding)
        self.assertNotIn("fourth-omitted", finding)

        res_at_limit = self.plugin.run(
            _make_sample(metrics),
            GateContext(config=GateConfig(max_console_errors=2)),
        )
        self.assertEqual(res_at_limit.verdict, "PASS")
        self.assertEqual(res_at_limit.findings, [])

        res_no_details = self.plugin.run(_make_sample(_golden_metrics(consoleErrorCount=1)), self.ctx)
        self.assertEqual(res_no_details.findings, ["1 console/page error(s)"])

    def test_zero_emoji_guard_default_fail_preview_cap_and_allow_override(self) -> None:
        metrics = _golden_metrics(
            emojiCount=5,
            emojiSample=[
                {"codepoints": "U+1F680", "source": "text", "el": "button.cta"},
                {"codepoints": "U+26A1", "source": "::before", "el": "span.badge"},
                {"codepoints": "U+1F525", "source": "document.title", "el": "title"},
                {"codepoints": "U+1F4AC", "source": "attr:placeholder", "el": "input#msg"},
                {"codepoints": "U+2728", "source": "attr:title", "el": "div.fifth"},
            ],
        )
        res_fail = self.plugin.run(_make_sample(metrics), self.ctx)
        self.assertEqual(res_fail.verdict, "FAIL")
        finding = res_fail.findings[0]
        self.assertIn("5 emoji(s) rendered in user-facing UI:", finding)
        self.assertIn("U+1F680@text(button.cta)", finding)
        self.assertIn("U+1F4AC@attr:placeholder(input#msg)", finding)
        self.assertNotIn("U+2728", finding)
        self.assertIn("monochrome inline SVG icons or plain typography", finding)

        res_no_sample = self.plugin.run(_make_sample(_golden_metrics(emojiCount=1)), self.ctx)
        self.assertEqual(
            res_no_sample.findings,
            ["1 emoji(s) rendered in user-facing UI (use monochrome inline SVG icons or plain typography)"],
        )

        res_allowed = self.plugin.run(
            _make_sample(metrics),
            GateContext(config=GateConfig(allow_emojis=True)),
        )
        self.assertEqual(res_allowed.verdict, "PASS")
        self.assertEqual(res_allowed.findings, [])

    def test_fitts_sub24_and_low_apca_warning_boundaries_and_fail_precedence(self) -> None:
        res_at_apca_boundary = self.plugin.run(_make_sample(_golden_metrics(lowApcaCount=5)), self.ctx)
        self.assertEqual(res_at_apca_boundary.verdict, "PASS")
        self.assertEqual(res_at_apca_boundary.findings, [])

        res_above_apca_boundary = self.plugin.run(_make_sample(_golden_metrics(lowApcaCount=6)), self.ctx)
        self.assertEqual(res_above_apca_boundary.verdict, "ABSTAIN")
        self.assertEqual(res_above_apca_boundary.findings, ["6 text node(s) below APCA Lc threshold"])

        res_sub24 = self.plugin.run(
            _make_sample(
                _golden_metrics(
                    sub24Count=4,
                    sub24Sample=[
                        {"el": "button#tiny1", "w": 18, "h": 18},
                        {"el": "a#tiny2", "w": 20, "h": 16},
                        {"el": "button#tiny3", "w": 22, "h": 22},
                        {"el": "button#tiny4", "w": 16, "h": 16},
                    ],
                )
            ),
            self.ctx,
        )
        self.assertEqual(res_sub24.verdict, "ABSTAIN")
        self.assertIn("4 interactive target(s) below 24px WCAG 2.2 AA floor:", res_sub24.findings[0])
        self.assertIn("button#tiny1(18x18px)", res_sub24.findings[0])
        self.assertIn("button#tiny3(22x22px)", res_sub24.findings[0])
        self.assertNotIn("button#tiny4", res_sub24.findings[0])

        res_sub24_empty = self.plugin.run(_make_sample(_golden_metrics(sub24Count=1)), self.ctx)
        self.assertEqual(res_sub24_empty.findings, ["1 interactive target(s) below 24px WCAG 2.2 AA floor"])

        res_fail_over_warn = self.plugin.run(
            _make_sample(_golden_metrics(clippedCount=1, sub24Count=2, lowApcaCount=9)),
            self.ctx,
        )
        self.assertEqual(res_fail_over_warn.verdict, "FAIL")
        self.assertEqual(len(res_fail_over_warn.findings), 3)


class TestTier1DomPluginRuleAggregation(unittest.TestCase):
    def setUp(self) -> None:
        self.plugin = Tier1DomPlugin()

    def test_perf_budgets_attach_guardrail_rules_without_mutating_input(self) -> None:
        passing = _golden_metrics(clsTotal=0.02, clsDelta=0.01, loadEventMs=900.0, fcpMs=650.0, stateActionMs=120.0)
        original_keys = set(passing.keys())
        ctx = GateContext(config=GateConfig())

        res_pass = self.plugin.run(_make_sample(passing), ctx)
        self.assertEqual(res_pass.verdict, "PASS")
        self.assertEqual(res_pass.findings, [])
        self.assertEqual(
            res_pass.metrics["guardrailRules"],
            {RULE_CLS: "PASS", RULE_LATENCY: "PASS", RULE_SLOP: "SKIP"},
        )
        self.assertEqual(set(passing.keys()), original_keys)

        failing = _golden_metrics(clsTotal=0.25, clsDelta=0.08, loadEventMs=6200.0, fcpMs=2400.0, stateActionMs=1500.0)
        res_fail = self.plugin.run(_make_sample(failing), ctx)
        self.assertEqual(res_fail.verdict, "FAIL")
        self.assertEqual(
            res_fail.metrics["guardrailRules"],
            {RULE_CLS: "FAIL", RULE_LATENCY: "FAIL", RULE_SLOP: "SKIP"},
        )
        joined = " ".join(res_fail.findings)
        self.assertIn(f"[{RULE_CLS}]", joined)
        self.assertIn(f"[{RULE_LATENCY}]", joined)

        relaxed_ctx = GateContext(
            config=GateConfig(
                max_cls=0.30,
                max_cls_delta=0.10,
                max_load_ms=7000.0,
                max_fcp_ms=3000.0,
                max_action_ms=2000.0,
            )
        )
        res_relaxed = self.plugin.run(_make_sample(failing), relaxed_ctx)
        self.assertEqual(res_relaxed.verdict, "PASS")
        self.assertEqual(
            res_relaxed.metrics["guardrailRules"],
            {RULE_CLS: "PASS", RULE_LATENCY: "PASS", RULE_SLOP: "SKIP"},
        )

    def test_slop_evaluation_respects_config_toggle_and_budget(self) -> None:
        clean_slop = _golden_metrics(slopChecked=True, slopFlagCount=0, slopFlags=[])
        res_clean = self.plugin.run(_make_sample(clean_slop), GateContext(config=GateConfig()))
        self.assertEqual(res_clean.verdict, "PASS")
        self.assertEqual(res_clean.metrics["guardrailRules"][RULE_SLOP], "PASS")

        flagged = _golden_metrics(
            slopChecked=True,
            slopFlagCount=2,
            slopFlags=[
                {"kind": "gradient_text", "el": "h1.hero", "detail": "background-clip:text"},
                {"kind": "neon_glow", "el": "button.cta", "detail": "multi-layer neon shadow"},
            ],
        )
        res_fail = self.plugin.run(_make_sample(flagged), GateContext(config=GateConfig()))
        self.assertEqual(res_fail.verdict, "FAIL")
        self.assertEqual(res_fail.metrics["guardrailRules"][RULE_SLOP], "FAIL")
        self.assertTrue(any(f"[{RULE_SLOP}]" in f for f in res_fail.findings), res_fail.findings)

        res_budget_ok = self.plugin.run(
            _make_sample(flagged),
            GateContext(config=GateConfig(max_slop_flags=2)),
        )
        self.assertEqual(res_budget_ok.verdict, "PASS")
        self.assertEqual(res_budget_ok.metrics["guardrailRules"][RULE_SLOP], "PASS")

        res_disabled = self.plugin.run(
            _make_sample(flagged),
            GateContext(config=GateConfig(slop_check=False)),
        )
        self.assertEqual(res_disabled.verdict, "PASS")
        self.assertNotIn("guardrailRules", res_disabled.metrics)

    def test_runtime_invariants_attach_runtime_rules_and_forward_config_limits(self) -> None:
        passing_rt = _golden_metrics(
            runtimeInvariants={
                RULE_SCROLL_STABILITY: {"verdict": "PASS", "violationCount": 0, "maxScrollDeltaPx": 0.5},
                RULE_DOM_CHURN: {"verdict": "PASS", "addedNodes": 0, "removedNodes": 0},
                RULE_EVENT_IDEMPOTENCY: {"verdict": "PASS", "violationCount": 0, "duplicateBindingCount": 0},
            }
        )
        original_keys = set(passing_rt.keys())
        ctx = GateContext(config=GateConfig())

        res_pass = self.plugin.run(_make_sample(passing_rt), ctx)
        self.assertEqual(res_pass.verdict, "PASS")
        self.assertEqual(res_pass.findings, [])
        self.assertEqual(
            res_pass.metrics["runtimeRules"],
            {
                RULE_SCROLL_STABILITY: "PASS",
                RULE_DOM_CHURN: "PASS",
                RULE_EVENT_IDEMPOTENCY: "PASS",
            },
        )
        self.assertEqual(set(passing_rt.keys()), original_keys)

        failing_rt = _golden_metrics(
            runtimeInvariants={
                RULE_SCROLL_STABILITY: {"violationCount": 0, "maxScrollDeltaPx": 4.0},
                RULE_DOM_CHURN: {
                    "addedNodes": 2,
                    "removedNodes": 2,
                    "samples": [{"target": "div#feed", "added": 2, "removed": 2}],
                },
                RULE_EVENT_IDEMPOTENCY: {"verdict": "PASS", "violationCount": 0, "duplicateBindingCount": 0},
            }
        )
        res_fail = self.plugin.run(_make_sample(failing_rt), ctx)
        self.assertEqual(res_fail.verdict, "FAIL")
        self.assertEqual(res_fail.metrics["runtimeRules"][RULE_SCROLL_STABILITY], "FAIL")
        self.assertEqual(res_fail.metrics["runtimeRules"][RULE_DOM_CHURN], "FAIL")
        self.assertEqual(res_fail.metrics["runtimeRules"][RULE_EVENT_IDEMPOTENCY], "PASS")
        joined = " ".join(res_fail.findings)
        self.assertIn(f"[{RULE_SCROLL_STABILITY}]", joined)
        self.assertIn(f"[{RULE_DOM_CHURN}]", joined)

        relaxed_rt_ctx = GateContext(config=GateConfig(max_dom_churn=2, scroll_tolerance_px=5.0))
        res_relaxed = self.plugin.run(_make_sample(failing_rt), relaxed_rt_ctx)
        self.assertEqual(res_relaxed.verdict, "PASS")
        self.assertEqual(
            res_relaxed.metrics["runtimeRules"],
            {
                RULE_SCROLL_STABILITY: "PASS",
                RULE_DOM_CHURN: "PASS",
                RULE_EVENT_IDEMPOTENCY: "PASS",
            },
        )

    def test_pipeline_integration_aggregates_pass_abstain_skip_and_fail(self) -> None:
        reg = TierRegistry().register(self.plugin)
        ctx = GateContext(config=GateConfig())

        pass_sample = _make_sample(_golden_metrics(), slug="pass")
        abstain_sample = _make_sample(_golden_metrics(sub24Count=1), slug="abstain")
        skip_sample = _make_sample({}, slug="skip")
        report_warn = run_pipeline([pass_sample, abstain_sample, skip_sample], reg, ctx, target_url="http://127.0.0.1/")
        self.assertEqual(pass_sample.tier_results["tier1_dom"].verdict, "PASS")
        self.assertEqual(abstain_sample.tier_results["tier1_dom"].verdict, "ABSTAIN")
        self.assertEqual(skip_sample.tier_results["tier1_dom"].verdict, "SKIP")
        self.assertEqual(report_warn.overall_verdict, "ABSTAIN")

        fail_sample = _make_sample(_golden_metrics(docOverflowX=12), slug="fail")
        report_fail = run_pipeline([pass_sample, fail_sample], reg, ctx, target_url="http://127.0.0.1/")
        self.assertEqual(fail_sample.tier_results["tier1_dom"].verdict, "FAIL")
        self.assertEqual(report_fail.overall_verdict, "FAIL")


if __name__ == "__main__":
    unittest.main()
