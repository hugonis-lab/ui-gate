# UI Gate

Catch web layout bugs, low contrast, and visual regressions automatically before you ship.

Slow vision models are a poor fit for every CSS tweak. UI Gate runs each screen through four layers instead, starting with fast deterministic browser checks and escalating to vision models only when needed.

## Installation

Requires Python 3.11+ and Playwright with Chromium.

```bash
pip install -e .
cp .env.example .env
```

To run the `ui_gate.engines.flide_int8_sm86` CPU/mocked unit tests locally without installing the full serving stack, install the `flide-test` extra (`torch` + `triton` on Linux). For Ampere (`sm_86+`) GPU serving, install the full `flide` extra:

```bash
pip install -e ".[flide-test]"
# or full Ampere serving runtime:
pip install -e ".[flide]"
```

Edit `.env` to point at your optional System-One or OpenAI-compatible vision endpoints.

## Quick Start

Run the fast inner-loop check (Tiers 1–3, escalating to Tier 4 only when uncertain):

```bash
ui-gate run http://localhost:3000 --mode fast --viewports foldable-tablet
```

Pass explicit `WxH` dimensions or named presets (`fold-cover`, `fold-inner`, `tablet`, `tablet-landscape`, `desktop`, or the `foldable-tablet` bundle: `374x844,768x720,820x1180,1024x768,1280x800`).

Run a full pre-commit sign-off across all four tiers and multiple UI tabs or declarative interactive states (modals, drawers, hotkeys):

```bash
ui-gate run http://localhost:3000 --mode signoff \
  --tabs "home:button[data-tab=home],settings:button[data-tab=settings]"

ui-gate run http://localhost:3000 --tiers tier1_dom \
  --states-file ./tests/ui-gate-states.json --require-five-states --merge-gate

ui-gate run http://localhost:3000 --tiers tier1_dom \
  --runtime-checks all --poll-ticks 2 --poll-tick-ms 350
```

Test a local stylesheet against a live app without rebuilding, then judge before vs. after:

```bash
ui-gate run http://localhost:3000 --override-css ./styles.css --out-dir ./after_caps
ui-gate compare ./before_caps ./after_caps
```

Scaffold a portable Forgejo or GitHub Actions workflow in any web project:

```bash
ui-gate init-ci --target forgejo --dir ./my-pwa
```

## How the 4-Tier Gate Works

| Tier | Method | What It Catches |
| :--- | :--- | :--- |
| **Tier 1** | Chromium CDP DOM checks | Horizontal overflow, vertical text/box clipping, flex-shrink collapse, modal/drawer opacity & backdrop bleed-through, modal APCA contrast, overlapping boxes, CDP latency & CLS budgets (`UI-T1-LATENCY`, `UI-T1-CLS`), generic-AI-slop detection (`UI-T1-SLOP`), interactive & 5-state resilience sweeps (`--states-file`, `--require-five-states`, `UI-T1-FIVE-STATE`), runtime invariants (`UI-T1-SCROLL-STABILITY`, `UI-T1-DOM-CHURN`, `UI-T1-EVENT-IDEMPOTENCY`), console/JS errors, rendered UI emojis, small touch targets, and APCA contrast failures |
| **Tier 2** | Deterministic pixel math | Edge-density clutter, luminance entropy, and top-5% visual saliency focus |
| **Tier 3** | System-One decision model | Calibrated `PASS` / `ABSTAIN` / `FAIL` scoring via `/v1/systemone` (e.g., `OneJev1.6-4B`) |
| **Tier 4** | Vision LLM sign-off | Deep critique on abstentions, final sign-off, and position-swapped Before vs. After comparisons |

UI Gate also bundles `ui_gate.engines.flide_int8_sm86`, an Ampere INT8 plugin that serves `OneJev1.6-4B` on a single 8 GB GPU (`ui-gate serve-int8 --model OmniJev/OneJev1.6-4B --gpu 0 --port 8082`).

## Configuration

All runtime settings live in environment variables (see [`.env.example`](.env.example)):

| Variable | Purpose |
| :--- | :--- |
| `UI_GATE_SYSTEMONE_URL` | System-One `/v1/systemone` scoring endpoint |
| `UI_GATE_VLM_URL` / `UI_GATE_VLM_MODEL` | OpenAI-compatible multimodal endpoint for Tier 4 |
| `UI_GATE_VLM_API_KEY` | Optional API key for the Tier 4 endpoint |
| `UI_GATE_AUTH_HEADER` / `UI_GATE_AUTH_TOKEN` | Optional auth credentials for local or staging apps |
| `UI_GATE_ALLOW_EMOJIS` | Set to `1` only to opt out of the default zero-emoji Tier 1 DOM gate |
| `UI_GATE_EMOJI_IGNORE_SELECTOR` | Optional CSS selector excluding user-authored content containers from DOM emoji checks |
| `UI_GATE_MAX_CLS` / `UI_GATE_MAX_CLS_DELTA` | Cumulative Layout Shift total (default `0.10`) and per-state delta (default `0.05`) budgets (`UI-T1-CLS`) |
| `UI_GATE_MAX_LOAD_MS` / `UI_GATE_MAX_FCP_MS` / `UI_GATE_MAX_ACTION_MS` | Navigation load (`5000`), FCP (`1800`), and state-action (`1000`) latency budgets in ms (`UI-T1-LATENCY`) |
| `UI_GATE_SLOP_CHECK` / `UI_GATE_SLOP_IGNORE_SELECTOR` | Enable/disable deterministic generic-AI-slop checks (`UI-T1-SLOP`, default `1`) and optional exclusion selector |
| `UI_GATE_REQUIRE_FIVE_STATES` / `UI_GATE_REQUIRED_STATES` | Require the 5 canonical UI states (`empty,loading,streaming,error,dense`) or a custom list to pass per viewport (`UI-T1-FIVE-STATE`) |
| `UI_GATE_STRICT` | Set to `1` (or pass `--merge-gate`) to fail closed on `ABSTAIN` verdicts as well as `FAIL` |
| `UI_GATE_RUNTIME_CHECKS` | Enable Tier-1 runtime invariants (`all`, `none`, or comma-separated `scroll-stability,dom-churn,event-idempotency`) |
| `UI_GATE_SCROLL_TOLERANCE_PX` | Maximum allowed `|scrollTop delta|` across poll ticks for `UI-T1-SCROLL-STABILITY` (default `2`) |
| `UI_GATE_POLL_TICKS` / `UI_GATE_POLL_TICK_MS` | Poll tick count (default `2`) and per-tick wait duration in ms (default `350`) |
| `UI_GATE_MAX_DOM_CHURN` / `UI_GATE_DOM_CHURN_IGNORE_SELECTOR` | Maximum allowed `childList` node churn (default `0`) and optional CSS ignore selector for `UI-T1-DOM-CHURN` |
| `UI_GATE_MAX_GPU_WATTS` | Optional NVML GPU power cap checked before `serve-int8` |

## Testing & Optional Flide Engine Coverage

Run the full unit test suite with `python3 -m unittest discover -s tests -v`.

- **Minimal install (`pip install -e .`)**: runs Tier 1-4 tests, Chromium checks (`UI_GATE_REQUIRE_CHROMIUM=1` to fail closed), and `flide_int8_sm86` contract checks, emitting a plain-text summary for any skipped optional tests.
- **Flide CPU/mocked suite (`pip install -e ".[flide-test]"`)**: runs all 64 CPU/mocked `flide_int8_sm86` unit tests without a GPU. Set `UI_GATE_REQUIRE_FLIDE_DEPS=1` to fail closed if `torch` or `triton` is unavailable (enforced by the `flide-engine` CI job).
- **Ampere (`sm_86+`) Triton kernel suite**: runs the remaining 21 CUDA kernel tests on GPUs with compute capability >= 8.0. Set `UI_GATE_REQUIRE_FLIDE_CUDA=1` on a GPU host to fail closed if CUDA `sm_86+` is unavailable.

## Extending with Plugins

Implement `TierPlugin` (`name`, `order`, `run(sample, ctx) -> TierResult`) and load it with `UI_GATE_PLUGINS="my_pkg.checks:make_plugin"` or `TierRegistry.register(...)`.

## License

MIT.
