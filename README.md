# `ui-gate`

Composable, plugin-extensible **4-tier automated UI design quality gate** for web apps and PWAs.

Rather than relying on slow, uncalibrated generative VLM "rate this 1–10" prompts on every iteration, `ui-gate` funnels every screen through four progressively deeper layers:

1. **Tier 1 — Deterministic DOM / Geometry / APCA Guards (`0%` flake):** Headless Chromium CDP checks for horizontal overflow, bounding-box overlaps, silent text clipping, `<24 px` / `<44 px` touch targets (Fitts's Law & WCAG 2.2 AA), and simplified **APCA Lc** perceptual contrast.
2. **Tier 2 — Deterministic Pixel Math:** Edge-density visual clutter proxy, Shannon luminance entropy, and top-5% contrast saliency centroid.
3. **Tier 3 — Fast Calibrated System-One Multimodal Gate (`/v1/systemone`):** Single-pass probabilistic scoring (`noul`, `choice`, `score`) with **selective abstention** (`PASS` / `ABSTAIN` / `FAIL`) via models such as `OmniJev/OneJev1.6-4B` on `Flide`.
4. **Tier 4 — System-Two VLM Sign-Off & Position-Swapped Pairwise Judge:** Any OpenAI-compatible multimodal endpoint — invoked selectively on Tier 3 abstentions in `--mode fast`, or unconditionally as a final pre-commit sign-off in `--mode signoff`, plus position-swapped `[Before, After]` / `[After, Before]` pairwise judging (`ui-gate compare`).

Includes **`ui_gate.engines.flide_int8_sm86`**, a drop-in Ampere `sm_86+` INT8 (`torch._int_mm`, fused `SwiGLU` FFN, selective INT8 ViT MLP + fused tanh-GELU inside `VisionGraphs`, fused `RMSNorm → INT8`) plugin for `Flide` that fits `OneJev1.6-4B` on a single 8 GB GPU (~`175 ms` for 8 forked UI questions at `1024 px`).

## Quick Start

```bash
cp .env.example .env
# Edit .env or export env vars (12-Factor config)

# 1. Fast inner-loop gate (Tiers 1-3, escalates to Tier 4 only on abstain/fail):
ui-gate run http://localhost:3000 --mode fast --viewports 390x844,1280x800

# 2. Final pre-commit sign-off pass (all 4 tiers):
ui-gate run http://localhost:3000 --mode signoff --tabs "home:button[data-tab=home],settings:button[data-tab=settings]"

# 3. Preview a local CSS branch against a running app via CDP Fetch interception:
ui-gate run http://localhost:3000 --override-css ./styles.css --out-dir ./after_caps

# 4. Position-swapped pairwise judge (Before vs After):
ui-gate compare ./before_caps ./after_caps

# 5. Serve OneJev1.6-4B on a single 8 GB Ampere GPU (sm_86 INT8 plugin):
ui-gate serve-int8 --model OmniJev/OneJev1.6-4B --gpu 0 --port 8082

# 6. Scaffold a portable Forgejo Actions, GitHub Actions, or pre-push hook:
ui-gate init-ci --target forgejo --dir ./my-pwa
```

## Extending with Custom Plugins

Implement the `TierPlugin` protocol (`name`, `order`, `run(sample, ctx) -> TierResult`) and register via `UI_GATE_PLUGINS="my_pkg.checks:make_plugin"` or programmatically via `TierRegistry.register(...)`.

## Configuration

All runtime settings are configured via environment variables (see [`.env.example`](.env.example)):
- `UI_GATE_SYSTEMONE_URL` — System-One `/v1/systemone` endpoint
- `UI_GATE_VLM_URL`, `UI_GATE_VLM_MODEL`, `UI_GATE_VLM_API_KEY` — OpenAI-compatible VLM endpoint for Tier 4
- `UI_GATE_AUTH_HEADER` / `UI_GATE_AUTH_QUERY_PARAM` / `UI_GATE_AUTH_TOKEN` — optional auth for local/staging apps
- `UI_GATE_MAX_GPU_WATTS` — optional GPU power-limit guard checked via `nvidia-smi` before `serve-int8`

## License

MIT
