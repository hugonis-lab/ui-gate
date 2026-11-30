# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `dev` extra (`pytest`, `pytest-cov`, `coverage`) with pytest + coverage configuration: branch coverage over `ui_gate`, `fail_under = 80` CI floor (optional torch-only `flide_int8_sm86` engine module excluded; covered by the dedicated flide suite).
- Initial composable 4-tier `ui-gate` CLI and `sm_86` INT8 Flide engine plugin.
- `ui-gate init-ci` command generating Forgejo, GitHub Actions, and pre-push hook templates.
- Declarative UX flow engine, Mermaid flow reports, and multi-frame System-One scoring.
- Deterministic Tier-1 DOM, CSS, and flow zero-emoji UI gate.
- Headless Chromium console error and uncaught JavaScript exception capture.
- Vertical clipping, flex-shrink collapse, modal bleed-through, and interactive state sweep checks.
- CDP gates for scroll stability (`UI-T1-SCROLL-STABILITY`), DOM churn (`UI-T1-DOM-CHURN`), and event idempotency (`UI-T1-EVENT-IDEMPOTENCY`).
- Foldable/tablet viewport presets, mobile zoom-out overflow detection, and element-level clipping reports.
- Deterministic latency, CLS, 5-state resilience, and generic-AI-slop merge guardrails.
- Unit test coverage across `ui_gate.capture`, `ui_gate.cli`, `render_ci_template`, `flide_int8_sm86`, and `flide-test` extras with fail-closed CI skip gates.
- Root open-source community and security policies (`CONTRIBUTING.md`, `SECURITY.md`, and `CODE_OF_CONDUCT.md`).
- Self-hosted Forgejo CI workflow (`.forgejo/workflows/ci.yml`) mirroring Tier-1 Chromium tests, optional Flide engine checks, CLI verification, and strict `repo-guard` hygiene audits.
- Root repository agent contract (`AGENTS.md`) capturing invariants, Tier-0 status, verification commands, and strict `repo-guard` hygiene rules.
- Root `.editorconfig` and `.python-version` (`3.12`) runtime toolchain pin.
- Dev optional-dependencies extra (`pytest`, `pytest-cov`, `coverage[toml]`), `[tool.pytest.ini_options]`, 80% branch coverage floor (`[tool.coverage.*]`), `Makefile` test/coverage targets, expanded `ui_gate.flows` unit tests, and headless CI coverage gates.

### Changed
- Rewrote `README.md` for human readability and documented `ui-gate init-ci` and Tier-1 thresholds.
- Tightened vertical clip tolerance to 1px and enforced fail-closed Chromium CI gating.
- Documented `UI_GATE_FLOW_MAX_FRAME_DIM` and Flide INT8 tuning env vars (`FLIDE_OPT_V2`, `FLIDE_FUSED_FFN`, `FLIDE_FUSED_RMS`, `FLIDE_INT8_VISION`, `FLIDE_COMPACT_GRAPHS`) in `.env.example`.

### Fixed
- Clipped interactive bounding rects by scroll-overflow ancestors to avoid offscreen false positives.
- Made interactive overlap detection hit-test aware for intentional overlays.
- Guarded Tier-2 `compute_pixel_metrics` against sub-3x3 images, returning finite zeroed metrics with explicit `SKIP` verdicts instead of `NaN`/empty-slice crashes or misleading `PASS`.
