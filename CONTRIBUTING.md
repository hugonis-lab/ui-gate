# Contributing to UI Gate

Thank you for contributing to UI Gate. This guide covers local setup, Chromium and Flide test gates, CI checks, code conventions, and pull request expectations.

## Prerequisites

- Python `>= 3.10` (declared in [`pyproject.toml`](pyproject.toml); CI tests Python 3.11 and 3.12)
- Git
- Runtime dependencies declared in [`pyproject.toml`](pyproject.toml): `numpy>=1.26`, `pillow>=10.0`, `websockets>=12.0`
- A local Chromium or Google Chrome binary (`chromium`, `chromium-browser`, or `google-chrome`) for live Tier-1 CDP capture and layout checks
- Optional extras: `[dev]` (`pytest`, `pytest-cov`, `coverage[toml]`) for local/CI branch coverage gates, `[flide-test]` (`torch`, `triton` on Linux) for CPU/mocked `flide_int8_sm86` engine tests, and `[flide]` for full Ampere (`sm_86+`) INT8 serving.

## Local Setup

Clone the repository, create a virtual environment, and install UI Gate in editable mode with dev/coverage tools:

```bash
git clone https://github.com/hugonis-lab/ui-gate.git
cd ui-gate
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -e ".[dev]"
```

To also run the `flide_int8_sm86` engine test suite locally:

```bash
python3 -m pip install -e ".[dev,flide-test]"
```

Review [`.env.example`](.env.example) to configure `UI_GATE_CHROMIUM_BIN`, Tier-1 thresholds, or optional Tier-3 (`UI_GATE_SYSTEMONE_URL`) and Tier-4 (`UI_GATE_VLM_URL`) endpoints outside Git.

## Running Tests and Audits

Run the full unit and Tier-1 Chromium test suite with fail-closed Chromium gating and the 80% branch coverage floor (matching the `test` job in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) and `verify` in [`.forgejo/workflows/ci.yml`](.forgejo/workflows/ci.yml)):

```bash
UI_GATE_REQUIRE_CHROMIUM=1 UI_GATE_SKIP_SUMMARY=1 make coverage
ui-gate --help >/dev/null
```

You can also run tests via `pytest --cov` when `[dev]` is installed, or `UI_GATE_REQUIRE_CHROMIUM=1 UI_GATE_SKIP_SUMMARY=1 make test` without coverage.

Run the fail-closed Flide engine test suite (matching the `flide-engine` job in [`.github/workflows/ci.yml`](.github/workflows/ci.yml)):

```bash
UI_GATE_REQUIRE_FLIDE_DEPS=1 UI_GATE_SKIP_SUMMARY=1 python3 -m unittest discover -s tests -p "test_flide*.py" -v
```

Run the strict open-source hygiene audit when `repo-guard` is available:

```bash
repo-guard audit-repo --strict .
```

## Repository Layout

- `bin/ui-gate`: standalone CLI entry point
- `ui_gate/cli.py`: CLI subcommands (`run`, `compare`, `init-ci`, `serve-int8`)
- `ui_gate/config.py` & `ui_gate/core.py`: 12-Factor environment configuration, viewport presets (`fold-cover`, `fold-inner`, `tablet`, `tablet-landscape`, `desktop`, `foldable-tablet`), and 4-tier orchestrator
- `ui_gate/capture.py`: headless Chromium CDP driver, auth injection, CSS override support, and screenshot capture
- `ui_gate/flows.py` & `ui_gate/mermaid.py`: declarative UX flow runner and Mermaid flow report generator
- `ui_gate/tiers/`: Tier-1 deterministic DOM/APCA/CLS/latency/slop/runtime-invariant checks, Tier-2 pixel math, Tier-3 System-One client, and Tier-4 pairwise VLM sign-off
- `ui_gate/engines/`: optional Ampere INT8 Flide serving engine plugin (`flide_int8_sm86`)
- `ui_gate/ci_templates.py`: portable Forgejo, GitHub Actions, and pre-push hook workflow generator (`ui-gate init-ci`)
- `tests/`: `unittest` suites with fail-closed Chromium (`_chromium_gate.py`) and Flide (`_flide_gate.py`) skip guards

## Style and Hygiene Rules

1. **Fail-closed test gates**: Never silently skip Chromium or Flide dependency tests when `UI_GATE_REQUIRE_CHROMIUM=1` or `UI_GATE_REQUIRE_FLIDE_DEPS=1` is set in CI.
2. **Deterministic Tier-1 and Tier-2 invariants**: Keep Tier-1 DOM/APCA/runtime checks and Tier-2 pixel math reproducible and offline-capable without requiring external vision models.
3. **Zero-emoji enforcement**: Keep CLI output, generated Mermaid/JSON reports, CI templates, and documentation free of Unicode emojis, and never weaken default `UI_GATE_ALLOW_EMOJIS=0` enforcement.
4. **12-Factor portability**: Load browser paths, auth headers/tokens, and Tier-3/Tier-4 endpoints strictly from environment variables or CLI flags. Never commit personal details, `/home/<user>` paths, private hostnames, LAN/tailnet IPs, `.env` files, or secrets, and never pass `--no-verify`.
5. **Changelog discipline**: Record user-visible additions, gate rule changes, and fixes under `## [Unreleased]` in [`CHANGELOG.md`](CHANGELOG.md).

## Pull Requests

1. Create a focused branch from `main` for one logical change.
2. Write concise Conventional Commit subjects (for example, `fix(tier1): clip nested sticky headers accurately` or `test(tier2): guard sub-3x3 image slice metrics`).
3. Add or update unit tests covering any new Tier-1 check, flow action, CI template, or engine change.
4. Confirm `python3 -m unittest discover -s tests -v`, `ui-gate --help`, and `repo-guard audit-repo --strict .` all exit `0`.
5. Contributions are licensed under the MIT License in [`LICENSE`](LICENSE).

## Security and Community

- Report vulnerabilities privately according to [`SECURITY.md`](SECURITY.md).
- Follow the community standards in [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).
