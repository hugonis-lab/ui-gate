# UI Gate Agent Contract

Composable 4-tier automated UI design quality gate combining deterministic headless Chromium DOM/APCA/CLS/latency/emoji checks (Tier 1), perceptual pixel math (Tier 2), calibrated System-One scoring (Tier 3), VLM pairwise sign-off (Tier 4), declarative UX flow testing, and an optional Ampere (`sm_86+`) INT8 Flide serving engine plugin.

Repo-local invariants that are not obvious from reading a single file. Update this file in the same commit whenever an invariant changes.

## 1. Fail-Closed CI & Optional Engine Test Gates

- Never silently skip headless Chromium or Flide engine tests when `UI_GATE_REQUIRE_CHROMIUM=1` or `UI_GATE_REQUIRE_FLIDE_DEPS=1` is set (`tests/_chromium_gate.py`, `tests/_flide_gate.py`).
- Keep core runtime dependencies minimal (`numpy>=1.26`, `pillow>=10.0`, `websockets>=12.0` in [`pyproject.toml`](pyproject.toml)), confining `torch`, `triton`, and `flide` strictly to `[project.optional-dependencies]` (`flide`, `flide-test`).

**Why:** Fail-closed gates prevent missing binaries or broken optional extras from turning CI into silent green no-ops, while keeping minimal installs lightweight.

## 2. Offline Deterministic Tiers 1-2 & Loopback CDP Hygiene

- Keep Tier-1 DOM, APCA contrast, overflow, collision, console-error, and runtime-invariant checks (`ui_gate/tiers/`) plus Tier-2 pixel math deterministic and offline-capable without requiring external vision models.
- Clean up headless Chromium subprocesses and temporary profiles reliably after every capture (`ui_gate/capture.py`).

**Why:** Fast, reproducible offline checks let developers and CI catch regressions on every change without external model latency or leaked browser processes.

## 3. Zero-Emoji Enforcement

Never weaken default `UI_GATE_ALLOW_EMOJIS=0` detection across DOM, CSS, and flow checks, and keep CLI output, generated Mermaid/JSON reports, CI templates (`ui_gate/ci_templates.py`), and documentation free of Unicode emojis.

**Why:** Consistent zero-emoji enforcement prevents decorative glyph drift across gated UIs and generated audit artifacts.

## 4. Tier-0 Autonomy & Verification Status

- **Tier-0 (safe, reversible local execution):** Unit tests, fail-closed Tier-1 Chromium tests, CPU/mocked Flide engine tests, CLI smoke checks, and strict `repo-guard` hygiene audits run locally with zero external vision API calls.
- **Externally gated / hardware-bounded:** Live GPU INT8 serving (`serve-int8`) must respect workstation GPU/PSU limits, and public repository pushes require explicit operator approval.

## 5. 12-Factor & Privacy Hygiene

- Configure browser binaries, auth headers/tokens, Tier-1 thresholds, and optional Tier-3 (`UI_GATE_SYSTEMONE_URL`) or Tier-4 (`UI_GATE_VLM_URL`) endpoints strictly via CLI flags or environment variables documented in [`.env.example`](.env.example).
- Never commit `.env` files, private captured screenshots, personal names, hardcoded user home directory paths, private hostnames, tailnet domains, private LAN IPs, or secrets, and never bypass Git hooks with `--no-verify`.
- Record user-visible additions, gate rule changes, and fixes under `## [Unreleased]` in [`CHANGELOG.md`](CHANGELOG.md), and follow [`CONTRIBUTING.md`](CONTRIBUTING.md).

**Why:** Keeps `ui-gate` clean, reproducible, and portable across local runners and public CI environments.

## Verification

Run the fail-closed Chromium suite with branch coverage enforcement (80% floor in [`pyproject.toml`](pyproject.toml)), optional Flide engine suite, CLI entrypoint checks, and strict hygiene audit (matching `.forgejo/workflows/ci.yml`, `.github/workflows/ci.yml`, and `CONTRIBUTING.md`):

```bash
UI_GATE_REQUIRE_CHROMIUM=1 UI_GATE_SKIP_SUMMARY=1 make coverage
UI_GATE_REQUIRE_FLIDE_DEPS=1 UI_GATE_SKIP_SUMMARY=1 python3 -m unittest discover -s tests -p "test_flide*.py" -v
python3 -m ui_gate.cli --help >/dev/null
./bin/ui-gate --help >/dev/null
repo-guard audit-repo --strict .
```

On hosts without `torch` and `triton` installed, run `UI_GATE_REQUIRE_CHROMIUM=1 UI_GATE_SKIP_SUMMARY=1 make coverage` (or `make test`), CLI checks, and `repo-guard audit-repo --strict .` (the minimal-install Flide contract tests still run inside the main suite).
