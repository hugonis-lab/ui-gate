# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `0.1.x` / `main` | Yes |
| `< 0.1.0` | No |

## Threat Model

UI Gate is a local-first UI quality gate. It drives headless Chromium over CDP, applies optional CSS or auth inputs to target URLs, and can send screenshots to local scoring models.

- **Headless Chromium CDP (`ui_gate/capture.py`)**: Captures run in ephemeral loopback Chromium instances with temporary user-data directories. Operator-supplied `--override-css` and auth settings stay scoped to the run.
- **Flows and DOM scripts (`ui_gate/flows.py`, `ui_gate/tiers/`)**: Flow files and `--states-file` configs run selectors and DOM checks against target pages. Treat third-party flow configs and audited pages as untrusted.
- **Credentials and captures**: Target auth tokens, VLM API keys, and screenshots of authenticated apps must never leak into logs, reports, or other origins.
- **Local scoring server (`flide_int8_sm86`)**: `ui-gate serve-int8` exposes a local `/v1/systemone` endpoint for loopback or authenticated proxy use.

## What Counts as a Security Issue

Report issues privately when they involve any of the following:

- **Token or key leaks**: Auth tokens, VLM keys, or target cookies written unredacted to `report.json`, Mermaid output, or logs, or sent to other origins on redirect.
- **CDP or browser isolation flaws**: Headless Chromium binding outside `127.0.0.1`, unsafe temp dirs, or target pages breaking out of DOM scripts to read host files.
- **Path traversal or unsafe writes**: Artifact writers (`--out-dir`, `--report-json`) or `ui-gate init-ci` writing outside the target folder.
- **Unsafe checkpoint loading or server bugs**: Code execution from untrusted model checkpoints in `flide_int8_sm86`, or request-handling flaws in `serve-int8`.

## Reporting a Vulnerability

Do **not** open a public issue or pull request with exploit payloads, real auth tokens, or private screenshots.

- **Upstream repository (GitHub)**: Send a private report via [GitHub Private Vulnerability Reporting](https://github.com/hugonis-lab/ui-gate/security/advisories/new).
- **Self-hosted Forgejo mirrors**: Contact the maintainers privately instead of opening a public issue. Maintainers coordinate fixes before public disclosure.

Include these details in your report:

1. The affected tier, module, or command (`ui_gate/capture.py`, `flows.py`, `tiers/`, or `serve-int8`).
2. Minimal reproduction steps with synthetic HTML and fake tokens (`127.0.0.1`, `example.com`, fake keys — never live secrets or private screenshots).
3. Observed vs. expected output, along with your Python version, Chromium version, and OS.

## Disclosure Process

- Maintainers aim to reply to private reports within 3 business days.
- Confirmed bugs get regression tests and an entry in [`CHANGELOG.md`](CHANGELOG.md).
- Keep details private until a fix ships or a disclosure date is agreed upon.

## Operational Hygiene Reminders

- Keep `.env` files, auth tokens, and VLM keys outside Git with `0600` permissions.
- Keep `ui-gate-artifacts/` screenshots of private apps out of Git commits.
- Keep `ui-gate serve-int8` on `127.0.0.1` unless behind an authenticated proxy, and never pass `--no-verify`.
