"""Portable CI & git hook templates for ui-gate (Forgejo Actions, GitHub Actions, pre-push)."""
from __future__ import annotations

from pathlib import Path

FORGEJO_WORKFLOW_TEMPLATE = """\
name: UI Design Gate

on:
  push:
    branches: [main, master]
  pull_request:

jobs:
  ui-gate:
    runs-on: ubuntu-latest
    env:
      UI_GATE_VIEWPORTS: ${{ vars.UI_GATE_VIEWPORTS || '374x844,768x720,820x1180,1024x768,1280x800' }}
      UI_GATE_SYSTEMONE_URL: ${{ vars.UI_GATE_SYSTEMONE_URL || '' }}
      UI_GATE_VLM_URL: ${{ vars.UI_GATE_VLM_URL || '' }}
      UI_GATE_VLM_MODEL: ${{ vars.UI_GATE_VLM_MODEL || '' }}
      UI_GATE_VLM_API_KEY: ${{ secrets.UI_GATE_VLM_API_KEY || '' }}
    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Build & serve preview
        run: |
          __BUILD_CMD__
          __SERVE_CMD__ >/tmp/ui-gate-preview.log 2>&1 &
          echo $! > /tmp/ui-gate-preview.pid
          for i in $(seq 1 30); do
            curl -sf "__TARGET_URL__" >/dev/null && break
            sleep 0.5
          done

      - name: Run UI Design Gate
        run: |
          MODE="fast"
          if [ -n "${UI_GATE_VLM_URL}" ] && [ -n "${UI_GATE_VLM_MODEL}" ]; then
            MODE="signoff"
          fi
          ui-gate run "__TARGET_URL__" \\
            --mode "$MODE" \\
            --viewports "${UI_GATE_VIEWPORTS}" \\
            --out-dir ui-gate-artifacts \\
            --report-json ui-gate-artifacts/report.json

      - name: Stop preview server
        if: always()
        run: |
          if [ -f /tmp/ui-gate-preview.pid ]; then
            kill "$(cat /tmp/ui-gate-preview.pid)" 2>/dev/null || true
          fi
"""

PRE_PUSH_HOOK_TEMPLATE = """\
#!/usr/bin/env bash
# Optional pre-push UI Design Gate check.
# Set UI_GATE_URL (e.g. http://127.0.0.1:4173/) to activate; skips cleanly when unset.
set -euo pipefail

if [ -z "${UI_GATE_URL:-}" ]; then
  exit 0
fi

MODE="${UI_GATE_MODE:-fast}"
VIEWPORTS="${UI_GATE_VIEWPORTS:-374x844,768x720,820x1180,1024x768,1280x800}"

echo "[ui-gate] Auditing ${UI_GATE_URL} (mode=${MODE}, viewports=${VIEWPORTS})..."
ui-gate run "${UI_GATE_URL}" --mode "${MODE}" --viewports "${VIEWPORTS}"
"""


def render_ci_template(
    target: str,
    *,
    build_cmd: str = "npm ci && npm run build",
    serve_cmd: str = "npx vite preview --host 127.0.0.1 --port 4173 --strictPort",
    url: str = "http://127.0.0.1:4173/",
) -> tuple[Path, str]:
    """Return (relative_output_path, rendered_content) for forgejo, github, or hook."""
    if target in ("forgejo", "github"):
        rel = Path(f".{target}/workflows/ui-gate.yaml")
        body = (
            FORGEJO_WORKFLOW_TEMPLATE
            .replace("__BUILD_CMD__", build_cmd)
            .replace("__SERVE_CMD__", serve_cmd)
            .replace("__TARGET_URL__", url)
        )
        return rel, body
    if target == "hook":
        return Path(".githooks/pre-push-ui-gate.sh"), PRE_PUSH_HOOK_TEMPLATE
    raise ValueError(f"Unsupported CI target: {target}")
