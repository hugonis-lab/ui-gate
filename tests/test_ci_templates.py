"""Direct unit tests for ui_gate.ci_templates.render_ci_template."""
from __future__ import annotations

import unittest
from pathlib import Path

from ui_gate.ci_templates import (
    FORGEJO_WORKFLOW_TEMPLATE,
    PRE_PUSH_HOOK_TEMPLATE,
    render_ci_template,
)


class TestRenderCiTemplate(unittest.TestCase):
    def test_workflow_targets_default_arguments(self):
        bodies: dict[str, str] = {}
        for target in ("forgejo", "github"):
            with self.subTest(target=target):
                rel, body = render_ci_template(target)
                self.assertIsInstance(rel, Path)
                self.assertEqual(rel, Path(f".{target}/workflows/ui-gate.yaml"))

                # All placeholders must be substituted with default values.
                self.assertNotIn("__BUILD_CMD__", body)
                self.assertNotIn("__SERVE_CMD__", body)
                self.assertNotIn("__TARGET_URL__", body)

                self.assertIn("npm ci && npm run build", body)
                self.assertIn(
                    "npx vite preview --host 127.0.0.1 --port 4173 --strictPort",
                    body,
                )
                self.assertEqual(body.count('"http://127.0.0.1:4173/"'), 2)
                self.assertIn('curl -sf "http://127.0.0.1:4173/"', body)
                self.assertIn('ui-gate run "http://127.0.0.1:4173/"', body)

                # Portable workflow structure and expressions remain intact.
                self.assertIn("${{ vars.UI_GATE_VIEWPORTS", body)
                self.assertIn("${{ secrets.UI_GATE_VLM_API_KEY", body)
                self.assertIn("--merge-gate", body)
                self.assertIn("if: always()", body)

                bodies[target] = body

        self.assertEqual(bodies["forgejo"], bodies["github"])

    def test_workflow_targets_custom_placeholder_substitution(self):
        custom_build = "pnpm install --frozen-lockfile && pnpm build"
        custom_serve = "python3 -m http.server 8090 --bind 127.0.0.1 -d dist"
        custom_url = "http://127.0.0.1:8090/app?env=ci&ref=\\1"

        expected_body = (
            FORGEJO_WORKFLOW_TEMPLATE
            .replace("__BUILD_CMD__", custom_build)
            .replace("__SERVE_CMD__", custom_serve)
            .replace("__TARGET_URL__", custom_url)
        )

        for target in ("forgejo", "github"):
            with self.subTest(target=target):
                rel, body = render_ci_template(
                    target,
                    build_cmd=custom_build,
                    serve_cmd=custom_serve,
                    url=custom_url,
                )
                self.assertEqual(rel, Path(f".{target}/workflows/ui-gate.yaml"))
                self.assertEqual(body, expected_body)

                # No placeholder tokens or defaults leak through.
                self.assertNotIn("__BUILD_CMD__", body)
                self.assertNotIn("__SERVE_CMD__", body)
                self.assertNotIn("__TARGET_URL__", body)
                self.assertNotIn("npm ci && npm run build", body)
                self.assertNotIn("npx vite preview", body)
                self.assertNotIn("http://127.0.0.1:4173/", body)

                # Exact substitution counts.
                self.assertEqual(body.count(custom_build), 1)
                self.assertEqual(body.count(custom_serve), 1)
                self.assertEqual(body.count(f'"{custom_url}"'), 2)

    def test_hook_target_returns_verbatim_template(self):
        rel, body = render_ci_template("hook")
        self.assertIsInstance(rel, Path)
        self.assertEqual(rel, Path(".githooks/pre-push-ui-gate.sh"))
        self.assertEqual(body, PRE_PUSH_HOOK_TEMPLATE)
        self.assertTrue(body.startswith("#!/usr/bin/env bash\n"))
        self.assertIn("set -euo pipefail", body)
        self.assertIn('if [ -z "${UI_GATE_URL:-}" ]; then', body)
        self.assertIn('ui-gate run "${UI_GATE_URL}"', body)
        self.assertIn("--merge-gate", body)

        # Custom build/serve/url kwargs do not modify the verbatim hook template.
        rel_custom, body_custom = render_ci_template(
            "hook",
            build_cmd="make custom-build",
            serve_cmd="make custom-serve",
            url="http://127.0.0.1:9999/",
        )
        self.assertEqual(rel_custom, Path(".githooks/pre-push-ui-gate.sh"))
        self.assertEqual(body_custom, PRE_PUSH_HOOK_TEMPLATE)

    def test_unknown_target_raises_value_error(self):
        for bad_target in ("gitlab", "circleci", "", "FORGEJO", "GitHub", "pre-push", "forgejo "):
            with self.subTest(target=bad_target):
                with self.assertRaises(ValueError) as cm:
                    render_ci_template(bad_target)
                self.assertEqual(str(cm.exception), f"Unsupported CI target: {bad_target}")

    def test_template_constants_contain_expected_placeholders(self):
        self.assertEqual(FORGEJO_WORKFLOW_TEMPLATE.count("__BUILD_CMD__"), 1)
        self.assertEqual(FORGEJO_WORKFLOW_TEMPLATE.count("__SERVE_CMD__"), 1)
        self.assertEqual(FORGEJO_WORKFLOW_TEMPLATE.count("__TARGET_URL__"), 2)
        self.assertNotIn("__BUILD_CMD__", PRE_PUSH_HOOK_TEMPLATE)
        self.assertNotIn("__SERVE_CMD__", PRE_PUSH_HOOK_TEMPLATE)
        self.assertNotIn("__TARGET_URL__", PRE_PUSH_HOOK_TEMPLATE)


if __name__ == "__main__":
    unittest.main()
