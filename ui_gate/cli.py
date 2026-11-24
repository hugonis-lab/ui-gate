"""CLI entrypoint for ui-gate (run | flow | compare | serve-int8 | init-ci)."""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from .capture import capture_screens, load_states_file, parse_viewports, redact_url
from .ci_templates import render_ci_template
from .config import GateConfig
from .core import GateContext, TierRegistry, run_pipeline
from .flows import FlowSpec, run_flow
from .mermaid import render_flow_markdown_report
from .tiers import (
    RuntimeChecksConfig,
    Tier1DomPlugin,
    Tier2PixelsPlugin,
    Tier3SystemOnePlugin,
    Tier4VlmPlugin,
    parse_required_states,
    parse_runtime_rules,
)
from .tiers.tier4_vlm import judge_pairwise


def build_default_registry(cfg: GateConfig) -> TierRegistry:
    reg = (
        TierRegistry()
        .register(Tier1DomPlugin())
        .register(Tier2PixelsPlugin())
        .register(Tier3SystemOnePlugin())
        .register(Tier4VlmPlugin())
    )
    if cfg.plugins:
        reg.load_external(cfg.plugins)
    return reg


def _parse_clicks(spec: str) -> list[tuple[str, str]]:
    """Parse 'chat:button[data-tab=chat],status:button[data-tab=status]'."""
    if not spec.strip():
        return []
    out = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            slug, sel = item.split(":", 1)
            out.append((slug.strip(), sel.strip()))
        else:
            out.append((item, ""))
    return out


def _resolve_cli_runtime_checks(args: argparse.Namespace, cfg: GateConfig) -> tuple[RuntimeChecksConfig | None, bool]:
    raw_spec = str(getattr(args, "runtime_checks", "") or "").strip()
    if raw_spec.lower() in ("none", "off", "false", "0"):
        return RuntimeChecksConfig(), True
    base = RuntimeChecksConfig.from_gate_config(cfg)
    overrides: dict[str, object] = {}
    if raw_spec:
        overrides["rules"] = parse_runtime_rules(raw_spec)
    if getattr(args, "poll_ticks", None) is not None:
        overrides["poll_ticks"] = int(args.poll_ticks)
    if getattr(args, "poll_tick_ms", None) is not None:
        overrides["poll_tick_ms"] = int(args.poll_tick_ms)
    if getattr(args, "poll_trigger_expr", ""):
        overrides["poll_trigger_expr"] = str(args.poll_trigger_expr)
    if getattr(args, "scroll_tolerance_px", None) is not None:
        overrides["scroll_tolerance_px"] = float(args.scroll_tolerance_px)
    if getattr(args, "max_dom_churn", None) is not None:
        overrides["max_dom_churn"] = int(args.max_dom_churn)
    if getattr(args, "dom_churn_ignore_selector", ""):
        overrides["dom_churn_ignore_selector"] = str(args.dom_churn_ignore_selector)
    if getattr(args, "paste_selector", ""):
        overrides["paste_selector"] = str(args.paste_selector)
    if getattr(args, "attachment_selector", ""):
        overrides["attachment_selector"] = str(args.attachment_selector)
    if getattr(args, "click_selector", ""):
        overrides["click_selector"] = str(args.click_selector)
    if not overrides:
        return None, False
    return RuntimeChecksConfig.from_dict(overrides, base=base), False


def _apply_guardrail_overrides(args: argparse.Namespace, cfg: GateConfig) -> GateConfig:
    updates: dict[str, object] = {}
    if getattr(args, "max_cls", None) is not None:
        updates["max_cls"] = float(args.max_cls)
    if getattr(args, "max_cls_delta", None) is not None:
        updates["max_cls_delta"] = float(args.max_cls_delta)
    if getattr(args, "max_load_ms", None) is not None:
        updates["max_load_ms"] = float(args.max_load_ms)
    if getattr(args, "max_fcp_ms", None) is not None:
        updates["max_fcp_ms"] = float(args.max_fcp_ms)
    if getattr(args, "max_action_ms", None) is not None:
        updates["max_action_ms"] = float(args.max_action_ms)
    if getattr(args, "no_slop_check", False):
        updates["slop_check"] = False
    if getattr(args, "slop_ignore_selector", ""):
        updates["slop_ignore_selector"] = str(args.slop_ignore_selector).strip()
    if getattr(args, "require_five_states", False):
        updates["require_five_states"] = True
    if getattr(args, "required_states", ""):
        updates["required_states"] = str(args.required_states).strip()
    if getattr(args, "strict", False):
        updates["strict_merge_gate"] = True
    return dataclasses.replace(cfg, **updates) if updates else cfg


def cmd_run(args: argparse.Namespace) -> int:
    cfg = _apply_guardrail_overrides(args, GateConfig())
    out_dir = Path(args.out_dir) if args.out_dir else Path(tempfile.mkdtemp(prefix="ui-gate-"))
    viewports = parse_viewports(args.viewports)
    clicks = _parse_clicks(args.tabs)
    state_sweep = load_states_file(args.states_file) if args.states_file else None
    override_css = Path(args.override_css) if args.override_css else None
    display_url = redact_url(args.url)
    rt_cfg, disable_rt = _resolve_cli_runtime_checks(args, cfg)

    req_states = parse_required_states(
        [
            *(state_sweep.required_states if state_sweep else ()),
            *parse_required_states(cfg.required_states, require_five_states=cfg.require_five_states),
        ],
        require_five_states=bool(cfg.require_five_states or (state_sweep and state_sweep.require_five_states)),
    )

    samples = capture_screens(
        url=args.url,
        out_dir=out_dir,
        cfg=cfg,
        viewports=viewports,
        click_selectors=clicks,
        state_sweep=state_sweep,
        override_css=override_css,
        override_pattern=args.override_pattern,
        settle_s=args.settle_s,
        runtime_checks=rt_cfg,
        disable_runtime_checks=disable_rt,
    )
    reg = build_default_registry(cfg)
    ctx = GateContext(
        config=cfg,
        mode=args.mode,
        media_root=Path(args.media_root) if args.media_root else None,
        required_states=req_states,
        strict=cfg.strict_merge_gate,
    )
    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()] if args.tiers else None
    report = run_pipeline(samples, reg, ctx, target_url=display_url, tiers=tiers)
    data = report.to_dict()

    if args.report_json:
        Path(args.report_json).write_text(json.dumps(data, indent=2))

    if args.json:
        print(json.dumps(data, indent=2))
    else:
        badge_map = {**(data.get("guardrail_rules") or {}), **(data.get("runtime_invariants") or {})}
        rt_txt = ""
        if badge_map:
            rt_txt = " [" + " ".join(f"{k}={v}" for k, v in badge_map.items()) + "]"
        print(f"\nui-gate [{report.mode}] {display_url} -> {report.overall_verdict} ({report.elapsed_ms:.0f} ms){rt_txt}")
        for s in report.samples:
            parts = []
            for name, r in s.tier_results.items():
                parts.append(f"{name}={r.verdict}({r.elapsed_ms:.0f}ms)")
            print(f"  {s.slug:28s} | " + "  ".join(parts))
            for name, r in s.tier_results.items():
                for f in r.findings:
                    print(f"      [{name}] {f}")
        for f in report.findings:
            print(f"  [gate] {f}")

    return 0 if report.overall_verdict in ("PASS", "SKIP") else (2 if report.overall_verdict == "ABSTAIN" else 1)


def cmd_compare(args: argparse.Namespace) -> int:
    cfg = GateConfig()
    before_p, after_p = Path(args.before), Path(args.after)
    pairs: list[tuple[str, Path, Path]] = []
    if before_p.is_file() and after_p.is_file():
        pairs.append((args.label or before_p.stem, before_p, after_p))
    elif before_p.is_dir() and after_p.is_dir():
        for bp in sorted(before_p.glob("*_norm.png")):
            ap = after_p / bp.name
            if ap.is_file():
                pairs.append((bp.stem.replace("_norm", ""), bp, ap))
    else:
        raise SystemExit("Both 'before' and 'after' must be files or both directories")

    results = [judge_pairwise(cfg, lbl, bp, ap) for lbl, bp, ap in pairs]
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for r in results:
            print(f"  {r['label']:28s} -> {r['consensus']} (BA={r['pass1_before_after']}, AB={r['pass2_after_before']}, {r['elapsed_ms']}ms)")
            print(f"      r1: {r['r1'].get('reason', r['r1'])}")
            print(f"      r2: {r['r2'].get('reason', r['r2'])}")
    return 0 if all(r["consensus"] != "BEFORE" for r in results) else 1


def cmd_serve_int8(args: argparse.Namespace) -> int:
    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("FLIDE_OPT_V2", "1")
    env.setdefault("FLIDE_FUSED_FFN", "1")
    env.setdefault("FLIDE_FUSED_RMS", "1")
    env.setdefault("FLIDE_INT8_VISION", args.vit_mode)
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    cmd = [
        sys.executable, "-m", "ui_gate.engines.flide_int8_sm86", "serve",
        "--model", args.model,
        "--device", "cuda:0",
        "--quantize", "fp8",
        "--dtype", args.dtype,
        "--budget", str(args.budget),
        "--no-cuda-graphs",
        "--session-cache-gb", "0",
        "--gather-ms", "0",
        "--no-meta",
        "--host", args.host,
        "--port", str(args.port),
    ]
    if args.media_root:
        cmd.extend(["--media-root", args.media_root])
    return subprocess.call(cmd, env=env)


def cmd_init_ci(args: argparse.Namespace) -> int:
    rel_path, content = render_ci_template(
        args.target,
        build_cmd=args.build_cmd,
        serve_cmd=args.serve_cmd,
        url=args.url,
    )
    dest = Path(args.dir).resolve() / rel_path
    if dest.exists() and not args.force:
        print(f"Refusing to overwrite existing {dest} (pass --force to replace)", file=sys.stderr)
        return 1
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(content, encoding="utf-8")
    if args.target == "hook":
        dest.chmod(0o755)
    print(f"Wrote {dest}")
    return 0


def cmd_flow(args: argparse.Namespace) -> int:
    cfg = _apply_guardrail_overrides(args, GateConfig())
    spec = FlowSpec.from_file(args.spec)
    if getattr(args, "require_five_states", False) or getattr(args, "required_states", ""):
        spec.required_states = parse_required_states(
            [*spec.required_states, *parse_required_states(getattr(args, "required_states", ""))],
            require_five_states=bool(spec.require_five_states or getattr(args, "require_five_states", False)),
        )
    if getattr(args, "no_slop_check", False):
        spec.check_slop = False
    out_dir = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="ui-gate-flow-"))
    out_dir.mkdir(parents=True, exist_ok=True)

    report = run_flow(
        spec=spec,
        cfg=cfg,
        out_dir=out_dir,
        url_override=args.url or None,
        viewport_override=args.viewport or None,
        use_systemone=not args.no_systemone,
    )
    if cfg.strict_merge_gate and report.overall_verdict == "ABSTAIN":
        report.overall_verdict = "FAIL"
        report.findings.append("Strict merge gate rejected ABSTAIN verdict")
    data = report.to_dict()
    (out_dir / "flow_report.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    (out_dir / "flow_report.md").write_text(render_flow_markdown_report(report), encoding="utf-8")

    if args.json:
        print(json.dumps(data, indent=2))
    else:
        print(
            f"\nui-gate flow [{report.name}] {report.target_url} ({report.viewport[0]}x{report.viewport[1]}) "
            f"-> {report.overall_verdict} ({report.total_duration_ms:.0f} ms, CLS={report.cls_total:.4f})"
        )
        for s in report.steps:
            b_txt = f"/{s.budget_ms:.0f}ms" if (s.budget_ms is not None and s.budget_ms > 0) else ""
            print(
                f"  {s.index:02d}. [{s.status:4s}] {s.action:11s} {s.label:32s} "
                f"+{s.t_ms:6.0f}ms (Δ{s.delta_ms:5.1f}ms{b_txt}, CLS+{s.cls_delta:.4f})"
            )
            if s.status == "FAIL" and s.detail:
                print(f"      -> {s.detail}")
        if report.systemone:
            s1 = report.systemone
            if s1.verdict == "SKIP":
                reason = s1.findings[0] if s1.findings else "skipped"
                print(f"  [systemone] SKIP ({reason})")
            else:
                print(
                    f"  [systemone] {s1.verdict} (frames={s1.frames_sent}, mean={s1.mean_noul:.3f}, "
                    f"friction={s1.primary_flow_friction}, {s1.elapsed_ms:.0f}ms)"
                )
        print(f"  reports: {out_dir / 'flow_report.md'} | {out_dir / 'flow_report.json'}")

    return 0 if report.overall_verdict in ("PASS", "SKIP") else (2 if report.overall_verdict == "ABSTAIN" else 1)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ui-gate", description="Composable 4-tier automated UI design gate")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="Capture URL and run 4-tier UI gate")
    r.add_argument("url", help="Target URL to audit")
    r.add_argument("--mode", choices=["fast", "signoff"], default="fast", help="fast=Tiers 1-3 (+T4 on abstain/fail); signoff=always T4")
    r.add_argument(
        "--viewports",
        default="390x844,1280x800",
        help="Comma-separated WxH viewports or presets (fold-cover,fold-inner,tablet,tablet-landscape,desktop,foldable-tablet)",
    )
    r.add_argument("--tabs", default="", help="Comma-separated slug:css-selector clicks per viewport")
    r.add_argument(
        "--states-file",
        "--states",
        dest="states_file",
        default="",
        help="Path to declarative JSON interactive state-sweep config (modals/drawers/tabs)",
    )
    r.add_argument("--tiers", default="", help="Comma-separated tier names to run (default: all registered)")
    r.add_argument("--override-css", default="", help="Local CSS file to inject over matching stylesheet via CDP Fetch")
    r.add_argument("--override-pattern", default="*styles.css*", help="URL glob pattern for --override-css")
    r.add_argument("--media-root", default="", help="Shared media root directory for Tier 3 zero-base64 reads")
    r.add_argument("--out-dir", default="", help="Directory for captured screenshots")
    r.add_argument("--report-json", default="", help="Optional path to save JSON report")
    r.add_argument("--settle-s", type=float, default=2.0, help="Initial page settle delay (seconds)")
    r.add_argument(
        "--runtime-checks",
        default="",
        help="Tier-1 runtime invariants: 'all', 'none', or comma-separated scroll-stability,dom-churn,event-idempotency",
    )
    r.add_argument("--poll-ticks", type=int, default=None, help="Number of poll/telemetry ticks for UI-T1-SCROLL-STABILITY (default: 2)")
    r.add_argument("--poll-tick-ms", type=int, default=None, help="Wait duration per poll tick in milliseconds (default: 350)")
    r.add_argument("--poll-trigger-expr", default="", help="Optional JS expression triggering a synthetic telemetry refresh per tick")
    r.add_argument("--scroll-tolerance-px", type=float, default=None, help="Max allowed |scrollTop delta| in px (default: 2)")
    r.add_argument("--max-dom-churn", type=int, default=None, help="Max allowed childList added/removed nodes over unchanged poll cycle (default: 0)")
    r.add_argument("--dom-churn-ignore-selector", default="", help="Optional CSS selector excluded from UI-T1-DOM-CHURN")
    r.add_argument("--paste-selector", default="", help="Optional target CSS selector for UI-T1-EVENT-IDEMPOTENCY synthetic paste")
    r.add_argument("--attachment-selector", default="", help="Optional attachment item CSS selector for paste idempotency count")
    r.add_argument("--click-selector", default="", help="Optional target CSS selector for UI-T1-EVENT-IDEMPOTENCY synthetic click")
    r.add_argument("--max-cls", type=float, default=None, help="Maximum total Cumulative Layout Shift budget (default: 0.10, <0 disables)")
    r.add_argument("--max-cls-delta", type=float, default=None, help="Maximum per-state CLS delta budget (default: 0.05, <0 disables)")
    r.add_argument("--max-load-ms", type=float, default=None, help="Maximum page load latency budget in ms (default: 5000, 0 disables)")
    r.add_argument("--max-fcp-ms", type=float, default=None, help="Maximum First Contentful Paint budget in ms (default: 1800, 0 disables)")
    r.add_argument("--max-action-ms", type=float, default=None, help="Maximum state-transition action latency budget in ms (default: 1000, 0 disables)")
    r.add_argument("--no-slop-check", action="store_true", help="Disable deterministic generic-AI-slop DOM/CSS/copy check (UI-T1-SLOP)")
    r.add_argument("--slop-ignore-selector", default="", help="Optional CSS selector excluded from UI-T1-SLOP checks")
    r.add_argument("--require-five-states", action="store_true", help="Require all 5 canonical UI states (empty, loading, streaming, error, dense) to be captured and pass")
    r.add_argument("--required-states", default="", help="Comma-separated required state names/kinds that must be captured and pass per viewport")
    r.add_argument("--strict", "--merge-gate", dest="strict", action="store_true", help="Strict merge-gate mode: fail closed on ABSTAIN as well as FAIL")
    r.add_argument("--json", action="store_true", help="Emit JSON report to stdout")
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("compare", help="Run Tier 4 position-swapped pairwise comparison on before/after PNGs or dirs")
    c.add_argument("before", help="Before PNG file or capture directory")
    c.add_argument("after", help="After PNG file or capture directory")
    c.add_argument("--label", default="", help="Screen label for single-file compare")
    c.add_argument("--json", action="store_true")
    c.set_defaults(func=cmd_compare)

    s = sub.add_parser("serve-int8", help="Serve a System-One decision model with Ampere sm_86+ INT8 Flide plugin")
    s.add_argument("--model", default=os.environ.get("UI_GATE_SYSTEMONE_MODEL", "OmniJev/OneJev1.6-4B"))
    s.add_argument("--gpu", type=int, default=None, help="Isolate a specific CUDA GPU index via CUDA_VISIBLE_DEVICES")
    s.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    s.add_argument("--vit-mode", default="mlp", choices=["0", "graphs", "mlp", "full"])
    s.add_argument("--budget", type=int, default=2048)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8082)
    s.add_argument("--media-root", default="")
    s.set_defaults(func=cmd_serve_int8)

    ci = sub.add_parser("init-ci", help="Scaffold a portable Forgejo/GitHub workflow or pre-push hook")
    ci.add_argument("--target", choices=["forgejo", "github", "hook"], default="forgejo")
    ci.add_argument("--dir", default=".", help="Target repository root directory")
    ci.add_argument("--build-cmd", default="npm ci && npm run build", help="Build command for CI workflow")
    ci.add_argument(
        "--serve-cmd",
        default="npx vite preview --host 127.0.0.1 --port 4173 --strictPort",
        help="Background preview server command for CI workflow",
    )
    ci.add_argument("--url", default="http://127.0.0.1:4173/", help="Loopback URL audited by ui-gate")
    ci.add_argument("--force", action="store_true", help="Overwrite existing file if present")
    ci.set_defaults(func=cmd_init_ci)

    fl = sub.add_parser("flow", help="Run a declarative UX flow with CDP latency/CLS budgets and Mermaid reports")
    fl.add_argument("--spec", required=True, help="Path to declarative JSON flow spec")
    fl.add_argument("--url", default="", help="Optional runtime URL override for the flow")
    fl.add_argument("--viewport", default="", help="Viewport preset ('mobile', 'desktop') or 'WxH'")
    fl.add_argument("--out", default="", help="Output directory for flow_report.json, flow_report.md, and keyframes")
    fl.add_argument("--no-systemone", action="store_true", help="Skip multi-frame /v1/systemone temporal evaluation")
    fl.add_argument("--require-five-states", action="store_true", help="Require all 5 canonical UI states (empty, loading, streaming, error, dense) to be visited and pass")
    fl.add_argument("--required-states", default="", help="Comma-separated required state names/kinds for flow coverage")
    fl.add_argument("--no-slop-check", action="store_true", help="Disable deterministic generic-AI-slop DOM/CSS/copy check")
    fl.add_argument("--strict", "--merge-gate", dest="strict", action="store_true", help="Strict merge-gate mode: fail closed on ABSTAIN as well as FAIL")
    fl.add_argument("--json", action="store_true", help="Emit JSON report to stdout")
    fl.set_defaults(func=cmd_flow)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
