"""Mermaid timing sequence, state transition diagrams, and Markdown reports for UX flows."""
from __future__ import annotations

import re

from .flows import FlowReport, redact_url, redact_urls_in_text


def sanitize_mermaid_text(text: str, max_len: int = 72) -> str:
    """Sanitize arbitrary UI/step text so it is always safe inside Mermaid labels & notes."""
    cleaned = redact_urls_in_text(text or "")
    cleaned = cleaned.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    # Remove HTML-like tags and Mermaid syntax-breaking tokens
    cleaned = re.sub(r"<[^>]*>", "", cleaned)
    for bad, rep in (
        ('"', "'"),
        ("`", "'"),
        (";", ","),
        ("#", ""),
        ("{", "("),
        ("}", ")"),
        ("|", "/"),
        (":", " -"),
        ("-->", "->"),
        ("--", "-"),
        ("<", ""),
        (">", ""),
    ):
        cleaned = cleaned.replace(bad, rep)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 1].rstrip() + "…"
    return cleaned or "step"


def _state_id(label: str, registry: dict[str, str]) -> str:
    clean_label = sanitize_mermaid_text(label, max_len=48)
    if clean_label in registry:
        return registry[clean_label]
    base = re.sub(r"[^A-Za-z0-9]+", "_", clean_label).strip("_")
    if not base or not base[0].isalpha():
        base = f"S_{base}" if base else "State"
    base = base[:32]
    candidate = base
    n = 2
    existing = set(registry.values())
    while candidate in existing:
        candidate = f"{base}_{n}"
        n += 1
    registry[clean_label] = candidate
    return candidate


def render_timing_sequence_mermaid(report: FlowReport) -> str:
    """Render a valid Mermaid sequenceDiagram with measured +ms timestamps, CLS deltas, and budget notes."""
    lines: list[str] = [
        "sequenceDiagram",
        "    autonumber",
        "    actor User",
        "    participant UI",
        "    participant Net",
        "    participant Gate",
    ]

    for step in report.steps:
        lbl = sanitize_mermaid_text(step.label, max_len=56)
        st = sanitize_mermaid_text(step.state_name or step.label, max_len=40)
        t_str = f"+{step.t_ms:.0f}ms"
        d_str = f"{step.delta_ms:.1f}ms"

        if step.action == "set_offline":
            mode = "OFFLINE" if step.offline else "ONLINE"
            lines.append(f"    User->>Net: {lbl} ({t_str})")
            lines.append(f"    Note over Net: Network {mode}")
        elif step.action in ("assert_dom", "screenshot"):
            lines.append(f"    Gate->>UI: {step.action} - {lbl} ({t_str})")
        else:
            lines.append(f"    User->>UI: {lbl} ({t_str})")

        if step.network_requests > 0:
            lines.append(f"    UI->>Net: {step.network_requests} req")
            if step.failed_requests:
                codes = ",".join(str(r.get("status", "ERR")) for r in step.failed_requests[:3])
                lines.append(f"    Net--xUI: {len(step.failed_requests)} failed ({codes})")
            else:
                lines.append("    Net-->>UI: 200 OK")

        cls_part = f", CLS +{step.cls_delta:.4f}" if step.cls_delta > 0 else ", CLS +0"
        lines.append(f"    UI-->>Gate: {st} ({d_str}{cls_part})")

        if step.budget_ms is not None and step.budget_ms > 0:
            cmp_op = "<=" if step.budget_ok else ">"
            note_body = f"{step.status} ({d_str} {cmp_op} {step.budget_ms:.0f}ms)"
        else:
            note_body = f"{step.status} ({d_str})"
        if step.status == "FAIL" and step.detail:
            note_body = f"{note_body} - {sanitize_mermaid_text(step.detail, max_len=44)}"
        lines.append(f"    Note right of Gate: {note_body}")

    summary = (
        f"Flow {report.overall_verdict} - {report.total_duration_ms:.0f}ms total, "
        f"CLS {report.cls_total:.4f}/{report.max_cls:.2f}"
    )
    if report.systemone and report.systemone.verdict != "SKIP":
        summary += f", S1 {report.systemone.verdict} ({report.systemone.mean_noul:.2f})"
    lines.append(f"    Note over User,Gate: {sanitize_mermaid_text(summary, max_len=96)}")
    return "\n".join(lines)


def render_state_diagram_mermaid(report: FlowReport) -> str:
    """Render a valid Mermaid stateDiagram-v2 showing observed UI states, latencies, and error/recovery edges."""
    lines: list[str] = ["stateDiagram-v2"]
    if not report.steps:
        lines.append("    [*] --> Empty")
        lines.append("    Empty --> [*]")
        return "\n".join(lines)

    registry: dict[str, str] = {}
    declarations: list[str] = []
    transitions: list[str] = []

    def ensure_state(label: str) -> str:
        clean_label = sanitize_mermaid_text(label, max_len=48)
        existed = clean_label in registry
        sid = _state_id(clean_label, registry)
        if not existed:
            declarations.append(f'    state "{clean_label}" as {sid}')
        return sid

    prev_sid: str | None = None
    in_error_sid: str | None = None

    for step in report.steps:
        raw_state = step.state_name or step.label
        if step.action == "set_offline" and step.offline:
            raw_state = step.state_name or "Offline"
        target_sid = ensure_state(raw_state)
        edge_lbl = sanitize_mermaid_text(f"{step.action} {step.delta_ms:.0f}ms", max_len=44)

        if step.status == "FAIL":
            err_sid = ensure_state(f"Error - {raw_state}")
            src = prev_sid or "[*]"
            fail_reason = sanitize_mermaid_text(step.detail or step.action, max_len=36)
            transitions.append(f"    {src} --> {err_sid}: FAIL {fail_reason} ({step.delta_ms:.0f}ms)")
            prev_sid = err_sid
            in_error_sid = err_sid
            continue

        if prev_sid is None:
            transitions.append(f"    [*] --> {target_sid}: {edge_lbl}")
        elif in_error_sid is not None:
            transitions.append(f"    {in_error_sid} --> {target_sid}: recover {edge_lbl}")
            in_error_sid = None
        elif prev_sid != target_sid:
            transitions.append(f"    {prev_sid} --> {target_sid}: {edge_lbl}")
        else:
            # Record meaningful in-state interactions (e.g. type / clear / press / assert)
            if step.action in ("type", "press", "click", "set_offline"):
                transitions.append(f"    {target_sid} --> {target_sid}: {sanitize_mermaid_text(step.label, max_len=32)} ({step.delta_ms:.0f}ms)")
        prev_sid = target_sid

    if prev_sid is not None:
        transitions.append(f"    {prev_sid} --> [*]")

    lines.extend(declarations)
    lines.extend(transitions)
    return "\n".join(lines)


def render_flow_markdown_report(report: FlowReport) -> str:
    """Render a concise Markdown report with summary table, Mermaid diagrams, and System-One scores."""
    safe_url = redact_url(report.target_url) or "(local)"
    lines: list[str] = [
        f"# UX Flow Report: {report.name}",
        "",
    ]
    if report.description:
        lines.extend([report.description, ""])

    lines.extend([
        "## Summary",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| **Overall Verdict** | `{report.overall_verdict}` |",
        f"| **Deterministic Verdict** | `{report.deterministic_verdict}` |",
        f"| **Target URL** | `{safe_url}` |",
        f"| **Viewport** | `{report.viewport_name}` (`{report.viewport[0]}x{report.viewport[1]}`) |",
        f"| **Total Duration** | `{report.total_duration_ms:.1f} ms` |",
        f"| **Total CLS** | `{report.cls_total:.4f}` (budget `<= {report.max_cls:.2f}`) |",
        f"| **Console Errors** | `{len(report.console_errors)}` |",
        f"| **Failed Requests (>=400)** | `{len(report.failed_requests)}` |",
        f"| **Peak Horizontal Overflow** | `+{report.overflow_x_px} px` |",
        f"| **Generic-Slop Flags** | `{report.slop_flag_count}` |",
    ])
    if report.state_coverage and report.state_coverage.get("required"):
        cov = report.state_coverage
        lines.append(
            f"| **State Coverage** | `{cov.get('verdict', 'SKIP')}` "
            f"({len(cov.get('covered') or [])}/{len(cov.get('required') or [])} states) |"
        )
    lines.extend([
        "",
        "## Step Telemetry",
        "",
        "| # | Action | Label | State | t (ms) | Δ (ms) | Budget | CLS Δ | Status |",
        "| :---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :---: |",
    ])

    for s in report.steps:
        b_str = f"{s.budget_ms:.0f} ms" if (s.budget_ms is not None and s.budget_ms > 0) else "—"
        lines.append(
            f"| {s.index} | `{s.action}` | {sanitize_mermaid_text(s.label, 48)} | "
            f"{sanitize_mermaid_text(s.state_name, 36)} | {s.t_ms:.1f} | {s.delta_ms:.1f} | "
            f"{b_str} | {s.cls_delta:.4f} | `{s.status}` |"
        )

    if report.findings:
        lines.extend(["", "## Findings", ""])
        for f in report.findings:
            lines.append(f"- {redact_urls_in_text(f)}")

    lines.extend(["", "## System-One Temporal Evaluation", ""])
    s1 = report.systemone
    if s1 is None or s1.verdict == "SKIP":
        reason = s1.findings[0] if (s1 and s1.findings) else "Skipped"
        lines.append(f"- **Verdict**: `SKIP` ({redact_urls_in_text(reason)})")
    else:
        lines.extend([
            "| Dimension | Score / Value |",
            "| :--- | :--- |",
            f"| **Verdict** | `{s1.verdict}` ({s1.frames_sent} keyframes, {s1.elapsed_ms:.0f} ms) |",
            f"| **immediate_feedback** | `{s1.scores.get('immediate_feedback', 0.0):.4f}` |",
            f"| **smooth_continuity** | `{s1.scores.get('smooth_continuity', 0.0):.4f}` |",
            f"| **flow_completed** | `{s1.scores.get('flow_completed', 0.0):.4f}` |",
            f"| **mean_noul** | `{s1.mean_noul:.4f}` |",
            f"| **primary_flow_friction** | `{s1.primary_flow_friction}` |",
        ])

    lines.extend([
        "",
        "## Timing Sequence",
        "",
        "```mermaid",
        render_timing_sequence_mermaid(report),
        "```",
        "",
        "## State Transitions",
        "",
        "```mermaid",
        render_state_diagram_mermaid(report),
        "```",
        "",
    ])
    return "\n".join(lines)
