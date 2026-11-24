"""Composable, plugin-extensible functional core for the 4-tier UI design gate."""
from __future__ import annotations

import importlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol

from .config import GateConfig


@dataclass
class ScreenSample:
    """One captured screen state (viewport + route/tab + raw/normalized PNG + DOM telemetry)."""
    slug: str
    label: str
    viewport: tuple[int, int]
    raw_path: Path
    norm_path: Path
    dom_metrics: dict[str, Any] = field(default_factory=dict)
    tier_results: dict[str, "TierResult"] = field(default_factory=dict)


@dataclass
class TierResult:
    """Normalized output returned by every tier plugin."""
    tier: str
    verdict: str  # "PASS" | "ABSTAIN" | "FAIL" | "SKIP"
    elapsed_ms: float
    metrics: dict[str, Any] = field(default_factory=dict)
    findings: list[str] = field(default_factory=list)


class TierPlugin(Protocol):
    """Minimal functional plugin contract — any callable or object implementing run()."""
    name: str
    order: int

    def run(self, sample: ScreenSample, ctx: "GateContext") -> TierResult: ...


@dataclass
class GateContext:
    config: GateConfig
    mode: str = "fast"  # "fast" (Tiers 1-3, escalate only on abstain/fail if VLM configured) | "signoff" (always Tier 4)
    media_root: Path | None = None
    required_states: tuple[str, ...] = ()
    strict: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class GateReport:
    mode: str
    target_url: str
    overall_verdict: str
    elapsed_ms: float
    samples: list[ScreenSample]
    state_coverage: dict[str, Any] | None = None
    findings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        rule_buckets: dict[str, list[str]] = {}
        guardrail_buckets: dict[str, list[str]] = {}
        for s in self.samples:
            t1 = s.tier_results.get("tier1_dom")
            if t1 and isinstance(t1.metrics, dict):
                rules = t1.metrics.get("runtimeRules")
                if isinstance(rules, dict):
                    for rule_id, verdict in rules.items():
                        rule_buckets.setdefault(str(rule_id), []).append(str(verdict))
                g_rules = t1.metrics.get("guardrailRules")
                if isinstance(g_rules, dict):
                    for rule_id, verdict in g_rules.items():
                        guardrail_buckets.setdefault(str(rule_id), []).append(str(verdict))
        runtime_invariants = {
            rule_id: aggregate_verdict(verdicts)
            for rule_id, verdicts in rule_buckets.items()
        }
        guardrail_rules = {
            rule_id: aggregate_verdict(verdicts)
            for rule_id, verdicts in guardrail_buckets.items()
        }
        if self.state_coverage and self.state_coverage.get("verdict") != "SKIP":
            guardrail_rules["UI-T1-FIVE-STATE"] = str(self.state_coverage["verdict"])
        out: dict[str, Any] = {
            "mode": self.mode,
            "target_url": self.target_url,
            "overall_verdict": self.overall_verdict,
            "elapsed_ms": round(self.elapsed_ms, 1),
            "overall_pass": self.overall_verdict == "PASS",
            "samples": [
                {
                    "slug": s.slug,
                    "label": s.label,
                    "viewport": f"{s.viewport[0]}x{s.viewport[1]}",
                    "raw_path": str(s.raw_path),
                    "norm_path": str(s.norm_path),
                    "tiers": {
                        name: {
                            "verdict": r.verdict,
                            "elapsed_ms": round(r.elapsed_ms, 1),
                            "metrics": r.metrics,
                            "findings": r.findings,
                        }
                        for name, r in s.tier_results.items()
                    },
                }
                for s in self.samples
            ],
        }
        if runtime_invariants:
            out["runtime_invariants"] = runtime_invariants
        if guardrail_rules:
            out["guardrail_rules"] = guardrail_rules
        if self.state_coverage and self.state_coverage.get("required"):
            out["state_coverage"] = self.state_coverage
        if self.findings:
            out["findings"] = list(self.findings)
        return out


class TierRegistry:
    """Composable ordered registry of UI gate tier plugins."""

    def __init__(self) -> None:
        self._plugins: dict[str, TierPlugin] = {}

    def register(self, plugin: TierPlugin) -> "TierRegistry":
        self._plugins[plugin.name] = plugin
        return self

    def unregister(self, name: str) -> "TierRegistry":
        self._plugins.pop(name, None)
        return self

    def ordered(self, include: Iterable[str] | None = None) -> list[TierPlugin]:
        selected = set(include) if include is not None else None
        items = [p for p in self._plugins.values() if selected is None or p.name in selected]
        return sorted(items, key=lambda p: (p.order, p.name))

    def load_external(self, spec: str) -> "TierRegistry":
        """Load external plugins specified as 'module.path:factory,module2:factory'."""
        for raw in (s.strip() for s in spec.split(",") if s.strip()):
            mod_name, _, attr = raw.partition(":")
            if not attr:
                raise ValueError(f"Invalid plugin spec {raw!r}; expected 'module:callable'")
            mod = importlib.import_module(mod_name)
            factory: Callable[[], TierPlugin] = getattr(mod, attr)
            plugin = factory()
            self.register(plugin)
        return self


def aggregate_verdict(verdicts: Iterable[str]) -> str:
    vs = [v for v in verdicts if v != "SKIP"]
    if not vs:
        return "SKIP"
    if "FAIL" in vs:
        return "FAIL"
    if "ABSTAIN" in vs:
        return "ABSTAIN"
    return "PASS"


def run_pipeline(
    samples: list[ScreenSample],
    registry: TierRegistry,
    ctx: GateContext,
    target_url: str = "",
    tiers: Iterable[str] | None = None,
) -> GateReport:
    """Execute registered tier plugins functionally across all captured screen samples."""
    from .tiers.tier1_guardrails import evaluate_state_coverage, parse_required_states

    t0 = time.perf_counter()
    ordered = registry.ordered(include=tiers)
    all_verdicts: list[str] = []

    for sample in samples:
        for plugin in ordered:
            res = plugin.run(sample, ctx)
            sample.tier_results[plugin.name] = res
            all_verdicts.append(res.verdict)

    req_states = ctx.required_states or parse_required_states(
        ctx.config.required_states,
        require_five_states=ctx.config.require_five_states,
    )
    coverage: dict[str, Any] | None = None
    report_findings: list[str] = []
    if req_states:
        coverage = evaluate_state_coverage(samples, req_states)
        all_verdicts.append(str(coverage["verdict"]))
        report_findings.extend(list(coverage.get("findings") or []))

    overall = aggregate_verdict(all_verdicts)
    if (ctx.strict or ctx.config.strict_merge_gate) and overall == "ABSTAIN":
        overall = "FAIL"
        report_findings.append("Strict merge gate rejected ABSTAIN verdict")

    return GateReport(
        mode=ctx.mode,
        target_url=target_url,
        overall_verdict=overall,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        samples=samples,
        state_coverage=coverage,
        findings=report_findings,
    )
