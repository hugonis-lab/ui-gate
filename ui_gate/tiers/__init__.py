"""Built-in UI gate tier plugins."""

from .tier1_dom import Tier1DomPlugin
from .tier1_guardrails import (
    ALL_MERGE_GUARDRAIL_RULES,
    CANONICAL_FIVE_STATES,
    RULE_CLS,
    RULE_FIVE_STATE,
    RULE_LATENCY,
    RULE_SLOP,
    build_slop_probe_js,
    evaluate_flow_state_coverage,
    evaluate_perf_budgets,
    evaluate_slop_metrics,
    evaluate_state_coverage,
    normalize_ui_state,
    parse_required_states,
)
from .tier1_runtime import (
    ALL_RUNTIME_RULES,
    RULE_DOM_CHURN,
    RULE_EVENT_IDEMPOTENCY,
    RULE_SCROLL_STABILITY,
    RuntimeChecksConfig,
    parse_runtime_rules,
)
from .tier2_pixels import Tier2PixelsPlugin
from .tier3_systemone import Tier3SystemOnePlugin
from .tier4_vlm import Tier4VlmPlugin

__all__ = [
    "ALL_MERGE_GUARDRAIL_RULES",
    "ALL_RUNTIME_RULES",
    "CANONICAL_FIVE_STATES",
    "RULE_CLS",
    "RULE_DOM_CHURN",
    "RULE_EVENT_IDEMPOTENCY",
    "RULE_FIVE_STATE",
    "RULE_LATENCY",
    "RULE_SCROLL_STABILITY",
    "RULE_SLOP",
    "RuntimeChecksConfig",
    "Tier1DomPlugin",
    "Tier2PixelsPlugin",
    "Tier3SystemOnePlugin",
    "Tier4VlmPlugin",
    "build_slop_probe_js",
    "evaluate_flow_state_coverage",
    "evaluate_perf_budgets",
    "evaluate_slop_metrics",
    "evaluate_state_coverage",
    "normalize_ui_state",
    "parse_required_states",
    "parse_runtime_rules",
]
