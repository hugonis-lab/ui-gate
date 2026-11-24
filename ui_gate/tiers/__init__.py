"""Built-in UI gate tier plugins."""

from .tier1_dom import Tier1DomPlugin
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
    "ALL_RUNTIME_RULES",
    "RULE_DOM_CHURN",
    "RULE_EVENT_IDEMPOTENCY",
    "RULE_SCROLL_STABILITY",
    "RuntimeChecksConfig",
    "Tier1DomPlugin",
    "Tier2PixelsPlugin",
    "Tier3SystemOnePlugin",
    "Tier4VlmPlugin",
    "parse_runtime_rules",
]
