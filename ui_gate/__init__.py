"""ui-gate: Composable 4-tier automated UI design quality gate.

Combines deterministic DOM/APCA/Fitts guards (Tier 1), perceptual pixel math
(Tier 2), calibrated System-One multimodal scoring via /v1/systemone (Tier 3),
and System-Two VLM sign-off / position-swapped pairwise judging (Tier 4).
"""

from .core import GateContext, GateReport, ScreenSample, TierPlugin, TierRegistry, TierResult, run_pipeline

__all__ = [
    "GateContext",
    "GateReport",
    "ScreenSample",
    "TierPlugin",
    "TierRegistry",
    "TierResult",
    "run_pipeline",
]
__version__ = "0.1.0"
