"""ui-gate: Composable 4-tier automated UI design quality gate.

Combines deterministic DOM/APCA/Fitts guards (Tier 1), perceptual pixel math
(Tier 2), calibrated System-One multimodal scoring via /v1/systemone (Tier 3),
and System-Two VLM sign-off / position-swapped pairwise judging (Tier 4).
"""

from .core import GateContext, GateReport, ScreenSample, TierPlugin, TierRegistry, TierResult, run_pipeline
from .flows import FlowReport, FlowSpec, FlowStep, FlowStepResult, SystemOneFlowResult, run_flow
from .mermaid import render_flow_markdown_report, render_state_diagram_mermaid, render_timing_sequence_mermaid

__all__ = [
    "FlowReport",
    "FlowSpec",
    "FlowStep",
    "FlowStepResult",
    "GateContext",
    "GateReport",
    "ScreenSample",
    "SystemOneFlowResult",
    "TierPlugin",
    "TierRegistry",
    "TierResult",
    "render_flow_markdown_report",
    "render_state_diagram_mermaid",
    "render_timing_sequence_mermaid",
    "run_flow",
    "run_pipeline",
]
__version__ = "0.1.0"
