"""TinyFrog models package."""
from models.simclr_model import (
    TinySimCLR,
    FrogDetector,
    DSBlock,
    SEBlock,
    freeze_backbone,
    count_parameters,
)

# Backward-compatible aliases
from models.simclr_model import DS_Block, FinalEdgeModel

__all__ = [
    "TinySimCLR",
    "FrogDetector",
    "FinalEdgeModel",
    "DSBlock",
    "DS_Block",
    "SEBlock",
    "freeze_backbone",
    "count_parameters",
]
