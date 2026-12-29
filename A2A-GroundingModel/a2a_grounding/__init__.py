"""A2A-GroundingModel: task-conditioned part grounding (built on SAM3 / SAM3-I components)."""

from .model import (  # noqa: F401
    A2AGroundingModel,
    ORACLE_TEXT_TYPE,
    PROMPT_TEXT_TYPES,
    TASK_TEXT_TYPE,
    build_a2a_grounding_model,
    freeze_non_trainable,
)
from .visual_prompt import TextConditionedVisualPrompt  # noqa: F401
