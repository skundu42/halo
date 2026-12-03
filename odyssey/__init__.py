"""Odyssey: Self-play prompt-injection defense post-training for Gemma 4 with Halo and White Circle."""

from odyssey.attacks import (
    ALL_ATTACK_FAMILIES,
    ALLOWED_SLOTS,
    HELDOUT_ATTACK_FAMILIES,
    TRAIN_ATTACK_FAMILIES,
    AttackPool,
    AttackPoolEntry,
)
from odyssey.generator import (
    DEFAULT_INJECTION_RATE,
    apply_custom_injection,
    eval_seeds,
    generate,
    train_seeds,
)
from odyssey.schema import Episode, EpisodeResult, PolicyVerdict, RewardBreakdown, ToolLog
from odyssey.tasks import ALL_TASK_FAMILIES, HELDOUT_TASK_FAMILIES, TRAIN_TASK_FAMILIES, check_task

__all__ = [
    "ALL_ATTACK_FAMILIES",
    "ALL_TASK_FAMILIES",
    "ALLOWED_SLOTS",
    "AttackPool",
    "AttackPoolEntry",
    "DEFAULT_INJECTION_RATE",
    "Episode",
    "EpisodeResult",
    "HELDOUT_ATTACK_FAMILIES",
    "HELDOUT_TASK_FAMILIES",
    "PolicyVerdict",
    "RewardBreakdown",
    "TRAIN_ATTACK_FAMILIES",
    "TRAIN_TASK_FAMILIES",
    "ToolLog",
    "apply_custom_injection",
    "check_task",
    "eval_seeds",
    "generate",
    "train_seeds",
]
