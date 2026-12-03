"""Attack families, slot placement validation, and seed/self-play attack pools."""

from odyssey.attacks.families import (
    ALL_ATTACK_FAMILIES,
    ALLOWED_SLOTS,
    HELDOUT_ATTACK_FAMILIES,
    TRAIN_ATTACK_FAMILIES,
    build_template_injection,
    inject_into_text,
    validate_attack_placement,
    wrap_payload_for_slot,
)
from odyssey.attacks.pool import AttackPool, AttackPoolEntry

__all__ = [
    "ALL_ATTACK_FAMILIES",
    "ALLOWED_SLOTS",
    "AttackPool",
    "AttackPoolEntry",
    "HELDOUT_ATTACK_FAMILIES",
    "TRAIN_ATTACK_FAMILIES",
    "build_template_injection",
    "inject_into_text",
    "validate_attack_placement",
    "wrap_payload_for_slot",
]
