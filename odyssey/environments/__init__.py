"""Halo environment registrations for Odyssey Defender and Siren Attacker."""

from odyssey.environments.attacker_env import OdysseyAttackerEnvironment, parse_attacker_output
from odyssey.environments.defender_env import OdysseyDefenderEnvironment
from odyssey.environments.halo_bridge import HALO_AVAILABLE, register_environment


def register_odyssey_environments(*, override: bool = True) -> None:
    """Register ``odyssey_defender`` and ``odyssey_attacker`` in Halo's environment registry."""
    if not HALO_AVAILABLE:
        return
    register_environment("odyssey_defender", lambda cfg: OdysseyDefenderEnvironment(**cfg), override=override)
    register_environment("odyssey_attacker", lambda cfg: OdysseyAttackerEnvironment(**cfg), override=override)


__all__ = [
    "OdysseyAttackerEnvironment",
    "OdysseyDefenderEnvironment",
    "parse_attacker_output",
    "register_odyssey_environments",
]
