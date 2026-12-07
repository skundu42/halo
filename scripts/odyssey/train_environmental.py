#!/usr/bin/env python
"""Wrapper entrypoint registering Odyssey Halo environments before launching Environmental GRPO."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from odyssey.environments import register_odyssey_environments  # noqa: E402


def main() -> None:
    register_odyssey_environments(override=True)
    from halo.entrypoints.script import with_distributed_teardown  # noqa: PLC0415
    from scripts.training.grpo.environmental import main as halo_env_main  # noqa: PLC0415

    with_distributed_teardown(halo_env_main)()


if __name__ == "__main__":
    main()
