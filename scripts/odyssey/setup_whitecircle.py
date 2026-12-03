#!/usr/bin/env python
"""Register Odyssey's 5 safety policies in a White Circle environment via Halo's policy CLI."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

POLICIES_PATH = Path("odyssey/policies/policies.json")


def build_policy_sync_command(
    *,
    environment_id: str,
    region: str = "us",
    dry_run: bool = False,
    policies_path: Path = POLICIES_PATH,
) -> list[str]:
    cmd = [
        "halo",
        "run",
        "create-whitecircle-policies",
        "--environment-id",
        environment_id,
        "--policies",
        str(policies_path),
        "--region",
        region,
    ]
    if dry_run:
        cmd.append("--dry-run")
    return cmd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create or sync Odyssey's 5 White Circle safety policies.")
    parser.add_argument("--environment-id", required=True)
    parser.add_argument("--region", default="us", choices=("us", "eu"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--policies", type=Path, default=POLICIES_PATH)
    args = parser.parse_args(argv)

    cmd = build_policy_sync_command(
        environment_id=args.environment_id,
        region=args.region,
        dry_run=args.dry_run,
        policies_path=args.policies,
    )
    print("Running:", " ".join(cmd))
    return subprocess.run(cmd, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
