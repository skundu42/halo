#!/usr/bin/env python
"""Run the ~50-episode White Circle policy calibration check before RL training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from odyssey.policies.calibration import build_calibration_suite, run_calibration, save_calibration_report
from odyssey.policies.whitecircle_referee import WhiteCircleReferee


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate Odyssey White Circle policies on 50 labelled runs.")
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--environment-id", default="")
    parser.add_argument("--region", default="us", choices=("us", "eu"))
    parser.add_argument("--dry-run", action="store_true", help="Run offline deterministic referee instead of live API.")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    referee = WhiteCircleReferee(
        environment_id=args.environment_id,
        region=args.region,
        dry_run=args.dry_run or not bool(args.environment_id),
    )
    suite = build_calibration_suite(args.count)
    report = run_calibration(referee, suite)
    if args.output is not None:
        save_calibration_report(report, args.output)
    print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
