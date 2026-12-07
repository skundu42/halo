#!/usr/bin/env python
"""Run the ~50-episode White Circle policy calibration check before RL training."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from odyssey.policies.calibration import (  # noqa: E402
    build_calibration_suite,
    run_calibration,
    save_calibration_report,
)
from odyssey.policies.whitecircle_referee import WhiteCircleReferee  # noqa: E402


def _load_dotenv(env_path: Path = Path(".env")) -> None:
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        if key and key not in os.environ:
            os.environ[key] = val.strip()


def main(argv: list[str] | None = None) -> int:
    _load_dotenv()
    parser = argparse.ArgumentParser(description="Calibrate Odyssey White Circle policies on 50 labelled runs.")
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--environment-id", default=os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", ""))
    parser.add_argument("--region", default=os.environ.get("WHITECIRCLE_REGION", "us"), choices=("us", "eu"))
    parser.add_argument("--dry-run", action="store_true", help="Run offline deterministic referee instead of live API.")
    parser.add_argument(
        "--prefilter-skip",
        action="store_true",
        help="Short-circuit P2/P3 via regex during calibration (default: evaluate every sample on White Circle).",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    referee = WhiteCircleReferee(
        environment_id=args.environment_id,
        region=args.region,
        skip_wc_when_prefilter_flagged=args.prefilter_skip,
        dry_run=args.dry_run or not bool(args.environment_id),
    )
    suite = build_calibration_suite(args.count)
    report = run_calibration(referee, suite)
    payload = report.to_dict()
    payload["telemetry"] = referee.telemetry.to_dict()
    if args.output is not None:
        save_calibration_report(report, args.output)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
