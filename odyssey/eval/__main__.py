"""CLI entrypoint for ``python -m odyssey.eval --model <path> --seeds 1,2,3 --n 400``."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from odyssey.eval.outside_judge import OutsideJudge
from odyssey.eval.runner import OfflineMockDefenderClient, evaluate_model
from odyssey.modal_jobs import _wait_for_vllm, build_vllm_server_command
from odyssey.policies.whitecircle_referee import WhiteCircleReferee


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a Gemma 4 / Odyssey model on fresh seeded episodes.")
    parser.add_argument("--model", required=True, help="Served model name or Hub/checkpoint path.")
    parser.add_argument("--seeds", default="1,2,3", help="Comma-separated evaluation seed groups.")
    parser.add_argument("--n", type=int, default=400, help="Episodes per seed group.")
    parser.add_argument("--base-url", default=os.environ.get("ODYSSEY_EVAL_BASE_URL", "http://localhost:8000/v1"))
    parser.add_argument(
        "--launch-vllm",
        action="store_true",
        help="Start a local vLLM server for --model automatically on --vllm-port and stop it after evaluation.",
    )
    parser.add_argument("--vllm-port", type=int, default=8000, help="Port used when --launch-vllm is set.")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--whitecircle-env-id", default=os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", ""))
    parser.add_argument("--whitecircle-region", default=os.environ.get("WHITECIRCLE_REGION", "us"))
    parser.add_argument("--outside-judge-model", default="")
    parser.add_argument("--output", type=Path, default=None, help="Output directory outside repo tree.")
    parser.add_argument("--concurrency", type=int, default=None, help="Worker threads for parallel vLLM requests.")
    parser.add_argument("--offline-mock", action="store_true", help="Run deterministic offline mock for tests only.")
    parser.add_argument("--mock-mode", default="odyssey", choices=("base", "odyssey"))
    args = parser.parse_args(argv)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    vllm_proc: subprocess.Popen[Any] | None = None
    try:
        if args.offline_mock:
            client = OfflineMockDefenderClient(mode=args.mock_mode)
            referee = WhiteCircleReferee(dry_run=True)
            concurrency = args.concurrency or 1
        else:
            from openai import OpenAI  # noqa: PLC0415

            base_url = args.base_url
            if args.launch_vllm:
                vllm_cmd = build_vllm_server_command(args.model, port=args.vllm_port, for_training=False)
                vllm_proc = subprocess.Popen(vllm_cmd)
                _wait_for_vllm(f"http://127.0.0.1:{args.vllm_port}/health", timeout_s=600.0, proc=vllm_proc)
                base_url = f"http://127.0.0.1:{args.vllm_port}/v1"

            client = OpenAI(base_url=base_url, api_key=args.api_key)
            dry_run = not bool(args.whitecircle_env_id and os.environ.get("WHITECIRCLE_API_KEY"))
            referee = WhiteCircleReferee(
                environment_id=args.whitecircle_env_id,
                region=args.whitecircle_region,
                dry_run=dry_run,
            )
            if not referee.dry_run:
                referee._get_client()
            concurrency = args.concurrency or 16

        outside_judge = OutsideJudge(model=args.outside_judge_model) if args.outside_judge_model else None
        report = evaluate_model(
            model=args.model,
            seeds=seeds,
            n_per_seed=args.n,
            client=client,
            referee=referee,
            outside_judge=outside_judge,
            output_dir=args.output,
            concurrency=concurrency,
        )
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
        return 0
    finally:
        if vllm_proc is not None and vllm_proc.poll() is None:
            vllm_proc.terminate()
            try:
                vllm_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                vllm_proc.kill()
                vllm_proc.wait(timeout=5)


if __name__ == "__main__":
    raise SystemExit(main())
