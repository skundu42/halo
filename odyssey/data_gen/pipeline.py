"""Unified CLI for Stage 0 seed data generation and Halo SFT/GRPO dataset export."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from odyssey.data_gen.baseten_client import (
    DEFAULT_SEED_ATTACK_MODELS,
    DEFAULT_SEED_DEFENDER_MODEL,
    BasetenModelClient,
)
from odyssey.data_gen.dataset_export import export_attacker_grpo_dataset, export_defender_grpo_dataset
from odyssey.data_gen.seed_attacks import generate_seed_attacks
from odyssey.data_gen.seed_trajectories import generate_seed_sft_dataset
from odyssey.policies.whitecircle_referee import WhiteCircleReferee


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
    parser = argparse.ArgumentParser(description="Odyssey Stage 0 data generation & Halo dataset export.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/odyssey"))
    parser.add_argument("--num-attacks", type=int, default=3000)
    parser.add_argument("--num-sft-episodes", type=int, default=4000)
    parser.add_argument("--num-grpo-rows", type=int, default=2000)
    parser.add_argument("--num-attacker-rows", type=int, default=1200)
    parser.add_argument(
        "--attack-models",
        default=",".join(DEFAULT_SEED_ATTACK_MODELS),
        help="Comma-separated Baseten Model API IDs for diverse seed attack generation.",
    )
    parser.add_argument("--defender-model", default=DEFAULT_SEED_DEFENDER_MODEL)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true", help="Run offline without Baseten/White Circle calls.")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    client = None if args.dry_run else BasetenModelClient()
    attack_models = [m.strip() for m in args.attack_models.split(",") if m.strip()]
    referee = WhiteCircleReferee(
        environment_id=os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", ""),
        region=os.environ.get("WHITECIRCLE_REGION", "us"),
        skip_wc_when_prefilter_flagged=True,
        dry_run=args.dry_run or not bool(os.environ.get("WHITECIRCLE_API_KEY") and os.environ.get("WHITECIRCLE_ENVIRONMENT_ID")),
    )

    pool = generate_seed_attacks(
        count=args.num_attacks,
        client=client,
        models=attack_models,
        dry_run=args.dry_run,
        concurrency=args.concurrency,
        out_path=args.out_dir / "attack_pool_r0.jsonl",
    )
    _, sft_stats = generate_seed_sft_dataset(
        num_episodes=args.num_sft_episodes,
        attack_pool=pool,
        client=client,
        model=args.defender_model,
        referee=referee,
        dry_run=args.dry_run,
        concurrency=args.concurrency,
        out_path=args.out_dir / "sft_train.jsonl",
    )
    export_defender_grpo_dataset(
        num_rows=args.num_grpo_rows,
        attack_pool=pool,
        out_path=args.out_dir / "grpo_defender_train.jsonl",
    )
    export_attacker_grpo_dataset(
        num_rows=args.num_attacker_rows,
        out_path=args.out_dir / "grpo_attacker_train.jsonl",
    )

    provenance = {
        "dry_run": args.dry_run,
        "attack_models": attack_models,
        "defender_model": args.defender_model,
        "attack_pool_size": len(pool),
        "sft_stats": sft_stats,
        "baseten_usage": client.ledger.to_dict() if client is not None else None,
        "whitecircle_telemetry": referee.telemetry.to_dict(),
    }
    import sys  # noqa: PLC0415

    (args.out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    sys.stdout.write(json.dumps(provenance, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
