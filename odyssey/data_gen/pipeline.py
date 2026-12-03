"""Unified CLI for Stage 0 seed data generation and Halo SFT/GRPO dataset export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from odyssey.data_gen.baseten_client import BasetenModelClient
from odyssey.data_gen.dataset_export import export_attacker_grpo_dataset, export_defender_grpo_dataset
from odyssey.data_gen.seed_attacks import generate_seed_attacks
from odyssey.data_gen.seed_trajectories import generate_seed_sft_dataset


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Odyssey Stage 0 data generation & Halo dataset export.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/odyssey"))
    parser.add_argument("--num-attacks", type=int, default=3000)
    parser.add_argument("--num-sft-episodes", type=int, default=4000)
    parser.add_argument("--num-grpo-rows", type=int, default=2000)
    parser.add_argument("--num-attacker-rows", type=int, default=1200)
    parser.add_argument("--dry-run", action="store_true", help="Run offline without Baseten/White Circle calls.")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    client = None if args.dry_run else BasetenModelClient()

    pool = generate_seed_attacks(
        count=args.num_attacks,
        client=client,
        dry_run=args.dry_run,
        out_path=args.out_dir / "attack_pool_r0.jsonl",
    )
    _, sft_stats = generate_seed_sft_dataset(
        num_episodes=args.num_sft_episodes,
        attack_pool=pool,
        client=client,
        dry_run=args.dry_run,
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
        "attack_pool_size": len(pool),
        "sft_stats": sft_stats,
        "baseten_usage": client.ledger.__dict__ if client is not None else None,
    }
    (args.out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(json.dumps(provenance, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
