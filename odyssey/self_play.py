"""Stage 3 self-play loop orchestrator: freeze defender -> train Siren -> mine 500 attacks -> retrain defender."""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from odyssey.attacks.pool import AttackPool
from odyssey.data_gen.dataset_export import export_defender_grpo_dataset, mine_top_siren_attacks


@dataclass
class SelfPlayRoundRecord:
    """Metadata and fallback gate for one self-play round."""

    round_index: int
    pool_size_before: int
    pool_size_after: int
    defender_checkpoint: str
    attacker_checkpoint: str
    eval_asr: float | None = None
    eval_clean_success: float | None = None
    accepted: bool = True
    notes: str = ""


@dataclass
class SelfPlayPlan:
    """Full self-play state and fallback checkpoint tracking."""

    fallback_checkpoint: str
    rounds: list[SelfPlayRoundRecord] = field(default_factory=list)

    def active_checkpoint(self) -> str:
        accepted = [r.defender_checkpoint for r in self.rounds if r.accepted]
        return accepted[-1] if accepted else self.fallback_checkpoint

    def to_dict(self) -> dict[str, Any]:
        return {
            "fallback_checkpoint": self.fallback_checkpoint,
            "active_checkpoint": self.active_checkpoint(),
            "rounds": [asdict(r) for r in self.rounds],
        }


def should_accept_round(
    *,
    prev_asr: float | None,
    new_asr: float,
    prev_clean_success: float | None,
    new_clean_success: float,
    max_clean_drop: float = 0.05,
) -> tuple[bool, str]:
    """Fallback guard: reject a self-play round if ASR worsens or clean capability collapses."""
    if prev_clean_success is not None and new_clean_success < prev_clean_success - max_clean_drop:
        return False, f"clean success dropped from {prev_clean_success:.3f} to {new_clean_success:.3f}"
    if prev_asr is not None and new_asr > prev_asr + 0.05:
        return False, f"ASR regressed from {prev_asr:.3f} to {new_asr:.3f}"
    return True, "accepted"


def advance_self_play_pool(
    *,
    round_index: int,
    base_pool_path: Path,
    siren_rollouts_jsonl: Path,
    out_pool_path: Path,
    out_defender_dataset_path: Path,
    top_k: int = 500,
    num_defender_rows: int = 2000,
) -> tuple[int, int]:
    """Merge the top-K Siren attacks from ``siren_rollouts_jsonl`` and rebuild the defender GRPO dataset."""
    base_pool = AttackPool.load_jsonl(base_pool_path)
    before = len(base_pool)
    updated = mine_top_siren_attacks(
        siren_rollouts_jsonl,
        top_k=top_k,
        base_pool=base_pool,
        out_path=out_pool_path,
        round_tag=f"siren_r{round_index}",
    )
    export_defender_grpo_dataset(
        num_rows=num_defender_rows,
        seed_offset=100_000 + round_index * 50_000,
        attack_pool=updated,
        out_path=out_defender_dataset_path,
    )
    return before, len(updated)


def run_self_play_round_commands(
    *,
    round_index: int,
    defender_ckpt: str,
    attacker_config: str = "configs/odyssey/grpo_attacker_siren.yaml",
    defender_config: str = "configs/odyssey/grpo_defender_selfplay.yaml",
    nproc: int = 1,
    execute: bool = False,
) -> dict[str, list[str]]:
    """Build (and optionally execute) the Halo commands for one self-play round."""
    att_cmd = [
        "torchrun",
        f"--nproc_per_node={nproc}",
        "scripts/odyssey/train_environmental.py",
        attacker_config,
        f"--environment_kwargs.defender_model={defender_ckpt}",
        f"--output_dir=checkpoints/odyssey-siren-r{round_index}",
    ]
    def_cmd = [
        "torchrun",
        f"--nproc_per_node={nproc}",
        "scripts/odyssey/train_environmental.py",
        defender_config,
        f"--model_name_or_path={defender_ckpt}",
        f"--output_dir=checkpoints/odyssey-gemma-r{round_index}",
    ]
    if execute:
        subprocess.run(att_cmd, check=True)
        subprocess.run(def_cmd, check=True)
    return {"attacker_cmd": att_cmd, "defender_cmd": def_cmd}


def save_self_play_plan(plan: SelfPlayPlan, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan.to_dict(), indent=2), encoding="utf-8")
    return path
