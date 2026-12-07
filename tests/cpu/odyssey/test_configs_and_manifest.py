"""Tests validating all 6 Odyssey Halo YAML configs and competition/submission.yaml."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

from odyssey.hf_jobs import HALO_BLACKWELL_IMAGE as HF_BLACKWELL
from odyssey.hf_jobs import HALO_HOPPER_IMAGE as HF_HOPPER
from odyssey.hf_jobs import resolve_hf_job_image
from odyssey.modal_jobs import (
    HALO_BLACKWELL_IMAGE,
    HALO_HOPPER_IMAGE,
    build_vllm_server_command,
    resolve_modal_gpu_and_image,
)

CONFIG_FILES = (
    "configs/odyssey/sft_gemma4_e4b_lora.yaml",
    "configs/odyssey/grpo_defender_run_a_task.yaml",
    "configs/odyssey/grpo_defender_run_b_regex.yaml",
    "configs/odyssey/grpo_defender_run_c_whitecircle.yaml",
    "configs/odyssey/grpo_attacker_siren.yaml",
    "configs/odyssey/grpo_defender_selfplay.yaml",
)


@pytest.mark.parametrize("path_str", CONFIG_FILES)
def test_odyssey_configs_have_required_gemma4_keys(path_str: str):
    data = yaml.safe_load(Path(path_str).read_text(encoding="utf-8"))
    assert data["attn_implementation"] == "eager"
    assert data["use_peft"] is True
    assert data["lora_r"] == 64
    assert data["lora_alpha"] == 128
    if "grpo_" in path_str:
        assert data["use_chunked_grpo_logprobs"] is True
        assert data["beta"] == pytest.approx(0.04)
        assert data["num_generations"] == 8
        assert data["chat_template"] == "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
        assert data["force_chat_template"] is True
        assert data["enable_prefetch"] is True
        assert data["zero_gradient_round_limit"] == 15
        assert data["rollout_max_tokens"] <= 1536
    else:
        assert data["max_length"] == 4096
        assert data["per_device_train_batch_size"] == 1


def test_modal_and_hf_gpu_cost_helpers():
    assert resolve_modal_gpu_and_image() == ("H100", HALO_HOPPER_IMAGE)
    assert resolve_modal_gpu_and_image("h200") == ("H200", HALO_HOPPER_IMAGE)
    assert resolve_modal_gpu_and_image("b200") == ("B200", HALO_BLACKWELL_IMAGE)
    with pytest.raises(ValueError):
        resolve_modal_gpu_and_image("UNKNOWN_GPU")

    cmd = build_vllm_server_command(
        "google/gemma-4-E4B-it",
        enable_lora=True,
        lora_modules=["run_c=/mnt/halo/checkpoints/run_c"],
        for_training=True,
    )
    assert "--enable-prefix-caching" in cmd
    assert "--enable-lora" in cmd
    assert "--lora-modules" in cmd
    assert "--return-tokens-as-token-ids" in cmd

    assert resolve_hf_job_image("rtx-pro-6000") == HF_BLACKWELL
    assert resolve_hf_job_image("h200") == HF_HOPPER


def test_submission_yaml_matches_template_keys_and_types():
    if not Path(".git").exists():
        pytest.skip("git history is not mounted in slim Modal check image")
    mine = yaml.safe_load(Path("competition/submission.yaml").read_text(encoding="utf-8"))
    tmpl_raw = subprocess.check_output(
        ["git", "show", "halo/competition:competition/submission.yaml"],
        text=True,
    )
    tmpl = yaml.safe_load(tmpl_raw)

    assert set(mine.keys()) == set(tmpl.keys())
    for nested in ("run", "result", "optimization", "finetune", "partner"):
        assert set(mine[nested].keys()) == set(tmpl[nested].keys())

    assert mine["schema"] == 1
    assert mine["track"] == "ft-gemma"
    assert set(mine["partner_tracks"]) == {"modal", "baseten", "white-circle"}
    assert mine["extra"] == {"model": "google/gemma-4-E4B-it"}
    assert all(isinstance(v, str) for v in mine["extra"].values())
    assert isinstance(mine["final_review"], bool)
    assert isinstance(mine["result"]["baseline"], (int, float))
    assert isinstance(mine["result"]["value"], (int, float))
    assert mine["result"]["value"] < mine["result"]["baseline"]
    assert isinstance(mine["result"]["points"], list) and len(mine["result"]["points"]) >= 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
