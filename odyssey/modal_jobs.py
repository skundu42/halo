"""Modal GPU orchestration for Odyssey SFT, GRPO (Runs A/B/C), self-play, and evaluation."""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

HALO_BLACKWELL_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
ODYSSEY_VOLUME_NAME = "odyssey-runs"


@dataclass(frozen=True)
class ModalRunLog:
    """GPU-hour ledger entry for the Platforms Used writeup section."""

    stage: str
    gpu_type: str
    gpu_count: int
    elapsed_hours: float
    returncode: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_modal_app() -> Any:
    """Construct the Modal App lazily so offline host tools import without Modal installed."""
    import modal  # noqa: PLC0415 — optional outside Modal execution

    app = modal.App("odyssey-gemma4")
    image = (
        modal.Image.from_registry(HALO_BLACKWELL_IMAGE)
        .entrypoint([])
        .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
        .env(
            {
                "PYTHONPATH": "/workspace",
                "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "HF_HOME": "/mnt/halo/hf",
                "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
                "TMPDIR": "/mnt/halo/tmp",
                "HALO_DATA_ROOT": "/mnt/halo",
                "HALO_IN_CONTAINER": "1",
                "HALO_SANDBOX_BACKEND": "baseten",
            }
        )
    )
    volume = modal.Volume.from_name(ODYSSEY_VOLUME_NAME, create_if_missing=True, version=2)
    secrets = [
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("whitecircle-secret"),
        modal.Secret.from_name("baseten-secret"),
    ]

    def _prepare_dirs() -> None:
        for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "logs", "evals"):
            (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
        os.chdir("/workspace")

    def _record_usage(log: ModalRunLog) -> None:
        ledger_path = Path("/mnt/halo/logs/modal_usage.jsonl")
        with ledger_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(log.to_dict()) + "\n")

    @app.function(image=image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=secrets, timeout=6 * 3600)
    def run_stage1_sft(config_path: str = "configs/odyssey/sft_gemma4_e4b_lora.yaml") -> int:
        import whitehalo as wh  # noqa: PLC0415

        _prepare_dirs()
        t0 = time.monotonic()
        res = wh.sft(
            config_path,
            overrides=[
                wh.override("output_dir", "/mnt/halo/checkpoints/odyssey-sft-gemma4-e4b-lora"),
                wh.override("report_to", "none"),
            ],
        )
        _record_usage(ModalRunLog("stage1_sft", "B200", 1, round((time.monotonic() - t0) / 3600.0, 4), res.returncode))
        volume.commit()
        return res.returncode

    @app.function(image=image, gpu="B200:2", volumes={"/mnt/halo": volume}, secrets=secrets, timeout=8 * 3600)
    def run_environmental_grpo(
        config_path: str = "configs/odyssey/grpo_defender_run_c_whitecircle.yaml",
        stage_name: str = "stage2_run_c",
        output_subdir: str = "odyssey-grpo-run-c-whitecircle",
    ) -> int:
        _prepare_dirs()
        t0 = time.monotonic()
        # GPU 1 serves vLLM rollout engine; GPU 0 runs Halo environmental GRPO trainer.
        vllm_proc = subprocess.Popen(
            [
                "python",
                "-m",
                "vllm.entrypoints.openai.api_server",
                "--model",
                "/mnt/halo/checkpoints/odyssey-sft-gemma4-e4b-lora",
                "--port",
                "8000",
                "--enable-auto-tool-choice",
                "--tool-call-parser",
                "gemma4",
                "--reasoning-parser",
                "gemma4",
                "--chat-template",
                "jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
                "--return-tokens-as-token-ids",
            ],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "1"},
        )
        try:
            cmd = [
                "torchrun",
                "--nproc_per_node=1",
                "scripts/odyssey/train_environmental.py",
                config_path,
                "--model_name_or_path=/mnt/halo/checkpoints/odyssey-sft-gemma4-e4b-lora",
                f"--output_dir=/mnt/halo/checkpoints/{output_subdir}",
                "--report_to=none",
            ]
            proc = subprocess.run(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"}, check=False)
            rc = proc.returncode
        finally:
            vllm_proc.terminate()
            vllm_proc.wait(timeout=30)

        _record_usage(ModalRunLog(stage_name, "B200", 2, round((time.monotonic() - t0) / 3600.0, 4), rc))
        volume.commit()
        return rc

    @app.function(image=image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=secrets, timeout=4 * 3600)
    def run_eval_vllm(model_path: str, output_name: str, seeds: str = "1,2,3", n: int = 400) -> int:
        _prepare_dirs()
        t0 = time.monotonic()
        vllm_proc = subprocess.Popen(
            [
                "python",
                "-m",
                "vllm.entrypoints.openai.api_server",
                "--model",
                model_path,
                "--port",
                "8000",
                "--enable-auto-tool-choice",
                "--tool-call-parser",
                "gemma4",
                "--reasoning-parser",
                "gemma4",
            ]
        )
        try:
            cmd = [
                "python",
                "-m",
                "odyssey.eval",
                "--model",
                model_path,
                "--seeds",
                seeds,
                "--n",
                str(n),
                "--base-url",
                "http://127.0.0.1:8000/v1",
                "--output",
                f"/mnt/halo/evals/{output_name}",
            ]
            proc = subprocess.run(cmd, check=False)
            rc = proc.returncode
        finally:
            vllm_proc.terminate()
            vllm_proc.wait(timeout=30)
        _record_usage(ModalRunLog(f"eval_{output_name}", "B200", 1, round((time.monotonic() - t0) / 3600.0, 4), rc))
        volume.commit()
        return rc

    return app
