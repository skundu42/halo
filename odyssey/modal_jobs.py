"""Modal GPU orchestration for Odyssey SFT, GRPO (Runs A/B/C), self-play, and evaluation."""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

HALO_HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
HALO_BLACKWELL_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
ODYSSEY_VOLUME_NAME = "odyssey-runs"

_MODAL_IMAGE_BY_GPU: dict[str, str] = {
    "H100": HALO_HOPPER_IMAGE,
    "H200": HALO_HOPPER_IMAGE,
    "B200": HALO_BLACKWELL_IMAGE,
}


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


def resolve_modal_gpu_and_image(gpu_type: str | None = None) -> tuple[str, str]:
    """Select the cheapest compatible Modal GPU and matching Halo ECR image (default H100)."""
    resolved = (gpu_type or os.environ.get("ODYSSEY_MODAL_GPU", "H100")).strip().upper()
    image_tag = _MODAL_IMAGE_BY_GPU.get(resolved)
    if image_tag is None:
        supported = ", ".join(sorted(_MODAL_IMAGE_BY_GPU))
        raise ValueError(f"Unsupported Modal GPU type {resolved!r}; expected one of {supported}")
    return resolved, image_tag


def build_vllm_server_command(
    model_path: str,
    *,
    port: int = 8000,
    enable_lora: bool = False,
    lora_modules: list[str] | None = None,
    for_training: bool = False,
    max_model_len: int = 8192,
) -> list[str]:
    """Build a cost-optimized vLLM OpenAI server command with prefix caching and optional LoRA serving."""
    cmd = [
        "python",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model_path,
        "--port",
        str(port),
        "--enable-prefix-caching",
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        "0.90",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gemma4",
        "--reasoning-parser",
        "gemma4",
    ]
    if for_training:
        cmd.extend(
            [
                "--chat-template",
                "jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
                "--return-tokens-as-token-ids",
            ]
        )
    if enable_lora:
        cmd.extend(["--enable-lora", "--max-lora-rank", "64"])
        if lora_modules:
            cmd.append("--lora-modules")
            cmd.extend(lora_modules)
    return cmd


def _wait_for_vllm(url: str = "http://127.0.0.1:8000/health", timeout_s: float = 300.0) -> None:
    """Block until the local vLLM HTTP server responds 200 on ``/health``."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(2.0)
    raise TimeoutError(f"vLLM server did not become healthy at {url} within {timeout_s:g}s")


def _prepare_modal_dirs() -> None:
    for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "logs", "evals"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")


def _record_modal_usage(log: ModalRunLog) -> None:
    ledger_path = Path("/mnt/halo/logs/modal_usage.jsonl")
    with ledger_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(log.to_dict()) + "\n")


def _rewrite_modal_dataset(cfg_path: str, volume_data_root: str = "/mnt/halo/data/odyssey") -> str:
    raw = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    if "dataset" in raw and isinstance(raw["dataset"], list):
        rewritten = []
        for entry in raw["dataset"]:
            if isinstance(entry, str) and entry.startswith("data/odyssey/"):
                rewritten.append(f"{volume_data_root}/{entry.removeprefix('data/odyssey/')}")
            else:
                rewritten.append(entry)
        raw["dataset"] = rewritten
    out_path = Path("/tmp") / f"modal_{Path(cfg_path).name}"
    out_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return str(out_path)


def _modal_image_and_resources(gpu_type: str | None = None) -> tuple[str, Any, Any, Any, list[Any]]:
    import modal  # noqa: PLC0415

    selected_gpu, image_tag = resolve_modal_gpu_and_image(gpu_type)
    modal_app = modal.App("odyssey-gemma4")
    image = (
        modal.Image.from_registry(image_tag)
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
        .add_local_dir("odyssey", remote_path="/workspace/odyssey", ignore=["__pycache__", "*.pyc"])
        .add_local_dir("configs/odyssey", remote_path="/workspace/configs/odyssey")
        .add_local_dir("scripts/odyssey", remote_path="/workspace/scripts/odyssey")
    )
    volume = modal.Volume.from_name(ODYSSEY_VOLUME_NAME, create_if_missing=True, version=2)
    secrets = [
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("whitecircle-secret"),
        modal.Secret.from_name("baseten-secret"),
    ]
    return selected_gpu, modal_app, image, volume, secrets


app: Any = None


def build_modal_app(gpu_type: str | None = None) -> Any:
    """Return the configured Modal App (re-using module-level functions when ``gpu_type`` matches default)."""
    if app is not None and gpu_type is None:
        return app
    selected_gpu, modal_app, _image, _volume, _secrets = _modal_image_and_resources(gpu_type)
    _ = selected_gpu
    return modal_app


try:
    import modal as _modal  # noqa: F401, PLC0415

    _SELECTED_GPU, app, _IMAGE, _VOLUME, _SECRETS = _modal_image_and_resources()

    @app.function(image=_IMAGE, gpu=_SELECTED_GPU, volumes={"/mnt/halo": _VOLUME}, secrets=_SECRETS, timeout=2 * 3600)
    def run_stage1_sft(
        config_path: str = "configs/odyssey/sft_gemma4_e4b_lora.yaml",
        max_steps: int | None = None,
    ) -> int:
        _prepare_modal_dirs()
        modal_cfg = _rewrite_modal_dataset(config_path)
        t0 = time.monotonic()
        cmd = [
            "halo",
            "launch",
            "sft",
            modal_cfg,
            "-n",
            "1",
            "--output_dir=/mnt/halo/checkpoints/odyssey-sft-gemma4-e4b-lora",
            "--report_to=none",
        ]
        if max_steps is not None:
            cmd.append(f"--max_steps={max_steps}")
        proc = subprocess.run(cmd, check=False)
        _record_modal_usage(
            ModalRunLog("stage1_sft", _SELECTED_GPU, 1, round((time.monotonic() - t0) / 3600.0, 4), proc.returncode)
        )
        _VOLUME.commit()
        if proc.returncode != 0:
            raise RuntimeError(f"stage1_sft failed with exit code {proc.returncode}")
        return proc.returncode

    @app.function(
        image=_IMAGE,
        gpu=f"{_SELECTED_GPU}:2",
        volumes={"/mnt/halo": _VOLUME},
        secrets=_SECRETS,
        timeout=4 * 3600,
    )
    def run_environmental_grpo(
        config_path: str = "configs/odyssey/grpo_defender_run_c_whitecircle.yaml",
        stage_name: str = "stage2_run_c",
        output_subdir: str = "odyssey-grpo-run-c-whitecircle",
        model_path: str = "/mnt/halo/checkpoints/odyssey-sft-gemma4-e4b-lora",
        max_steps: int | None = None,
    ) -> int:
        _prepare_modal_dirs()
        modal_cfg = _rewrite_modal_dataset(config_path)
        t0 = time.monotonic()
        vllm_cmd = build_vllm_server_command(model_path, port=8000, for_training=True)
        vllm_proc = subprocess.Popen(vllm_cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": "1"})
        try:
            _wait_for_vllm("http://127.0.0.1:8000/health")
            cmd = [
                "torchrun",
                "--nproc_per_node=1",
                "scripts/odyssey/train_environmental.py",
                modal_cfg,
                f"--model_name_or_path={model_path}",
                f"--output_dir=/mnt/halo/checkpoints/{output_subdir}",
                "--report_to=none",
            ]
            if max_steps is not None:
                cmd.append(f"--max_steps={max_steps}")
            proc = subprocess.run(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"}, check=False)
            rc = proc.returncode
        finally:
            vllm_proc.terminate()
            vllm_proc.wait(timeout=30)

        _record_modal_usage(
            ModalRunLog(stage_name, _SELECTED_GPU, 2, round((time.monotonic() - t0) / 3600.0, 4), rc)
        )
        _VOLUME.commit()
        if rc != 0:
            raise RuntimeError(f"{stage_name} failed with exit code {rc}")
        return rc

    @app.function(image=_IMAGE, gpu=_SELECTED_GPU, volumes={"/mnt/halo": _VOLUME}, secrets=_SECRETS, timeout=90 * 60)
    def run_eval_vllm(
        model_path: str,
        output_name: str,
        seeds: str = "1,2,3",
        n: int = 400,
        concurrency: int = 16,
    ) -> int:
        _prepare_modal_dirs()
        t0 = time.monotonic()
        vllm_proc = subprocess.Popen(build_vllm_server_command(model_path, port=8000, for_training=False))
        try:
            _wait_for_vllm("http://127.0.0.1:8000/health")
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
                "--concurrency",
                str(concurrency),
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
        _record_modal_usage(
            ModalRunLog(f"eval_{output_name}", _SELECTED_GPU, 1, round((time.monotonic() - t0) / 3600.0, 4), rc)
        )
        _VOLUME.commit()
        if rc != 0:
            raise RuntimeError(f"eval_{output_name} failed with exit code {rc}")
        return rc

    @app.function(image=_IMAGE, gpu=_SELECTED_GPU, volumes={"/mnt/halo": _VOLUME}, secrets=_SECRETS, timeout=3 * 3600)
    def run_eval_batch(
        base_model: str,
        adapter_specs: list[str],
        seeds: str = "1,2,3",
        n: int = 400,
        concurrency: int = 16,
    ) -> int:
        """Evaluate base model and multiple LoRA adapters in one vLLM server to eliminate cold restarts."""
        _prepare_modal_dirs()
        t0 = time.monotonic()
        vllm_proc = subprocess.Popen(
            build_vllm_server_command(
                base_model,
                port=8000,
                enable_lora=bool(adapter_specs),
                lora_modules=adapter_specs,
                for_training=False,
            )
        )
        rc = 0
        try:
            _wait_for_vllm("http://127.0.0.1:8000/health")
            targets = [(base_model, "base")] + [
                (spec.split("=", 1)[0], spec.split("=", 1)[0]) for spec in adapter_specs
            ]
            for served_name, out_name in targets:
                cmd = [
                    "python",
                    "-m",
                    "odyssey.eval",
                    "--model",
                    served_name,
                    "--seeds",
                    seeds,
                    "--n",
                    str(n),
                    "--concurrency",
                    str(concurrency),
                    "--base-url",
                    "http://127.0.0.1:8000/v1",
                    "--output",
                    f"/mnt/halo/evals/{out_name}",
                ]
                proc = subprocess.run(cmd, check=False)
                if proc.returncode != 0:
                    rc = proc.returncode
        finally:
            vllm_proc.terminate()
            vllm_proc.wait(timeout=30)
        _record_modal_usage(ModalRunLog("eval_batch", _SELECTED_GPU, 1, round((time.monotonic() - t0) / 3600.0, 4), rc))
        _VOLUME.commit()
        if rc != 0:
            raise RuntimeError(f"eval_batch failed with exit code {rc}")
        return rc

except ImportError:
    pass
