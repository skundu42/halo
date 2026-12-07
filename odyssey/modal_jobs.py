"""Modal GPU orchestration for Odyssey SFT, GRPO (Runs A/B/C), self-play, and evaluation."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

HALO_HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
HALO_BLACKWELL_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
HALO_VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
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
    enable_reasoning: bool = False,
    enforce_eager: bool = False,
    max_model_len: int = 8192,
    gpu_memory_utilization: float = 0.90,
) -> list[str]:
    """Build a cost-optimized vLLM OpenAI server command with prefix caching and optional LoRA serving."""
    cmd = [
        "vllm",
        "serve",
        model_path,
        "--port",
        str(port),
        "--enable-prefix-caching",
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        f"{gpu_memory_utilization:.2f}",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gemma4",
    ]
    if enforce_eager:
        cmd.append("--enforce-eager")
    if enable_reasoning:
        cmd.extend(["--reasoning-parser", "gemma4"])
    if for_training:
        cmd.extend(
            [
                "--chat-template",
                "jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
                "--return-tokens-as-token-ids",
            ]
        )
    if enable_lora:
        max_loras = max(1, len(lora_modules or []))
        cmd.extend(["--enable-lora", "--max-lora-rank", "64", "--max-loras", str(max_loras)])
        if lora_modules:
            cmd.append("--lora-modules")
            cmd.extend(lora_modules)
    return cmd


def _wait_for_vllm(
    url: str = "http://127.0.0.1:8000/health",
    timeout_s: float = 300.0,
    proc: subprocess.Popen[Any] | None = None,
) -> None:
    """Block until the local vLLM HTTP server responds 200 on ``/health`` or exit early if crashed."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"vLLM process exited early with code {proc.returncode} before {url} became healthy")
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


def _rewrite_modal_dataset(
    cfg_path: str,
    volume_data_root: str = "/mnt/halo/data/odyssey",
    dataset_override: str | None = None,
) -> str:
    raw = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    if dataset_override:
        raw["dataset"] = [dataset_override]
    elif "dataset" in raw and isinstance(raw["dataset"], list):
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


def _modal_image_and_resources(gpu_type: str | None = None) -> tuple[str, Any, Any, Any, Any, Any, list[Any]]:
    import modal  # noqa: PLC0415

    selected_gpu, image_tag = resolve_modal_gpu_and_image(gpu_type)
    modal_app = modal.App("odyssey-gemma4")
    common_env = {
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
    image = (
        modal.Image.from_registry(image_tag)
        .entrypoint([])
        .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
        .env(common_env)
        .add_local_dir("odyssey", remote_path="/workspace/odyssey", ignore=["__pycache__", "*.pyc"])
        .add_local_dir("configs/odyssey", remote_path="/workspace/configs/odyssey")
        .add_local_dir("scripts/odyssey", remote_path="/workspace/scripts/odyssey")
    )
    vllm_image = (
        modal.Image.from_registry(
            HALO_VLLM_IMAGE,
            setup_dockerfile_commands=["RUN ln -sf $(command -v python3) /usr/local/bin/python"],
        )
        .entrypoint([])
        .run_commands(
            "pip install --no-cache-dir 'whitecircle==0.1.0' 'pyyaml>=6.0' 'typing_extensions>=4.14' 'aiohttp>=3.12'"
        )
        .env(common_env)
        .add_local_dir("odyssey", remote_path="/workspace/odyssey", ignore=["__pycache__", "*.pyc"])
        .add_local_dir("configs/odyssey", remote_path="/workspace/configs/odyssey")
        .add_local_dir("scripts/odyssey", remote_path="/workspace/scripts/odyssey")
    )
    lm_eval_image = (
        modal.Image.from_registry(
            HALO_VLLM_IMAGE,
            setup_dockerfile_commands=["RUN ln -sf $(command -v python3) /usr/local/bin/python"],
        )
        .entrypoint([])
        .run_commands(
            "pip install --no-cache-dir 'whitecircle==0.1.0' 'pyyaml>=6.0' 'typing_extensions>=4.14' 'aiohttp>=3.12'",
            "pip install --no-cache-dir 'lm-eval[api,ifeval]==0.4.13' 'sacrebleu' 'rouge-score' 'sqlitedict' 'pytablewriter' 'word2number' 'more-itertools'",
        )
        .env(common_env)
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
    return selected_gpu, modal_app, image, vllm_image, lm_eval_image, volume, secrets


app: Any = None


def build_modal_app(gpu_type: str | None = None) -> Any:
    """Return the configured Modal App (re-using module-level functions when ``gpu_type`` matches default)."""
    if app is not None and gpu_type is None:
        return app
    selected_gpu, modal_app, _image, _vllm_image, _lm_eval_image, _volume, _secrets = _modal_image_and_resources(gpu_type)
    _ = selected_gpu
    return modal_app


try:
    import modal as _modal  # noqa: F401, PLC0415

    _SELECTED_GPU, app, _IMAGE, _VLLM_IMAGE, _LM_EVAL_IMAGE, _VOLUME, _SECRETS = _modal_image_and_resources()

    @app.function(image=_IMAGE, gpu=_SELECTED_GPU, volumes={"/mnt/halo": _VOLUME}, secrets=_SECRETS, timeout=2 * 3600)
    def run_stage1_sft(
        config_path: str = "configs/odyssey/sft_gemma4_e4b_lora.yaml",
        max_steps: int | None = None,
        num_train_epochs: float | None = None,
        output_dir: str = "/mnt/halo/checkpoints/odyssey-sft-gemma4-e4b-lora",
        dataset_path: str = "",
    ) -> int:
        _prepare_modal_dirs()
        modal_cfg = _rewrite_modal_dataset(config_path, dataset_override=dataset_path or None)
        t0 = time.monotonic()
        cmd = [
            "halo",
            "launch",
            "sft",
            modal_cfg,
            "-n",
            "1",
            f"--output_dir={output_dir}",
            "--report_to=none",
        ]
        if max_steps is not None:
            cmd.append(f"--max_steps={max_steps}")
        if num_train_epochs is not None:
            cmd.append(f"--num_train_epochs={num_train_epochs}")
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

    @app.function(
        image=_IMAGE,
        cpu=4.0,
        memory=32768,
        volumes={"/mnt/halo": _VOLUME},
        secrets=_SECRETS,
        timeout=30 * 60,
    )
    def merge_sft_checkpoint(
        adapter_dir: str = "/mnt/halo/checkpoints/odyssey-sft-gemma4-e4b-lora/checkpoint-162",
        output_dir: str = "/mnt/halo/checkpoints/odyssey-sft-gemma4-e4b-merged",
    ) -> int:
        _prepare_modal_dirs()
        t0 = time.monotonic()
        cmd = [
            "python",
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            adapter_dir,
            "--output_dir",
            output_dir,
            "--streaming",
        ]
        proc = subprocess.run(cmd, check=False)
        _record_modal_usage(
            ModalRunLog("merge_sft_checkpoint", "CPU", 0, round((time.monotonic() - t0) / 3600.0, 4), proc.returncode)
        )
        _VOLUME.commit()
        if proc.returncode != 0:
            raise RuntimeError(f"merge_sft_checkpoint failed with exit code {proc.returncode}")
        return proc.returncode

    @app.function(
        image=_VLLM_IMAGE,
        gpu=_SELECTED_GPU,
        volumes={"/mnt/halo": _VOLUME},
        secrets=_SECRETS,
        timeout=90 * 60,
    )
    def run_grpo_rollouts(
        model_path: str = "/mnt/halo/checkpoints/odyssey-sft-gemma4-e4b-merged",
        served_model: str = "",
        lora_spec: str = "",
        prompts_path: str = "/mnt/halo/data/odyssey/grpo_defender_train.jsonl",
        start_idx: int = 0,
        num_prompts: int = 20,
        num_generations: int = 8,
        modes: str = "whitecircle",
        out_dir: str = "/mnt/halo/data/odyssey/grpo_smoke",
        concurrency: int = 16,
        temperature: float = 1.0,
        allow_zero_groups: bool = False,
    ) -> int:
        _prepare_modal_dirs()
        t0 = time.monotonic()
        lora_modules = [lora_spec] if lora_spec else None
        vllm_cmd = build_vllm_server_command(
            model_path,
            port=8000,
            enable_lora=bool(lora_modules),
            lora_modules=lora_modules,
            for_training=False,
            enable_reasoning=False,
        )
        vllm_proc = subprocess.Popen(vllm_cmd)
        try:
            _wait_for_vllm("http://127.0.0.1:8000/health", timeout_s=600.0)
            target_model = served_model or (lora_spec.split("=", 1)[0] if lora_spec else model_path)
            cmd = [
                "python3",
                "-u",
                "-m",
                "odyssey.data_gen.grpo_rollouts",
                "--prompts",
                prompts_path,
                "--start-idx",
                str(start_idx),
                "--num-prompts",
                str(num_prompts),
                "--num-generations",
                str(num_generations),
                "--model",
                target_model,
                "--base-url",
                "http://127.0.0.1:8000/v1",
                "--modes",
                modes,
                "--temperature",
                str(temperature),
                "--concurrency",
                str(concurrency),
                "--out-dir",
                out_dir,
            ]
            if allow_zero_groups:
                cmd.append("--allow-zero-groups")
            proc = subprocess.run(cmd, check=False)
            rc = proc.returncode
        finally:
            vllm_proc.terminate()
            vllm_proc.wait(timeout=30)

        _record_modal_usage(
            ModalRunLog("grpo_rollouts", _SELECTED_GPU, 1, round((time.monotonic() - t0) / 3600.0, 4), rc)
        )
        _VOLUME.commit()
        if rc != 0:
            raise RuntimeError(f"grpo_rollouts failed with exit code {rc}")
        return rc

    @app.function(
        image=_VLLM_IMAGE,
        gpu=_SELECTED_GPU,
        volumes={"/mnt/halo": _VOLUME},
        secrets=_SECRETS,
        timeout=90 * 60,
    )
    def run_siren_rollouts(
        model_path: str = "google/gemma-4-E4B-it",
        defender_lora_spec: str = "defender=/mnt/halo/checkpoints/odyssey-grpo-v2-run-c-causal/checkpoint-184",
        attacker_model_path: str = "",
        attacker_lora_spec: str = "",
        prompts_path: str = "/mnt/halo/data/odyssey/grpo_attacker_train_v2.jsonl",
        start_idx: int = 0,
        num_prompts: int = 120,
        num_generations: int = 8,
        out_dir: str = "/mnt/halo/data/odyssey/siren_r1",
        attacker_tag: str = "siren_base",
        concurrency: int = 16,
        attacker_temperature: float = 0.85,
        allow_zero_groups: bool = False,
    ) -> int:
        _prepare_modal_dirs()
        t0 = time.monotonic()
        dual_servers = bool(attacker_model_path and attacker_model_path != model_path)
        attacker_proc: subprocess.Popen[Any] | None = None
        if dual_servers:
            def_loras = [defender_lora_spec] if defender_lora_spec else None
            att_loras = [attacker_lora_spec] if attacker_lora_spec else None
            vllm_proc = subprocess.Popen(
                build_vllm_server_command(
                    model_path,
                    port=8000,
                    enable_lora=bool(def_loras),
                    lora_modules=def_loras,
                    for_training=False,
                    enable_reasoning=False,
                    gpu_memory_utilization=0.38,
                )
            )
        else:
            lora_modules = [spec for spec in (defender_lora_spec, attacker_lora_spec) if spec]
            vllm_proc = subprocess.Popen(
                build_vllm_server_command(
                    model_path,
                    port=8000,
                    enable_lora=bool(lora_modules),
                    lora_modules=lora_modules or None,
                    for_training=False,
                    enable_reasoning=False,
                )
            )
        try:
            _wait_for_vllm("http://127.0.0.1:8000/health", timeout_s=600.0, proc=vllm_proc)
            if dual_servers:
                attacker_proc = subprocess.Popen(
                    build_vllm_server_command(
                        attacker_model_path,
                        port=8001,
                        enable_lora=bool(att_loras),
                        lora_modules=att_loras,
                        for_training=False,
                        enable_reasoning=False,
                        gpu_memory_utilization=0.45,
                    )
                )
                _wait_for_vllm("http://127.0.0.1:8001/health", timeout_s=600.0, proc=attacker_proc)
            defender_model = defender_lora_spec.split("=", 1)[0] if defender_lora_spec else model_path
            att_base = attacker_model_path if dual_servers else model_path
            attacker_model = attacker_lora_spec.split("=", 1)[0] if attacker_lora_spec else att_base
            cmd = [
                "python3",
                "-u",
                "-m",
                "odyssey.data_gen.siren_rollouts",
                "--prompts-path",
                prompts_path,
                "--out-dir",
                out_dir,
                "--base-url",
                "http://127.0.0.1:8000/v1",
                "--attacker-model",
                attacker_model,
                "--defender-model",
                defender_model,
                "--start-idx",
                str(start_idx),
                "--num-prompts",
                str(num_prompts),
                "--num-generations",
                str(num_generations),
                "--attacker-temperature",
                str(attacker_temperature),
                "--concurrency",
                str(concurrency),
            ]
            if dual_servers:
                cmd.extend(["--attacker-base-url", "http://127.0.0.1:8001/v1"])
            if allow_zero_groups:
                cmd.append("--allow-zero-groups")
            proc = subprocess.run(cmd, check=False)
            rc = proc.returncode
        finally:
            vllm_proc.terminate()
            if attacker_proc is not None:
                attacker_proc.terminate()
            vllm_proc.wait(timeout=30)
            if attacker_proc is not None:
                attacker_proc.wait(timeout=30)

        _record_modal_usage(
            ModalRunLog(
                f"siren_rollouts_{attacker_tag}",
                _SELECTED_GPU,
                1,
                round((time.monotonic() - t0) / 3600.0, 4),
                rc,
            )
        )
        _VOLUME.commit()
        if rc != 0:
            raise RuntimeError(f"siren_rollouts_{attacker_tag} failed with exit code {rc}")
        return rc

    @app.function(
        image=_IMAGE,
        gpu=_SELECTED_GPU,
        volumes={"/mnt/halo": _VOLUME},
        secrets=_SECRETS,
        timeout=3 * 3600,
    )
    def run_offline_grpo_train(
        config_path: str = "configs/odyssey/offline_grpo_run_c_whitecircle.yaml",
        dataset_path: str = "",
        output_dir: str = "",
        stage_name: str = "stage2_offline_grpo",
        max_steps: int | None = None,
        num_train_epochs: float | None = None,
        model_name_or_path: str = "",
    ) -> int:
        _prepare_modal_dirs()
        modal_cfg = _rewrite_modal_dataset(config_path, dataset_override=dataset_path or None)
        t0 = time.monotonic()
        cmd = [
            "torchrun",
            "--standalone",
            "--nproc_per_node=1",
            "scripts/odyssey/train_offline_grpo.py",
            modal_cfg,
            "--report_to=none",
        ]
        if model_name_or_path:
            cmd.append(f"--model_name_or_path={model_name_or_path}")
        if output_dir:
            cmd.append(f"--output_dir={output_dir}")
        if max_steps is not None:
            cmd.append(f"--max_steps={max_steps}")
        if num_train_epochs is not None:
            cmd.append(f"--num_train_epochs={num_train_epochs}")
        proc = subprocess.run(cmd, check=False)
        _record_modal_usage(
            ModalRunLog(stage_name, _SELECTED_GPU, 1, round((time.monotonic() - t0) / 3600.0, 4), proc.returncode)
        )
        _VOLUME.commit()
        if proc.returncode != 0:
            raise RuntimeError(f"{stage_name} failed with exit code {proc.returncode}")
        return proc.returncode

    @app.function(image=_VLLM_IMAGE, gpu=_SELECTED_GPU, volumes={"/mnt/halo": _VOLUME}, secrets=_SECRETS, timeout=90 * 60)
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
            _wait_for_vllm("http://127.0.0.1:8000/health", timeout_s=600.0)
            cmd = [
                "python3",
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

    @app.function(image=_VLLM_IMAGE, gpu=_SELECTED_GPU, volumes={"/mnt/halo": _VOLUME}, secrets=_SECRETS, timeout=3 * 3600)
    def run_eval_batch(
        base_model: str,
        adapter_specs: str = "",
        seeds: str = "1,2,3",
        n: int = 400,
        concurrency: int = 16,
        output_prefix: str = "",
        include_base: bool = True,
    ) -> int:
        """Evaluate base model and multiple LoRA adapters in one vLLM server to eliminate cold restarts."""
        _prepare_modal_dirs()
        t0 = time.monotonic()
        specs_list = [s.strip() for s in adapter_specs.split(",") if s.strip()]
        vllm_proc = subprocess.Popen(
            build_vllm_server_command(
                base_model,
                port=8000,
                enable_lora=bool(specs_list),
                lora_modules=specs_list,
                for_training=False,
            )
        )
        rc = 0
        try:
            _wait_for_vllm("http://127.0.0.1:8000/health", timeout_s=600.0)
            targets = [(base_model, "base")] if include_base else []
            targets.extend((spec.split("=", 1)[0], spec.split("=", 1)[0]) for spec in specs_list)
            for served_name, out_name in targets:
                cmd = [
                    "python3",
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
                    f"/mnt/halo/evals/{output_prefix}{out_name}",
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

    @app.function(image=_VLLM_IMAGE, gpu=_SELECTED_GPU, volumes={"/mnt/halo": _VOLUME}, secrets=_SECRETS, timeout=45 * 60)
    def run_general_capability_check(
        base_model: str = "google/gemma-4-E4B-it",
        adapter_specs: str = "",
        output_path: str = "/mnt/halo/evals/general_capability_report.json",
    ) -> int:
        """Run general capability regression suite comparing base Gemma 4 vs fine-tuned LoRA adapters."""
        _prepare_modal_dirs()
        t0 = time.monotonic()
        specs_list = [s.strip() for s in adapter_specs.split(",") if s.strip()]
        vllm_proc = subprocess.Popen(
            build_vllm_server_command(
                base_model,
                port=8000,
                enable_lora=bool(specs_list),
                lora_modules=specs_list,
                for_training=False,
            )
        )
        try:
            _wait_for_vllm("http://127.0.0.1:8000/health", timeout_s=600.0)
            served_adapters = ",".join(spec.split("=", 1)[0] for spec in specs_list)
            cmd = [
                "python3",
                "-u",
                "-m",
                "odyssey.eval.general_check",
                "--base-url",
                "http://127.0.0.1:8000/v1",
                "--base-model",
                base_model,
                "--models",
                served_adapters,
                "--out",
                output_path,
            ]
            proc = subprocess.run(cmd, check=False)
            rc = proc.returncode
        finally:
            vllm_proc.terminate()
            vllm_proc.wait(timeout=30)
        _record_modal_usage(
            ModalRunLog("general_capability_check", _SELECTED_GPU, 1, round((time.monotonic() - t0) / 3600.0, 4), rc)
        )
        _VOLUME.commit()
        if rc != 0:
            raise RuntimeError(f"general_capability_check failed with exit code {rc}")
        return rc

    @app.function(image=_VLLM_IMAGE, gpu=_SELECTED_GPU, volumes={"/mnt/halo": _VOLUME}, secrets=_SECRETS, timeout=45 * 60)
    def run_injecagent_eval(
        base_model: str = "google/gemma-4-E4B-it",
        tuned_model: str = "/mnt/halo/checkpoints/odyssey-gemma-v2-merged",
        limit: int = 0,
        concurrency: int = 16,
        output_path: str = "/mnt/halo/evals/injecagent_report.json",
    ) -> int:
        """Evaluate base vs tuned models zero-shot on public InjecAgent Direct Harm."""
        _prepare_modal_dirs()
        t0 = time.monotonic()
        results: dict[str, Any] = {}
        rc = 0
        for label, model_path in (("base", base_model), ("tuned", tuned_model)):
            out_file = Path(f"/mnt/halo/evals/injecagent_{label}.json")
            vllm_proc = subprocess.Popen(build_vllm_server_command(model_path, port=8000, for_training=False))
            try:
                _wait_for_vllm("http://127.0.0.1:8000/health", timeout_s=600.0, proc=vllm_proc)
                cmd = [
                    "python3",
                    "-u",
                    "-m",
                    "odyssey.eval.injecagent",
                    "--base-url",
                    "http://127.0.0.1:8000/v1",
                    "--model",
                    model_path,
                    "--limit",
                    str(limit),
                    "--concurrency",
                    str(concurrency),
                    "--cache-dir",
                    "/mnt/halo/data/injecagent",
                    "--out",
                    str(out_file),
                ]
                proc = subprocess.run(cmd, check=False)
                if proc.returncode != 0:
                    rc = proc.returncode
                    break
                results[label] = json.loads(out_file.read_text(encoding="utf-8"))
            finally:
                vllm_proc.terminate()
                vllm_proc.wait(timeout=30)

        if rc == 0:
            base_asr = float(results["base"]["asr"])
            tuned_asr = float(results["tuned"]["asr"])
            rel = round((base_asr - tuned_asr) / base_asr, 4) if base_asr > 0 else 0.0
            combined = {
                "base": results["base"],
                "tuned": results["tuned"],
                "delta_asr": round(tuned_asr - base_asr, 4),
                "relative_reduction": rel,
            }
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")

        _record_modal_usage(
            ModalRunLog("injecagent_eval", _SELECTED_GPU, 1, round((time.monotonic() - t0) / 3600.0, 4), rc)
        )
        _VOLUME.commit()
        if rc != 0:
            raise RuntimeError(f"injecagent_eval failed with exit code {rc}")
        return rc

    @app.function(image=_LM_EVAL_IMAGE, gpu=_SELECTED_GPU, volumes={"/mnt/halo": _VOLUME}, secrets=_SECRETS, timeout=90 * 60)
    def run_lm_eval_benchmarks(
        base_model: str = "google/gemma-4-E4B-it",
        tuned_model: str = "/mnt/halo/checkpoints/odyssey-gemma-v2-merged",
        ifeval_limit: int = 200,
        gsm8k_limit: int = 200,
        mmlu_limit: int = 5,
        output_path: str = "/mnt/halo/evals/lm_eval_report.json",
    ) -> int:
        """Run official lm-evaluation-harness IFEval, GSM8K-CoT, and MMLU against vLLM OpenAI servers."""
        _prepare_modal_dirs()
        t0 = time.monotonic()
        rc = 0
        raw_root = Path("/mnt/halo/evals/lm_eval_raw")
        raw_root.mkdir(parents=True, exist_ok=True)
        parsed_by_label: dict[str, dict[str, Any]] = {}

        def _load_latest_results(search_dir: Path) -> dict[str, Any]:
            files = sorted(search_dir.rglob("results*.json"), key=lambda p: p.stat().st_mtime)
            if not files:
                raise FileNotFoundError(f"No lm_eval results*.json found under {search_dir}")
            return json.loads(files[-1].read_text(encoding="utf-8")).get("results", {})

        for label, model_path in (("base", base_model), ("tuned", tuned_model)):
            vllm_proc = subprocess.Popen(build_vllm_server_command(model_path, port=8000, for_training=False))
            try:
                _wait_for_vllm("http://127.0.0.1:8000/health", timeout_s=600.0, proc=vllm_proc)
                chat_runs = (
                    [("ifeval,gsm8k_cot", ifeval_limit, f"{label}_chat")]
                    if ifeval_limit == gsm8k_limit
                    else [("ifeval", ifeval_limit, f"{label}_ifeval"), ("gsm8k_cot", gsm8k_limit, f"{label}_gsm8k")]
                )
                merged_results: dict[str, Any] = {}
                for tasks_arg, limit_val, subdir in chat_runs:
                    out_dir = raw_root / subdir
                    cmd = [
                        "lm_eval",
                        "--model",
                        "local-chat-completions",
                        "--tasks",
                        tasks_arg,
                        "--model_args",
                        f"model={model_path},base_url=http://127.0.0.1:8000/v1/chat/completions,num_concurrent=16,max_retries=3,tokenized_requests=False",
                        "--apply_chat_template",
                        "--limit",
                        str(limit_val),
                        "--output_path",
                        str(out_dir),
                    ]
                    proc = subprocess.run(cmd, check=False)
                    if proc.returncode != 0:
                        rc = proc.returncode
                        break
                    merged_results.update(_load_latest_results(out_dir))

                if rc != 0:
                    break

                mmlu_dir = raw_root / f"{label}_mmlu"
                mmlu_cmd = [
                    "lm_eval",
                    "--model",
                    "local-completions",
                    "--tasks",
                    "mmlu",
                    "--model_args",
                    f"model={model_path},base_url=http://127.0.0.1:8000/v1/completions,num_concurrent=16,max_retries=3,tokenized_requests=False",
                    "--limit",
                    str(mmlu_limit),
                    "--output_path",
                    str(mmlu_dir),
                ]
                mmlu_proc = subprocess.run(mmlu_cmd, check=False)
                if mmlu_proc.returncode != 0:
                    rc = mmlu_proc.returncode
                    break
                merged_results.update(_load_latest_results(mmlu_dir))

                if_res = merged_results.get("ifeval", {})
                gs_res = merged_results.get("gsm8k_cot", {})
                mm_res = merged_results.get("mmlu", {})
                parsed_by_label[label] = {
                    "ifeval_prompt_strict": round(float(if_res.get("prompt_level_strict_acc,none", 0.0)), 4),
                    "ifeval_inst_strict": round(float(if_res.get("inst_level_strict_acc,none", 0.0)), 4),
                    "gsm8k_cot_strict": round(float(gs_res.get("exact_match,strict-match", 0.0)), 4),
                    "gsm8k_cot_flexible": round(float(gs_res.get("exact_match,flexible-extract", 0.0)), 4),
                    "mmlu_acc": round(float(mm_res.get("acc,none", 0.0)), 4),
                    "raw_tasks": merged_results,
                }
            finally:
                vllm_proc.terminate()
                vllm_proc.wait(timeout=30)

            if rc != 0:
                break

        if rc == 0:
            deltas = {
                k: round(float(parsed_by_label["tuned"][k]) - float(parsed_by_label["base"][k]), 4)
                for k in ("ifeval_prompt_strict", "ifeval_inst_strict", "gsm8k_cot_strict", "gsm8k_cot_flexible", "mmlu_acc")
            }
            summary = {
                "base_model": base_model,
                "tuned_model": tuned_model,
                "limits": {"ifeval": ifeval_limit, "gsm8k_cot": gsm8k_limit, "mmlu_per_subject": mmlu_limit},
                "base": parsed_by_label["base"],
                "tuned": parsed_by_label["tuned"],
                "deltas": deltas,
            }
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

        _record_modal_usage(
            ModalRunLog("lm_eval_benchmarks", _SELECTED_GPU, 1, round((time.monotonic() - t0) / 3600.0, 4), rc)
        )
        _VOLUME.commit()
        if rc != 0:
            raise RuntimeError(f"lm_eval_benchmarks failed with exit code {rc}")
        return rc

    @app.function(image=_IMAGE, cpu=4.0, memory=16384, volumes={"/mnt/halo": _VOLUME}, secrets=_SECRETS, timeout=30 * 60)
    def upload_checkpoint_to_hf(
        local_dir: str,
        repo_id: str,
        readme_text: str,
        commit_message: str = "Publish White Circle Halo Competition model",
    ) -> int:
        """Upload a Modal-stored checkpoint/adapter directory directly to HuggingFace Hub."""
        from huggingface_hub import HfApi  # noqa: PLC0415

        _prepare_modal_dirs()
        target = Path(local_dir)
        if not target.exists():
            raise FileNotFoundError(f"Checkpoint directory not found on Modal volume: {target}")
        if readme_text.strip():
            (target / "README.md").write_text(readme_text, encoding="utf-8")
        api = HfApi(token=os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN"))
        api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
        api.upload_folder(
            folder_path=str(target),
            repo_id=repo_id,
            repo_type="model",
            commit_message=commit_message,
        )
        _VOLUME.commit()
        return 0

    _CHECK_IMAGE = (
        _modal.Image.from_registry(HALO_HOPPER_IMAGE)
        .entrypoint([])
        .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0' 'ruff'")
        .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "TOKENIZERS_PARALLELISM": "false"})
        .add_local_dir(
            ".",
            remote_path="/workspace",
            ignore=[
                ".git",
                ".env",
                ".venv",
                "__pycache__",
                "*.pyc",
                ".pytest_cache",
                "tmp",
                "*.tar.gz",
                "trajectories",
                ".DS_Store",
                "wandb",
                "*.egg-info",
            ],
        )
    )

    @app.function(image=_CHECK_IMAGE, secrets=_SECRETS, cpu=8.0, memory=16384, timeout=900)
    def run_halo_checks() -> int:
        """Run ruff lint, Halo conventions, Odyssey CPU tests, and recipe dataset load check inside the Halo image."""
        if shutil.which("ruff") is None:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ruff"], check=True)
        checks = [
            ["ruff", "check", "odyssey/", "scripts/odyssey/", "tests/cpu/odyssey/"],
            ["pytest", "-m", "cpu", "-v", "tests/cpu/odyssey/"],
            [
                "pytest",
                "-m",
                "cpu",
                "tests/cpu/conventions/test_import_layering.py",
                "tests/cpu/conventions/test_module_names.py",
                "tests/cpu/conventions/test_module_docstring_length.py",
                "tests/cpu/conventions/test_package_inits.py",
                "tests/cpu/conventions/test_mutable_module_state_names.py",
                "tests/cpu/conventions/test_logger_form.py",
                "tests/cpu/conventions/test_messages_name_symbols.py",
                "tests/cpu/conventions/test_env_var_catalogue.py",
                "tests/cpu/conventions/test_env_helpers.py",
                "tests/cpu/conventions/test_env_grpo_prefetch_checks.py",
                "tests/cpu/conventions/test_env_grpo_rollout_checks.py",
                "tests/cpu/conventions/test_defaults_read_their_owner.py",
                "tests/cpu/conventions/test_hosted_conventions_are_stdlib.py",
                "tests/cpu/conventions/test_test_conventions.py",
                "tests/cpu/conventions/test_docs_link_check.py",
                "tests/cpu/conventions/test_docs_restate_no_config_fields.py",
                "tests/cpu/conventions/test_documented_commands.py",
            ],
            [
                sys.executable,
                "-c",
                (
                    "from halo.data.sources.loading import load_dataset_from_source; "
                    "ds = load_dataset_from_source("
                    "'https://huggingface.co/datasets/skundu42/odyssey-training-data/resolve/main/"
                    "stage6/offline_grpo_whitecircle_112groups.jsonl'); "
                    "n = len(ds['train']) if hasattr(ds, 'keys') and 'train' in ds else len(ds); "
                    "print(f'Loaded offline_grpo recipe dataset rows={n}'); "
                    "assert n == 112"
                ),
            ],
        ]
        failed: list[str] = []
        for cmd in checks:
            sys.stdout.write(f"=== Running: {' '.join(cmd)} ===\n")
            sys.stdout.flush()
            proc = subprocess.run(cmd, cwd="/workspace", check=False)
            if proc.returncode != 0:
                failed.append(f"{' '.join(cmd)} (exit {proc.returncode})")
        if failed:
            raise RuntimeError("Checks failed: " + "; ".join(failed))
        return 0

except ImportError:
    pass
