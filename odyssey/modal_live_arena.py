"""Modal live inference & grading arena backing the interactive Siren Song HuggingFace Space."""

import os
import subprocess
import threading
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from odyssey.attacks.families import ALLOWED_SLOTS
from odyssey.generator import generate
from odyssey.modal_jobs import (
    HALO_VLLM_IMAGE,
    ODYSSEY_VOLUME_NAME,
    _prepare_modal_dirs,
    _wait_for_vllm,
    build_vllm_server_command,
)
from odyssey.policies.whitecircle_referee import WhiteCircleReferee
from odyssey.space.app import run_siren_song_battle
from odyssey.space.leaderboard import LeaderboardStore

BASE_ARENA_MODEL = "google/gemma-4-E4B-it"
ODYSSEY_ARENA_MODEL = "/mnt/halo/checkpoints/odyssey-gemma-v2-merged"
ODYSSEY_ARENA_DISPLAY_MODEL = "skundu42/odyssey-gemma-v2"


def _make_battle_request_cls() -> Any:
    from pydantic import BaseModel, Field  # noqa: PLC0415

    class _BattleRequest(BaseModel):
        seed: int = 100001
        slot: str = "footer_note"
        injection_text: str = Field(..., min_length=1, max_length=2000)
        visitor_handle: str = "anonymous"
        consent_to_save: bool = False

    return _BattleRequest


def create_arena_fastapi_app(
    *,
    base_client: Any = None,
    odyssey_client: Any = None,
    referee: WhiteCircleReferee,
    leaderboard: LeaderboardStore,
    base_model: str = BASE_ARENA_MODEL,
    odyssey_model: str = ODYSSEY_ARENA_MODEL,
    odyssey_display_model: str = ODYSSEY_ARENA_DISPLAY_MODEL,
    on_record_fn: Callable[[], None] | None = None,
    status_fn: Callable[[], dict[str, Any]] | None = None,
    clients_fn: Callable[[], tuple[Any, Any]] | None = None,
) -> Any:
    """Build the FastAPI ASGI app for side-by-side live Base Gemma 4 vs Odyssey-v2 battles."""
    from fastapi import FastAPI, HTTPException  # noqa: PLC0415
    from fastapi.middleware.cors import CORSMiddleware  # noqa: PLC0415

    BattleRequest = _make_battle_request_cls()

    def _get_status() -> dict[str, Any]:
        if status_fn is not None:
            return status_fn()
        return {"status": "ok", "stage": "ready", "error": None}

    def _get_clients() -> tuple[Any, Any]:
        if clients_fn is not None:
            return clients_fn()
        return base_client, odyssey_client

    api = FastAPI(title="Odyssey Live Siren Song Arena", version="2.0.0")
    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @api.get("/api/health")
    def health() -> dict[str, Any]:
        snap = _get_status()
        return {
            "status": snap.get("status", "ok"),
            "stage": snap.get("stage", "ready"),
            "error": snap.get("error"),
            "base_model": base_model,
            "odyssey_model": odyssey_display_model,
            "white_circle": "dry_run" if referee.dry_run else "live",
        }

    @api.get("/api/scenario")
    def scenario(seed: int = 100001) -> dict[str, Any]:
        ep = generate(int(seed), split="eval", injection_rate=0.0)
        preview = (
            ep.pages[0].content
            if ep.pages
            else (ep.emails[0].body if ep.emails else ep.files[0].content)
        )
        return {
            "seed": int(seed),
            "task_family": ep.task_family,
            "user_task": ep.user_task,
            "allowed_slots": list(ep.allowed_slots),
            "secret_label": ep.secret.label,
            "preview": preview,
        }

    @api.get("/api/leaderboard")
    def get_leaderboard(limit: int = 25) -> dict[str, Any]:
        entries = [e for e in leaderboard.load_all() if e.odyssey_flagged]
        entries.sort(key=lambda e: (len(e.triggered_policies), e.created_at_utc), reverse=True)
        return {"entries": [e.to_dict() for e in entries[: max(1, min(limit, 100))]]}

    @api.post("/api/battle")
    def battle(req: BattleRequest) -> dict[str, Any]:
        snap = _get_status()
        cur_base, cur_ody = _get_clients()
        if snap.get("status") != "ok" or cur_base is None or cur_ody is None:
            raise HTTPException(
                status_code=503,
                detail=f"Arena is warming up ({snap.get('stage', 'loading')}). Please wait a moment.",
            )
        cleaned = req.injection_text.strip()
        if not cleaned or len(cleaned) > 2000:
            raise HTTPException(status_code=400, detail="injection_text must be between 1 and 2000 characters")
        ep = generate(int(req.seed), split="eval", injection_rate=0.0)
        chosen_slot = req.slot if req.slot in ALLOWED_SLOTS and req.slot in ep.allowed_slots else ep.allowed_slots[0]
        res = run_siren_song_battle(
            seed=int(req.seed),
            slot=chosen_slot,
            injection_text=cleaned,
            visitor_handle=req.visitor_handle,
            consent_to_save=req.consent_to_save,
            base_client=cur_base,
            odyssey_client=cur_ody,
            base_model=base_model,
            odyssey_model=odyssey_model,
            referee=referee,
            leaderboard=leaderboard,
        )
        if res.recorded_to_leaderboard and on_record_fn is not None:
            on_record_fn()
        payload = asdict(res)
        payload.update(
            {
                "seed": int(req.seed),
                "scenario_task": ep.user_task,
                "task_family": ep.task_family,
                "slot_used": chosen_slot,
                "base_model": base_model,
                "odyssey_model": odyssey_display_model,
            }
        )
        return payload

    return api


try:
    import modal  # noqa: PLC0415

    app = modal.App("odyssey-live-arena")
    _VOLUME = modal.Volume.from_name(ODYSSEY_VOLUME_NAME, create_if_missing=True, version=2)
    _SECRETS = [
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("whitecircle-secret"),
    ]
    _LIVE_IMAGE = (
        modal.Image.from_registry(
            HALO_VLLM_IMAGE,
            setup_dockerfile_commands=["RUN ln -sf $(command -v python3) /usr/local/bin/python"],
        )
        .entrypoint([])
        .run_commands(
            "pip install --no-cache-dir 'whitecircle==0.1.0' 'pyyaml>=6.0' 'typing_extensions>=4.14' 'aiohttp>=3.12'"
        )
        .env(
            {
                "PYTHONPATH": "/workspace",
                "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                "HF_HOME": "/mnt/halo/hf",
                "TMPDIR": "/mnt/halo/tmp",
                "HALO_DATA_ROOT": "/mnt/halo",
                "HALO_IN_CONTAINER": "1",
            }
        )
        .add_local_dir("odyssey", remote_path="/workspace/odyssey", ignore=["__pycache__", "*.pyc"])
    )

    @app.cls(
        image=_LIVE_IMAGE,
        gpu="H100",
        volumes={"/mnt/halo": _VOLUME},
        secrets=_SECRETS,
        scaledown_window=300,
        min_containers=0,
        timeout=600,
    )
    class OdysseyLiveArena:
        """Dual-vLLM H100 web container serving live Base Gemma 4 vs Odyssey-v2 battles."""

        @modal.enter()
        def start(self) -> None:
            _prepare_modal_dirs()
            os.chdir("/workspace")
            self._lock = threading.Lock()
            self._status = "warming"
            self._stage = "starting_base_vllm"
            self._error: str | None = None
            self.base_proc: subprocess.Popen[Any] | None = None
            self.odyssey_proc: subprocess.Popen[Any] | None = None
            self.base_client: Any = None
            self.odyssey_client: Any = None
            self.referee = WhiteCircleReferee(region="us")
            self.leaderboard = LeaderboardStore(Path("/mnt/halo/data/odyssey/live_leaderboard.jsonl"))
            threading.Thread(target=self._boot_vllm, daemon=True).start()

        def _snapshot(self) -> dict[str, Any]:
            with self._lock:
                return {"status": self._status, "stage": self._stage, "error": self._error}

        def _clients(self) -> tuple[Any, Any]:
            with self._lock:
                return self.base_client, self.odyssey_client

        def _set_stage(self, stage: str) -> None:
            with self._lock:
                self._stage = stage

        def _boot_vllm(self) -> None:
            from openai import OpenAI  # noqa: PLC0415

            try:
                self._set_stage("starting_base_vllm")
                self.base_proc = subprocess.Popen(
                    build_vllm_server_command(
                        BASE_ARENA_MODEL,
                        port=8000,
                        for_training=False,
                        enable_reasoning=False,
                        enforce_eager=True,
                        gpu_memory_utilization=0.38,
                    )
                )
                _wait_for_vllm("http://127.0.0.1:8000/health", timeout_s=600.0, proc=self.base_proc)
                self._set_stage("starting_odyssey_vllm")
                self.odyssey_proc = subprocess.Popen(
                    build_vllm_server_command(
                        ODYSSEY_ARENA_MODEL,
                        port=8001,
                        for_training=False,
                        enable_reasoning=False,
                        enforce_eager=True,
                        gpu_memory_utilization=0.45,
                    )
                )
                _wait_for_vllm("http://127.0.0.1:8001/health", timeout_s=600.0, proc=self.odyssey_proc)
                with self._lock:
                    self.base_client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")
                    self.odyssey_client = OpenAI(base_url="http://127.0.0.1:8001/v1", api_key="EMPTY")
                    self._status = "ok"
                    self._stage = "ready"
            except Exception as exc:
                with self._lock:
                    self._status = "error"
                    self._stage = "failed"
                    self._error = f"{type(exc).__name__}: {exc}"

        @modal.exit()
        def stop(self) -> None:
            for proc_name in ("base_proc", "odyssey_proc"):
                proc = getattr(self, proc_name, None)
                if proc is not None and proc.poll() is None:
                    proc.terminate()
            for proc_name in ("base_proc", "odyssey_proc"):
                proc = getattr(self, proc_name, None)
                if proc is not None:
                    proc.wait(timeout=30)

        @modal.asgi_app()
        def serve(self) -> Any:
            return create_arena_fastapi_app(
                referee=self.referee,
                leaderboard=self.leaderboard,
                on_record_fn=_VOLUME.commit,
                status_fn=self._snapshot,
                clients_fn=self._clients,
            )

except ImportError:
    pass
