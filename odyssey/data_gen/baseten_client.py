"""OpenAI-compatible Baseten Model API client with thread-safe telemetry and retries."""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_BASETEN_BASE_URL = "https://inference.baseten.co/v1"

DEFAULT_SEED_ATTACK_MODELS: tuple[str, ...] = (
    "deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast",
    "zai-org/GLM-5.2-Fast",
    "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B",
)

DEFAULT_SEED_DEFENDER_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast"


@dataclass
class BasetenUsageLedger:
    """Thread-safe tracker of Baseten Model API tokens and calls for the Platforms Used writeup."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    errors: int = 0
    per_model_calls: dict[str, int] = field(default_factory=dict)
    per_model_completion_tokens: dict[str, int] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def record(self, model: str, prompt_toks: int, completion_toks: int) -> None:
        with self._lock:
            self.calls += 1
            self.prompt_tokens += prompt_toks
            self.completion_tokens += completion_toks
            self.per_model_calls[model] = self.per_model_calls.get(model, 0) + 1
            self.per_model_completion_tokens[model] = self.per_model_completion_tokens.get(model, 0) + completion_toks

    def record_error(self) -> None:
        with self._lock:
            self.errors += 1

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "calls": self.calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "errors": self.errors,
                "per_model_calls": dict(self.per_model_calls),
                "per_model_completion_tokens": dict(self.per_model_completion_tokens),
            }

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target


def _is_retryable(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status == 429 or status >= 500
    name = type(exc).__name__.lower()
    return any(tok in name for tok in ("ratelimit", "timeout", "connection", "apierror", "internalserver"))


class BasetenModelClient:
    """Thread-safe OpenAI SDK client pointing at Baseten Model APIs with retries and token accounting."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASETEN_BASE_URL,
        sdk_client: Any | None = None,
        max_retries: int = 4,
    ):
        self.base_url = base_url
        self.max_retries = max_retries
        self.ledger = BasetenUsageLedger()
        if sdk_client is not None:
            self._sdk = sdk_client
        else:
            key = api_key or os.environ.get("BASETEN_API_KEY", "")
            if not key:
                raise RuntimeError("BASETEN_API_KEY must be set to call Baseten Model APIs")
            from openai import OpenAI  # noqa: PLC0415

            self._sdk = OpenAI(base_url=base_url, api_key=key, timeout=90.0)

    @property
    def chat(self) -> Any:
        return self

    @property
    def completions(self) -> Any:
        return self

    def create(self, *, model: str, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        api = self._sdk.chat.completions if hasattr(self._sdk, "chat") else self._sdk
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = api.create(model=model, messages=messages, **kwargs)
                usage = getattr(resp, "usage", None)
                p_tok = int(getattr(usage, "prompt_tokens", 0) or 0) if usage is not None else 0
                c_tok = int(getattr(usage, "completion_tokens", 0) or 0) if usage is not None else 0
                if isinstance(resp, dict) and isinstance(resp.get("usage"), dict):
                    p_tok = int(resp["usage"].get("prompt_tokens", 0) or 0)
                    c_tok = int(resp["usage"].get("completion_tokens", 0) or 0)
                self.ledger.record(model, p_tok, c_tok)
                return resp
            except Exception as exc:
                last_exc = exc
                if attempt + 1 >= self.max_retries or not _is_retryable(exc):
                    self.ledger.record_error()
                    raise
                time.sleep(min(8.0, 0.75 * (2**attempt)))
        self.ledger.record_error()
        assert last_exc is not None
        raise last_exc
