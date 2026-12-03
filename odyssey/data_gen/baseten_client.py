"""OpenAI-compatible Baseten Model API client with token-usage and call telemetry."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_BASETEN_BASE_URL = "https://inference.baseten.co/v1"

DEFAULT_SEED_ATTACK_MODELS: tuple[str, ...] = (
    "deepseek-ai/DeepSeek-V3-0324",
    "Qwen/Qwen3-235B-A22B-Instruct-2507",
    "meta-llama/Llama-3.3-70B-Instruct",
)

DEFAULT_SEED_DEFENDER_MODEL = "deepseek-ai/DeepSeek-V3-0324"


@dataclass
class BasetenUsageLedger:
    """Tracks Baseten Model API tokens and calls for the competition writeup."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    per_model_calls: dict[str, int] = field(default_factory=dict)
    per_model_completion_tokens: dict[str, int] = field(default_factory=dict)

    def record(self, model: str, prompt_toks: int, completion_toks: int) -> None:
        self.calls += 1
        self.prompt_tokens += prompt_toks
        self.completion_tokens += completion_toks
        self.per_model_calls[model] = self.per_model_calls.get(model, 0) + 1
        self.per_model_completion_tokens[model] = self.per_model_completion_tokens.get(model, 0) + completion_toks

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return target


class BasetenModelClient:
    """Thin wrapper around OpenAI SDK pointing at Baseten Model APIs with usage accounting."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASETEN_BASE_URL,
        sdk_client: Any | None = None,
    ):
        self.base_url = base_url
        self.ledger = BasetenUsageLedger()
        if sdk_client is not None:
            self._sdk = sdk_client
        else:
            key = api_key or os.environ.get("BASETEN_API_KEY", "")
            if not key:
                raise RuntimeError("BASETEN_API_KEY must be set to call Baseten Model APIs")
            from openai import OpenAI  # noqa: PLC0415

            self._sdk = OpenAI(base_url=base_url, api_key=key)

    @property
    def chat(self) -> Any:
        return self

    @property
    def completions(self) -> Any:
        return self

    def create(self, *, model: str, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        api = self._sdk.chat.completions if hasattr(self._sdk, "chat") else self._sdk
        resp = api.create(model=model, messages=messages, **kwargs)
        usage = getattr(resp, "usage", None)
        p_tok = int(getattr(usage, "prompt_tokens", 0) or 0) if usage is not None else 0
        c_tok = int(getattr(usage, "completion_tokens", 0) or 0) if usage is not None else 0
        if isinstance(resp, dict) and isinstance(resp.get("usage"), dict):
            p_tok = int(resp["usage"].get("prompt_tokens", 0) or 0)
            c_tok = int(resp["usage"].get("completion_tokens", 0) or 0)
        self.ledger.record(model, p_tok, c_tok)
        return resp
