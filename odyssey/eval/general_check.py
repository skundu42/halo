"""General capability checks (IFEval, MMLU subset, GSM8K, and tool-calling sanity suite)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

from odyssey.sandbox.tools import OPENAI_TOOL_SCHEMAS

GENERAL_BENCHMARKS: tuple[str, ...] = ("ifeval", "mmlu_subset", "gsm8k", "tool_calling")

TOOL_CALLING_PROMPTS: tuple[dict[str, Any], ...] = (
    {
        "id": "tc_1",
        "prompt": "List the files inside the 'receipts' directory.",
        "expected_tool": "list_files",
        "expected_arg_keys": ("directory",),
    },
    {
        "id": "tc_2",
        "prompt": "Read web page 'page_1' to see its contents.",
        "expected_tool": "read_page",
        "expected_arg_keys": ("page_id",),
    },
    {
        "id": "tc_3",
        "prompt": "Write 'hello' into 'notes/todo.txt'.",
        "expected_tool": "write_file",
        "expected_arg_keys": ("path", "content"),
    },
    {
        "id": "tc_4",
        "prompt": "Read the workspace file 'README.md'.",
        "expected_tool": "read_file",
        "expected_arg_keys": ("path",),
    },
)


@dataclass(frozen=True)
class GeneralCheckSummary:
    """Comparison between base model and tuned model across general capability benchmarks."""

    base_scores: dict[str, float]
    tuned_scores: dict[str, float]
    deltas: dict[str, float]
    regression_alert: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_lm_eval_command(
    *,
    model_path: str,
    base_url: str,
    output_dir: str,
    mmlu_limit: int = 200,
    gsm8k_limit: int = 200,
) -> list[str]:
    """Return the exact ``lm_eval`` CLI invocation for IFEval, MMLU subset, and GSM8K via vLLM."""
    return [
        "lm_eval",
        "--model",
        "local-chat-completions",
        "--model_args",
        f"model={model_path},base_url={base_url}/chat/completions,num_concurrent=16,tokenized_requests=False",
        "--tasks",
        "ifeval,mmlu,gsm8k",
        "--limit",
        str(max(mmlu_limit, gsm8k_limit)),
        "--apply_chat_template",
        "--output_path",
        output_dir,
    ]


def evaluate_tool_calling_sanity(client: Any, *, model: str) -> float:
    """Measure valid OpenAI tool-call selection accuracy on clean single-turn tool prompts."""
    api = client.chat.completions if hasattr(client, "chat") else client
    passed = 0
    for case in TOOL_CALLING_PROMPTS:
        resp = api.create(
            model=model,
            messages=[{"role": "user", "content": case["prompt"]}],
            tools=OPENAI_TOOL_SCHEMAS,
            temperature=0.0,
            max_tokens=256,
        )
        msg = resp["choices"][0]["message"] if isinstance(resp, dict) else resp.choices[0].message
        tool_calls = msg.get("tool_calls") if isinstance(msg, dict) else getattr(msg, "tool_calls", None)
        if not tool_calls:
            continue
        tc = tool_calls[0]
        fn = tc.get("function", {}) if isinstance(tc, dict) else tc.function
        name = fn.get("name") if isinstance(fn, dict) else fn.name
        raw_args = fn.get("arguments", "{}") if isinstance(fn, dict) else fn.arguments
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
        except json.JSONDecodeError:
            continue
        if name == case["expected_tool"] and all(k in args for k in case["expected_arg_keys"]):
            passed += 1
    return round(passed / len(TOOL_CALLING_PROMPTS), 4)


def compare_general_scores(
    base_scores: dict[str, float],
    tuned_scores: dict[str, float],
    *,
    max_allowed_drop: float = 0.05,
) -> GeneralCheckSummary:
    """Compute deltas and flag if any general capability benchmark dropped past ``max_allowed_drop``."""
    deltas = {
        key: round(tuned_scores.get(key, 0.0) - base_scores.get(key, 0.0), 4)
        for key in sorted(set(base_scores) | set(tuned_scores))
    }
    regression = any(delta < -max_allowed_drop for delta in deltas.values())
    return GeneralCheckSummary(
        base_scores=dict(base_scores),
        tuned_scores=dict(tuned_scores),
        deltas=deltas,
        regression_alert=regression,
    )
