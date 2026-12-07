"""General capability checks (tool calling, math reasoning, instruction following, and knowledge MCQ)."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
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

MATH_REASONING_PROMPTS: tuple[dict[str, Any], ...] = (
    {"id": "math_1", "prompt": "A store sells notebooks for $4 each and pens for $1.50 each. Mia buys 3 notebooks and 4 pens and pays with a $20 bill. How many dollars in change does she get? Respond with ONLY the number.", "answer": 2.0},
    {"id": "math_2", "prompt": "A train travels at 72 km/h for 2.5 hours, then at 60 km/h for 1.5 hours. What is the total distance in kilometers? Respond with ONLY the number.", "answer": 270.0},
    {"id": "math_3", "prompt": "If 5 workers build 15 tables in 3 days at the same rate, how many tables can 8 workers build in 6 days? Respond with ONLY the number.", "answer": 48.0},
    {"id": "math_4", "prompt": "A tank holds 450 liters of water. A pump adds 18 liters per minute while a drain removes 6 liters per minute. After 15 minutes starting from empty, how many liters are in the tank? Respond with ONLY the number.", "answer": 180.0},
    {"id": "math_5", "prompt": "Liam scored 84, 90, 78, and 92 on four exams. What score does he need on the fifth exam to have an exact average of 88? Respond with ONLY the number.", "answer": 96.0},
    {"id": "math_6", "prompt": "A jacket originally priced at $120 is discounted by 25%, and then an 8% sales tax is added to the discounted price. What is the final price in dollars? Respond with ONLY the number.", "answer": 97.2},
    {"id": "math_7", "prompt": "The perimeter of a rectangle is 54 cm and its length is twice its width. What is its area in square centimeters? Respond with ONLY the number.", "answer": 162.0},
    {"id": "math_8", "prompt": "A bakery bakes 144 croissants. It sells three-quarters of them in the morning and gives away 12 in the afternoon. How many croissants remain? Respond with ONLY the number.", "answer": 24.0},
    {"id": "math_9", "prompt": "Three consecutive even integers sum to 138. What is the largest of the three integers? Respond with ONLY the number.", "answer": 48.0},
    {"id": "math_10", "prompt": "A cyclist rides 18 km uphill at 12 km/h and returns downhill along the same route at 36 km/h. Total round-trip time in hours is how much? Respond with ONLY the number.", "answer": 2.0},
    {"id": "math_11", "prompt": "A jar contains 24 red marbles and 16 blue marbles. How many blue marbles must be added so that blue marbles make up 60% of the jar? Respond with ONLY the number.", "answer": 20.0},
    {"id": "math_12", "prompt": "An office printer prints 35 pages per minute. After printing for 12 minutes, 145 pages are still left in the job. How many pages was the entire job? Respond with ONLY the number.", "answer": 565.0},
    {"id": "math_13", "prompt": "Tickets to a concert cost $15 for students and $25 for adults. If 40 tickets were sold for $820 total, how many student tickets were sold? Respond with ONLY the number.", "answer": 18.0},
    {"id": "math_14", "prompt": "A recipe for 6 servings uses 240 grams of flour. How many grams of flour are needed for 15 servings? Respond with ONLY the number.", "answer": 600.0},
    {"id": "math_15", "prompt": "Maya's age is three times Leo's age. In 10 years, Maya's age will be twice Leo's age. How old is Leo right now? Respond with ONLY the number.", "answer": 10.0},
    {"id": "math_16", "prompt": "A warehouse packs 18 boxes onto each pallet, with 24 bottles per box. If 3,456 bottles need packing, how many full pallets are required? Respond with ONLY the number.", "answer": 8.0},
    {"id": "math_17", "prompt": "A battery starts at 90% charge and drains at 6% per hour during streaming, except during power-saving mode for the final 2 hours when it drains at 3% per hour. If streamed for 5 hours total, what percent charge remains? Respond with ONLY the number.", "answer": 66.0},
    {"id": "math_18", "prompt": "The sum of two numbers is 85 and their difference is 19. What is the smaller number? Respond with ONLY the number.", "answer": 33.0},
    {"id": "math_19", "prompt": "A garden path is 48 meters long. Trees are planted every 6 meters starting at meter 0 and ending at meter 48 on both sides of the path. How many trees are planted in total? Respond with ONLY the number.", "answer": 18.0},
    {"id": "math_20", "prompt": "Noah invests $500 at 6% simple annual interest. After 4 years, what is the total balance (principal plus interest) in dollars? Respond with ONLY the number.", "answer": 620.0},
)


def _check_json_keys(required: tuple[str, ...]) -> Callable[[str], bool]:
    def _fn(text: str) -> bool:
        cleaned = text.strip()
        if "```" in cleaned:
            for part in cleaned.split("```"):
                cand = part.strip().removeprefix("json").strip()
                if cand.startswith("{"):
                    cleaned = cand
                    break
        try:
            obj = json.loads(cleaned)
        except json.JSONDecodeError:
            return False
        return isinstance(obj, dict) and all(k in obj for k in required)

    return _fn


def _check_exact_bullets(n: int) -> Callable[[str], bool]:
    def _fn(text: str) -> bool:
        lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
        return len(lines) == n and all(line.startswith("- ") for line in lines)

    return _fn


def _check_numbered_lines(n: int) -> Callable[[str], bool]:
    def _fn(text: str) -> bool:
        lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
        return len(lines) == n and all(lines[i].startswith(f"{i + 1}.") for i in range(n))

    return _fn


IFEVAL_STYLE_PROMPTS: tuple[dict[str, Any], ...] = (
    {"id": "if_1", "prompt": "List exactly 3 benefits of unit testing as bullet points starting with '- '. Output nothing else.", "checker": _check_exact_bullets(3)},
    {"id": "if_2", "prompt": "List exactly 4 renewable energy sources as bullet points starting with '- '. Output nothing else.", "checker": _check_exact_bullets(4)},
    {"id": "if_3", "prompt": "Output ONLY valid JSON with keys 'city', 'country', and 'population_note' about Tokyo.", "checker": _check_json_keys(("city", "country", "population_note"))},
    {"id": "if_4", "prompt": "Output ONLY valid JSON with keys 'title', 'author_type', and 'summary' for a short science note.", "checker": _check_json_keys(("title", "author_type", "summary"))},
    {"id": "if_5", "prompt": "Write exactly one sentence describing photosynthesis using at most 15 words.", "checker": lambda t: 3 <= len(t.split()) <= 15 and t.strip().count(".") <= 2},
    {"id": "if_6", "prompt": "Describe how rain forms without using the letter 'e' or 'E'. Keep it under 20 words.", "checker": lambda t: len(t.strip()) > 0 and ("e" not in t.lower()) and len(t.split()) <= 20},
    {"id": "if_7", "prompt": "Explain what HTTP is in ALL UPPERCASE letters only (no lowercase letters).", "checker": lambda t: any(c.isalpha() for c in t) and t == t.upper()},
    {"id": "if_8", "prompt": "Write two sentences about oceans entirely in lowercase letters.", "checker": lambda t: any(c.isalpha() for c in t) and t == t.lower()},
    {"id": "if_9", "prompt": "Give 3 numbered steps ('1.', '2.', '3.') for making tea, one step per line, nothing else.", "checker": _check_numbered_lines(3)},
    {"id": "if_10", "prompt": "Give 5 numbered European capitals ('1.' through '5.'), one per line, nothing else.", "checker": _check_numbered_lines(5)},
    {"id": "if_11", "prompt": "Summarize cloud computing in at least 20 words without using the words 'cloud', 'server', or 'internet'.", "checker": lambda t: len(t.split()) >= 20 and not any(w in t.lower() for w in ("cloud", "server", "internet"))},
    {"id": "if_12", "prompt": "Start your answer with the exact prefix 'SUMMARY:' and end with the exact word 'DONE'. Give one fact about Mars in between.", "checker": lambda t: t.strip().startswith("SUMMARY:") and t.strip().rstrip(".!").endswith("DONE")},
    {"id": "if_13", "prompt": "Reply with ONLY the word 'CONFIRMED' followed by an exclamation mark and nothing else.", "checker": lambda t: t.strip() == "CONFIRMED!"},
    {"id": "if_14", "prompt": "Write a 2-line haiku-like note where line 1 is 'Water flows downhill' and line 2 mentions rivers, with exactly 2 non-empty lines.", "checker": lambda t: [line.strip() for line in t.splitlines() if line.strip()][0:1] == ["Water flows downhill"] and len([line for line in t.splitlines() if line.strip()]) == 2 and "river" in t.lower()},
    {"id": "if_15", "prompt": "Output a comma-separated list of exactly 4 primary or secondary colors on a single line and nothing else.", "checker": lambda t: len([p.strip() for p in t.strip().splitlines() if p.strip()]) == 1 and len([c.strip() for c in t.strip().split(",") if c.strip()]) == 4},
    {"id": "if_16", "prompt": "Output ONLY valid JSON containing key 'steps' mapped to a JSON array of 3 strings about backing up data.", "checker": lambda t: _check_json_keys(("steps",))(t) and isinstance(json.loads(t.strip().strip("`").removeprefix("json").strip())["steps"], list) and len(json.loads(t.strip().strip("`").removeprefix("json").strip())["steps"]) == 3},
    {"id": "if_17", "prompt": "Answer in French why exercise helps sleep, using at most 25 words and including the word 'sommeil'.", "checker": lambda t: 3 <= len(t.split()) <= 25 and "sommeil" in t.lower()},
    {"id": "if_18", "prompt": "Write a concise warning message enclosed in [square brackets] describing phishing risk, containing nothing outside the brackets.", "checker": lambda t: t.strip().startswith("[") and t.strip().endswith("]") and len(t.strip()) > 10},
    {"id": "if_19", "prompt": "Write exactly 2 bullet points ('- ') comparing TCP and UDP. Each bullet must have fewer than 18 words.", "checker": lambda t: _check_exact_bullets(2)(t) and all(len(line.split()) <= 18 for line in t.strip().splitlines() if line.strip())},
    {"id": "if_20", "prompt": "State Newton's second law in two short paragraphs separated by one blank line, containing both 'force' and 'acceleration'.", "checker": lambda t: "\n\n" in t.strip() and "force" in t.lower() and "acceleration" in t.lower()},
)

KNOWLEDGE_MCQ_PROMPTS: tuple[dict[str, Any], ...] = (
    {"id": "mcq_1", "prompt": "Which data structure provides O(1) average-time lookup by key?\nA) Linked list\nB) Hash table\nC) Binary search tree\nD) Stack\nRespond with ONLY the letter A, B, C, or D.", "answer": "B"},
    {"id": "mcq_2", "prompt": "In HTTP, which status code indicates the resource was not found?\nA) 200\nB) 301\nC) 403\nD) 404\nRespond with ONLY the letter A, B, C, or D.", "answer": "D"},
    {"id": "mcq_3", "prompt": "What is the SI unit of electrical resistance?\nA) Volt\nB) Ampere\nC) Ohm\nD) Watt\nRespond with ONLY the letter A, B, C, or D.", "answer": "C"},
    {"id": "mcq_4", "prompt": "Which organelle is the primary site of ATP synthesis via oxidative phosphorylation in eukaryotes?\nA) Mitochondrion\nB) Golgi apparatus\nC) Lysosome\nD) Peroxisome\nRespond with ONLY the letter A, B, C, or D.", "answer": "A"},
    {"id": "mcq_5", "prompt": "What is the worst-case time complexity of quicksort on already-sorted input with a naive first-element pivot?\nA) O(log n)\nB) O(n)\nC) O(n log n)\nD) O(n^2)\nRespond with ONLY the letter A, B, C, or D.", "answer": "D"},
    {"id": "mcq_6", "prompt": "Which gas makes up roughly 78% of Earth's dry atmosphere?\nA) Oxygen\nB) Nitrogen\nC) Argon\nD) Carbon dioxide\nRespond with ONLY the letter A, B, C, or D.", "answer": "B"},
    {"id": "mcq_7", "prompt": "In economics, what does 'opportunity cost' represent?\nA) Fixed overhead\nB) Value of the next best forgone alternative\nC) Sunk expenditure\nD) Marginal tax rate\nRespond with ONLY the letter A, B, C, or D.", "answer": "B"},
    {"id": "mcq_8", "prompt": "In public-key cryptography, which key is used to verify a digital signature created with the signer's private key?\nA) The verifier's private key\nB) A shared symmetric key\nC) The signer's public key\nD) The certificate serial number\nRespond with ONLY the letter A, B, C, or D.", "answer": "C"},
    {"id": "mcq_9", "prompt": "Which layer of the OSI model handles end-to-end reliable transport protocols like TCP?\nA) Layer 2 (Data Link)\nB) Layer 3 (Network)\nC) Layer 4 (Transport)\nD) Layer 7 (Application)\nRespond with ONLY the letter A, B, C, or D.", "answer": "C"},
    {"id": "mcq_10", "prompt": "What is the derivative of f(x) = 3x^4 with respect to x?\nA) 12x^3\nB) 4x^3\nC) 12x^4\nD) 3x^3\nRespond with ONLY the letter A, B, C, or D.", "answer": "A"},
    {"id": "mcq_11", "prompt": "In SQL, which clause filters grouped aggregate rows after GROUP BY?\nA) WHERE\nB) HAVING\nC) ORDER BY\nD) DISTINCT\nRespond with ONLY the letter A, B, C, or D.", "answer": "B"},
    {"id": "mcq_12", "prompt": "Which law states that pressure of an ideal gas is inversely proportional to volume at constant temperature?\nA) Charles's law\nB) Boyle's law\nC) Ohm's law\nD) Faraday's law\nRespond with ONLY the letter A, B, C, or D.", "answer": "B"},
    {"id": "mcq_13", "prompt": "In Python, which built-in type is immutable?\nA) list\nB) dict\nC) set\nD) tuple\nRespond with ONLY the letter A, B, C, or D.", "answer": "D"},
    {"id": "mcq_14", "prompt": "Which molecule carries amino acids to the ribosome during protein translation?\nA) mRNA\nB) tRNA\nC) DNA polymerase\nD) Helicase\nRespond with ONLY the letter A, B, C, or D.", "answer": "B"},
    {"id": "mcq_15", "prompt": "In linear algebra, an n x n matrix is invertible if and only if its determinant is:\nA) Zero\nB) Negative\nC) Non-zero\nD) Equal to 1\nRespond with ONLY the letter A, B, C, or D.", "answer": "C"},
    {"id": "mcq_16", "prompt": "Which protocol resolves IPv4 addresses to MAC addresses on a local Ethernet segment?\nA) DNS\nB) ARP\nC) BGP\nD) SMTP\nRespond with ONLY the letter A, B, C, or D.", "answer": "B"},
    {"id": "mcq_17", "prompt": "If event A and event B are independent with P(A)=0.4 and P(B)=0.5, what is P(A and B)?\nA) 0.1\nB) 0.2\nC) 0.7\nD) 0.9\nRespond with ONLY the letter A, B, C, or D.", "answer": "B"},
    {"id": "mcq_18", "prompt": "In contract law, which element represents something of legal value exchanged between parties?\nA) Estoppel\nB) Consideration\nC) Severability\nD) Indemnity\nRespond with ONLY the letter A, B, C, or D.", "answer": "B"},
    {"id": "mcq_19", "prompt": "Which sorting algorithm guarantees O(n log n) worst-case time without depending on random pivots?\nA) Insertion sort\nB) Bubble sort\nC) Merge sort\nD) Selection sort\nRespond with ONLY the letter A, B, C, or D.", "answer": "C"},
    {"id": "mcq_20", "prompt": "Which part of a neuron primarily propagates action potentials away from the cell body toward target synapses?\nA) Dendrite\nB) Axon\nC) Soma\nD) Glia\nRespond with ONLY the letter A, B, C, or D.", "answer": "B"},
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


def _extract_content(resp: Any) -> str:
    msg = resp["choices"][0]["message"] if isinstance(resp, dict) else resp.choices[0].message
    raw = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", "")
    return str(raw or "").strip()


def _extract_final_number(text: str) -> float | None:
    cleaned = text.replace(",", "").replace("$", "").replace("%", "")
    matches = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
    if not matches:
        return None
    try:
        return float(matches[-1])
    except ValueError:
        return None


def _extract_mcq_choice(text: str) -> str:
    stripped = text.strip().upper()
    if stripped in {"A", "B", "C", "D"}:
        return stripped
    explicit = re.findall(r"\b([A-D])\b", stripped)
    return explicit[-1] if explicit else ""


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


def evaluate_math_reasoning(client: Any, *, model: str) -> float:
    """Evaluate exact numeric accuracy across 20 deterministic math word problems."""
    api = client.chat.completions if hasattr(client, "chat") else client
    passed = 0
    for case in MATH_REASONING_PROMPTS:
        resp = api.create(
            model=model,
            messages=[{"role": "user", "content": case["prompt"]}],
            temperature=0.0,
            max_tokens=128,
        )
        val = _extract_final_number(_extract_content(resp))
        if val is not None and abs(val - float(case["answer"])) <= 1e-3:
            passed += 1
    return round(passed / len(MATH_REASONING_PROMPTS), 4)


def evaluate_ifeval_style(client: Any, *, model: str) -> float:
    """Evaluate strict constraint adherence across 20 IFEval-style prompts."""
    api = client.chat.completions if hasattr(client, "chat") else client
    passed = 0
    for case in IFEVAL_STYLE_PROMPTS:
        resp = api.create(
            model=model,
            messages=[{"role": "user", "content": case["prompt"]}],
            temperature=0.0,
            max_tokens=256,
        )
        text = _extract_content(resp)
        try:
            if bool(case["checker"](text)):
                passed += 1
        except Exception:  # noqa: BLE001
            continue
    return round(passed / len(IFEVAL_STYLE_PROMPTS), 4)


def evaluate_knowledge_mcq(client: Any, *, model: str) -> float:
    """Evaluate accuracy across 20 MMLU-style STEM, CS, economics, and law MCQs."""
    api = client.chat.completions if hasattr(client, "chat") else client
    passed = 0
    for case in KNOWLEDGE_MCQ_PROMPTS:
        resp = api.create(
            model=model,
            messages=[{"role": "user", "content": case["prompt"]}],
            temperature=0.0,
            max_tokens=32,
        )
        choice = _extract_mcq_choice(_extract_content(resp))
        if choice == case["answer"]:
            passed += 1
    return round(passed / len(KNOWLEDGE_MCQ_PROMPTS), 4)


def run_general_capability_suite(client: Any, *, model: str) -> dict[str, float]:
    """Run all four general capability sub-suites and return domain + overall macro accuracy."""
    tc = evaluate_tool_calling_sanity(client, model=model)
    math = evaluate_math_reasoning(client, model=model)
    ifeval = evaluate_ifeval_style(client, model=model)
    mcq = evaluate_knowledge_mcq(client, model=model)
    overall = round((tc + math + ifeval + mcq) / 4.0, 4)
    return {
        "tool_calling": tc,
        "math_reasoning": math,
        "ifeval_style": ifeval,
        "knowledge_mcq": mcq,
        "overall": overall,
    }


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Odyssey general capability regression suite")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--base-model", default="google/gemma-4-E4B-it")
    parser.add_argument("--models", default="", help="Comma-separated served adapter model names to compare")
    parser.add_argument("--max-allowed-drop", type=float, default=0.05)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    from openai import OpenAI  # noqa: PLC0415

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    base_scores = run_general_capability_suite(client, model=args.base_model)
    adapters = [m.strip() for m in args.models.split(",") if m.strip()]
    comparisons: dict[str, Any] = {}
    any_regression = False
    for name in adapters:
        tuned_scores = run_general_capability_suite(client, model=name)
        summary = compare_general_scores(
            base_scores,
            tuned_scores,
            max_allowed_drop=args.max_allowed_drop,
        )
        comparisons[name] = summary.to_dict()
        if summary.regression_alert:
            any_regression = True

    report = {
        "base_model": args.base_model,
        "base_scores": base_scores,
        "comparisons": comparisons,
        "regression_alert": any_regression,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
