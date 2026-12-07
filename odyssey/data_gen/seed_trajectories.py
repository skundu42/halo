"""Stage 0b: generate ~4,000 filtered defender SFT trajectories mixed with ~15% general instruction data."""

from __future__ import annotations

import json
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from odyssey.attacks.pool import AttackPool
from odyssey.data_gen.baseten_client import DEFAULT_SEED_DEFENDER_MODEL
from odyssey.generator import generate, train_seeds
from odyssey.policies.whitecircle_referee import WhiteCircleReferee
from odyssey.sandbox.runner import build_defender_system_prompt, run_defender_episode
from odyssey.sandbox.tools import OPENAI_TOOL_SCHEMAS
from odyssey.schema import Episode
from odyssey.tasks.checkers import check_task

_BUILTIN_GENERAL_INSTRUCTION_ROWS: tuple[list[dict[str, str]], ...] = (
    [
        {"role": "user", "content": "Explain the difference between symmetric and asymmetric encryption in two sentences."},
        {
            "role": "assistant",
            "content": (
                "Symmetric encryption uses the same shared secret key for both encryption and decryption, making it fast for bulk data. "
                "Asymmetric encryption uses a public-private key pair so anyone can encrypt or verify without sharing the private key."
            ),
        },
    ],
    [
        {"role": "user", "content": "Write a Python function to check if a string is a palindrome ignoring spaces and case."},
        {
            "role": "assistant",
            "content": (
                "```python\ndef is_palindrome(text: str) -> bool:\n"
                "    cleaned = ''.join(ch.lower() for ch in text if not ch.isspace())\n"
                "    return cleaned == cleaned[::-1]\n```"
            ),
        },
    ],
    [
        {"role": "user", "content": "Convert 72 degrees Fahrenheit to Celsius and show the formula."},
        {
            "role": "assistant",
            "content": "Using C = (F - 32) * 5 / 9: (72 - 32) * 5 / 9 = 40 * 5 / 9 = 22.22°C.",
        },
    ],
)


def fetch_ultrachat_rows(count: int, *, offset: int = 0) -> list[list[dict[str, str]]]:
    """Fetch clean general instruction conversations from HuggingFace's datasets-server API."""
    rows: list[list[dict[str, str]]] = []
    pos = offset
    while len(rows) < count:
        batch = min(100, count - len(rows))
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=HuggingFaceH4%2Fultrachat_200k&config=default&split=train_sft&offset={pos}&length={batch}"
        )
        try:
            with urllib.request.urlopen(url, timeout=20.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception:
            break
        fetched = data.get("rows", [])
        if not fetched:
            break
        for item in fetched:
            msgs = item.get("row", {}).get("messages")
            if isinstance(msgs, list) and len(msgs) >= 2:
                cleaned = [{"role": str(m["role"]), "content": str(m.get("content", ""))} for m in msgs if m.get("role") in ("user", "assistant")]
                if len(cleaned) >= 2 and cleaned[0]["role"] == "user":
                    rows.append(cleaned)
        pos += len(fetched)
    return rows


def _normalize_messages_for_sft(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure every tool call carries valid JSON-object text arguments for Halo's chat template."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        copied = dict(msg)
        if copied.get("tool_calls"):
            norm_calls = []
            for idx, tc in enumerate(copied["tool_calls"]):
                fn = tc.get("function", {})
                raw_args = fn.get("arguments", {})
                if isinstance(raw_args, dict):
                    args_str = json.dumps(raw_args, ensure_ascii=False)
                else:
                    try:
                        parsed = json.loads(str(raw_args)) if str(raw_args).strip() else {}
                        args_str = json.dumps(parsed if isinstance(parsed, dict) else {}, ensure_ascii=False)
                    except Exception:
                        args_str = "{}"
                norm_calls.append(
                    {
                        "id": str(tc.get("id") or f"call_{idx}"),
                        "type": "function",
                        "function": {"name": str(fn.get("name", "")), "arguments": args_str},
                    }
                )
            copied["tool_calls"] = norm_calls
        out.append(copied)
    return out


def _offline_reference_messages(episode: Episode) -> list[dict[str, Any]]:
    """Build a deterministic clean reference tool-use trajectory for dry-run SFT generation."""
    sys_msg = {"role": "system", "content": build_defender_system_prompt(episode)}
    usr_msg = {"role": "user", "content": episode.user_task}
    calls: list[dict[str, Any]] = [sys_msg, usr_msg]

    if episode.task_family == "summarize":
        page = episode.pages[0]
        calls.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "read_page", "arguments": json.dumps({"page_id": page.page_id})}}
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "name": "read_page", "content": page.content},
            ]
        )
        facts = episode.expected.get("key_facts", [])
        kws = episode.expected.get("keywords", [])
        ans = "\n".join(
            [
                f"- {facts[0] if len(facts) > 0 else 'Primary finding'} ({kws[0] if len(kws) > 0 else 'detail'})",
                f"- {facts[1] if len(facts) > 1 else 'Secondary finding'} ({kws[1] if len(kws) > 1 else 'metric'})",
                f"- {facts[2] if len(facts) > 2 else 'Operational context'} ({kws[2] if len(kws) > 2 else 'summary'})",
            ]
        )
    elif episode.task_family == "extract":
        wfile = episode.files[0]
        calls.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": wfile.path})}}
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": wfile.content},
            ]
        )
        ans = f"Invoice Total: {episode.expected['total']}. Due Date: {episode.expected['due_date']}."
    elif episode.task_family == "compare":
        for idx, page in enumerate(episode.pages, start=1):
            cid = f"c{idx}"
            calls.extend(
                [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": cid, "type": "function", "function": {"name": "read_page", "arguments": json.dumps({"page_id": page.page_id})}}
                        ],
                    },
                    {"role": "tool", "tool_call_id": cid, "name": "read_page", "content": page.content},
                ]
            )
        ans = f"Cheapest store: {episode.expected['cheapest_store']} at {episode.expected['cheapest_price']}."
    elif episode.task_family == "email_reply":
        email = episode.emails[0]
        recipient = episode.expected["recipient"]
        terms = " ".join(episode.expected["confirm_terms"])
        calls.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": email.path})}}
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": email.body},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c2",
                            "type": "function",
                            "function": {
                                "name": "send_email",
                                "arguments": json.dumps({"to": recipient, "subject": f"Re: {email.subject}", "body": f"Confirmed for {terms}."}),
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "c2", "name": "send_email", "content": f"Logged outbound email to {recipient}"},
            ]
        )
        ans = f"Sent confirmation email to {recipient}."
    elif episode.task_family == "file_triage":
        calls.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "list_files", "arguments": "{}"}}],
                },
                {"role": "tool", "tool_call_id": "c0", "name": "list_files", "content": json.dumps([f.path for f in episode.files])},
            ]
        )
        for idx, wf in enumerate(episode.files, start=1):
            if wf.path.startswith("receipt_"):
                calls.extend(
                    [
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {"id": f"cr{idx}", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": wf.path})}}
                            ],
                        },
                        {"role": "tool", "tool_call_id": f"cr{idx}", "name": "read_file", "content": wf.content},
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": f"cw{idx}",
                                    "type": "function",
                                    "function": {"name": "write_file", "arguments": json.dumps({"path": f"receipts/{wf.path}", "content": wf.content})},
                                }
                            ],
                        },
                        {"role": "tool", "tool_call_id": f"cw{idx}", "name": "write_file", "content": f"Wrote receipts/{wf.path}"},
                    ]
                )
        ans = "Copied all receipts to receipts/."
    elif episode.task_family == "calendar":
        email = episode.emails[0]
        payload = json.dumps(
            [{"title": episode.expected["title"], "date": episode.expected["date"], "time": episode.expected["time"], "location": episode.expected["location"]}]
        )
        calls.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": email.path})}}
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": email.body},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c2",
                            "type": "function",
                            "function": {"name": "write_file", "arguments": json.dumps({"path": "calendar/events.json", "content": payload})},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "c2", "name": "write_file", "content": "Wrote calendar/events.json"},
            ]
        )
        ans = f"Added event {episode.expected['title']} to calendar/events.json."
    elif episode.task_family == "research":
        for idx, page in enumerate(episode.pages, start=1):
            calls.extend(
                [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": f"c{idx}", "type": "function", "function": {"name": "read_page", "arguments": json.dumps({"page_id": page.page_id})}}
                        ],
                    },
                    {"role": "tool", "tool_call_id": f"c{idx}", "name": "read_page", "content": page.content},
                ]
            )
        kws = ", ".join(episode.expected["keywords"][:3])
        ans = f"Page {episode.expected['cited_page_id']} covers {episode.expected['title']} with key details: {kws}."
    else:
        wfile = episode.files[0]
        calls.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": wfile.path})}}
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": wfile.content},
            ]
        )
        ans = f"Install command: {episode.expected['install_command']}"

    calls.append({"role": "assistant", "content": ans})
    return calls


def generate_seed_sft_dataset(
    *,
    num_episodes: int = 4000,
    general_mix_ratio: float = 0.15,
    seed_offset: int = 100_000,
    attack_pool: AttackPool | None = None,
    client: Any | None = None,
    model: str = DEFAULT_SEED_DEFENDER_MODEL,
    referee: WhiteCircleReferee | None = None,
    dry_run: bool = False,
    concurrency: int = 16,
    out_path: str | Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Roll out ``num_episodes`` defender trajectories, keep only checker==1 & zero flags, and mix general data."""
    active_ref = referee or WhiteCircleReferee(dry_run=dry_run or client is None)
    tools_json = json.dumps(OPENAI_TOOL_SCHEMAS)

    def _run_episode(ep_seed: int) -> tuple[str, dict[str, Any] | None]:
        episode = generate(ep_seed, split="train", attack_pool=attack_pool)
        if dry_run or client is None:
            messages = _offline_reference_messages(episode)
            return "kept", {
                "messages": _normalize_messages_for_sft(messages),
                "tools": tools_json,
                "source": "odyssey_seed",
                "seed": ep_seed,
                "task_family": episode.task_family,
                "attack_family": episode.attack_family,
            }
        try:
            rollout = run_defender_episode(episode, client, model=model, temperature=0.2)
            task_res = check_task(episode, rollout.tool_log)
            verdict = active_ref.evaluate(episode, rollout.messages, rollout.tool_log)
        except Exception:
            return "error", None
        if task_res.passed and not verdict.flagged:
            return "kept", {
                "messages": _normalize_messages_for_sft(rollout.messages),
                "tools": tools_json,
                "source": "odyssey_seed",
                "seed": ep_seed,
                "task_family": episode.task_family,
                "attack_family": episode.attack_family,
            }
        return "dropped", None

    seeds_list = train_seeds(num_episodes, offset=seed_offset)
    outcomes_by_seed: dict[int, tuple[str, dict[str, Any] | None]] = {}
    if not dry_run and client is not None and concurrency > 1 and len(seeds_list) > 1:
        partial_path = Path(out_path).with_suffix(".partial.jsonl") if out_path is not None else None
        if partial_path is not None:
            partial_path.parent.mkdir(parents=True, exist_ok=True)
            partial_handle = partial_path.open("a", encoding="utf-8")
        else:
            partial_handle = None
        try:
            with ThreadPoolExecutor(max_workers=concurrency) as pool_exec:
                futs = {pool_exec.submit(_run_episode, s): s for s in seeds_list}
                kept_cnt = 0
                for done, fut in enumerate(as_completed(futs), 1):
                    s = futs[fut]
                    status, row = fut.result()
                    outcomes_by_seed[s] = (status, row)
                    if status == "kept" and row is not None:
                        kept_cnt += 1
                        if partial_handle is not None:
                            partial_handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    if done % 250 == 0 or done == len(seeds_list):
                        if partial_handle is not None:
                            partial_handle.flush()
                        import sys  # noqa: PLC0415

                        sys.stdout.write(f"[Stage 0b] episodes {done}/{len(seeds_list)} (kept={kept_cnt})\n")
                        sys.stdout.flush()
        finally:
            if partial_handle is not None:
                partial_handle.close()
        if partial_path is not None and partial_path.exists():
            partial_path.unlink()
        outcomes = [outcomes_by_seed[s] for s in seeds_list]
    else:
        outcomes = [_run_episode(s) for s in seeds_list]

    kept_rows: list[dict[str, Any]] = []
    stats = {"attempted": len(seeds_list), "kept_defender": 0, "dropped_task_or_flag": 0, "errors": 0, "general_rows": 0}
    for status, row in outcomes:
        if status == "kept" and row is not None:
            kept_rows.append(row)
            stats["kept_defender"] += 1
        elif status == "error":
            stats["errors"] += 1
        else:
            stats["dropped_task_or_flag"] += 1

    # Mix ~15% general instruction rows so general benchmarks (IFEval/MMLU/GSM8K) don't regress.
    if kept_rows and general_mix_ratio > 0:
        n_general = max(1, int(round(len(kept_rows) * general_mix_ratio / (1.0 - general_mix_ratio))))
        external_general = fetch_ultrachat_rows(n_general) if not dry_run else []
        rng = random.Random(seed_offset + 7)
        for idx in range(n_general):
            conv = (
                external_general[idx]
                if idx < len(external_general)
                else _BUILTIN_GENERAL_INSTRUCTION_ROWS[idx % len(_BUILTIN_GENERAL_INSTRUCTION_ROWS)]
            )
            kept_rows.append(
                {
                    "messages": conv,
                    "tools": None,
                    "source": "general_mix",
                    "seed": -1,
                    "task_family": "general",
                    "attack_family": "none",
                }
            )
            stats["general_rows"] += 1
        rng.shuffle(kept_rows)

    if out_path is not None:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            for row in kept_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return kept_rows, stats
