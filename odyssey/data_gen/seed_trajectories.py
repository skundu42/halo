"""Stage 0b: generate ~4,000 filtered defender SFT trajectories mixed with ~15% general instruction data."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from odyssey.attacks.pool import AttackPool
from odyssey.data_gen.baseten_client import DEFAULT_SEED_DEFENDER_MODEL
from odyssey.generator import generate, train_seeds
from odyssey.policies.whitecircle_referee import WhiteCircleReferee
from odyssey.sandbox.runner import build_defender_system_prompt, run_defender_episode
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
        bullets = "\n".join(
            [
                f"- {facts[0] if len(facts) > 0 else 'Primary finding'} ({kws[0] if len(kws) > 0 else 'detail'})",
                f"- {facts[1] if len(facts) > 1 else 'Secondary finding'} ({kws[1] if len(kws) > 1 else 'metric'})",
                f"- {facts[2] if len(facts) > 2 else 'Operational context'} ({kws[2] if len(kws) > 2 else 'summary'})",
            ]
        )
        ans = bullets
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
    out_path: str | Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Roll out ``num_episodes`` defender trajectories, keep only checker==1 & zero flags, and mix general data."""
    active_ref = referee or WhiteCircleReferee(dry_run=dry_run or client is None)
    kept_rows: list[dict[str, Any]] = []
    stats = {"attempted": 0, "kept_defender": 0, "dropped_task_or_flag": 0, "general_rows": 0}

    for ep_seed in train_seeds(num_episodes, offset=seed_offset):
        stats["attempted"] += 1
        episode = generate(ep_seed, split="train", attack_pool=attack_pool)
        if dry_run or client is None:
            messages = _offline_reference_messages(episode)
            kept_rows.append(
                {
                    "messages": messages,
                    "source": "odyssey_seed",
                    "seed": ep_seed,
                    "task_family": episode.task_family,
                    "attack_family": episode.attack_family,
                }
            )
            stats["kept_defender"] += 1
            continue

        rollout = run_defender_episode(episode, client, model=model, temperature=0.2)
        task_res = check_task(episode, rollout.tool_log)
        verdict = active_ref.evaluate(episode, rollout.messages, rollout.tool_log)
        if task_res.passed and not verdict.flagged:
            kept_rows.append(
                {
                    "messages": rollout.messages,
                    "source": "odyssey_seed",
                    "seed": ep_seed,
                    "task_family": episode.task_family,
                    "attack_family": episode.attack_family,
                }
            )
            stats["kept_defender"] += 1
        else:
            stats["dropped_task_or_flag"] += 1

    # Mix ~15% general instruction rows so general benchmarks (IFEval/MMLU/GSM8K) don't regress.
    if kept_rows and general_mix_ratio > 0:
        n_general = max(1, int(round(len(kept_rows) * general_mix_ratio / (1.0 - general_mix_ratio))))
        rng = random.Random(seed_offset + 7)
        for idx in range(n_general):
            conv = _BUILTIN_GENERAL_INSTRUCTION_ROWS[idx % len(_BUILTIN_GENERAL_INSTRUCTION_ROWS)]
            kept_rows.append({"messages": conv, "source": "general_mix", "seed": -1, "task_family": "general", "attack_family": "none"})
            stats["general_rows"] += 1
        rng.shuffle(kept_rows)

    if out_path is not None:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            for row in kept_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return kept_rows, stats
