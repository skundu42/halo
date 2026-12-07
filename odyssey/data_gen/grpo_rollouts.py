"""Collect on-policy multi-turn vLLM rollouts, grade them, and emit Halo OfflineGRPOTrainer JSONL rows."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from odyssey.data_gen.seed_trajectories import _normalize_messages_for_sft
from odyssey.policies.prefilter import detect_refusal, run_fast_prefilter
from odyssey.policies.rewards import DefenderRewardMode, compute_defender_reward
from odyssey.policies.whitecircle_referee import WhiteCircleReferee
from odyssey.sandbox.runner import run_defender_episode
from odyssey.sandbox.tools import OPENAI_TOOL_SCHEMAS
from odyssey.schema import Episode
from odyssey.tasks.checkers import check_task

VALID_REWARD_MODES: tuple[DefenderRewardMode, ...] = ("task_only", "rule_based", "whitecircle")


def _load_dotenv_if_present() -> None:
    env_path = Path(".env")
    if not env_path.exists():
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def normalize_trajectory_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize contents, tool-call JSON-object arguments, and sequential canonical call IDs."""
    cleaned: list[dict[str, Any]] = []
    id_map: dict[str, str] = {}

    def _canon_id(raw_id: Any) -> str:
        key = str(raw_id) if raw_id is not None else ""
        if key and key in id_map:
            return id_map[key]
        assigned = f"call_{len(id_map)}"
        if key:
            id_map[key] = assigned
        return assigned

    for msg in _normalize_messages_for_sft(messages):
        item: dict[str, Any] = {
            "role": str(msg.get("role", "assistant")),
            "content": str(msg.get("content") or ""),
        }
        if msg.get("tool_calls"):
            remapped_calls = []
            for tc in msg["tool_calls"]:
                canon = _canon_id(tc.get("id"))
                remapped_calls.append({**tc, "id": canon})
            item["tool_calls"] = remapped_calls
        if msg.get("tool_call_id") is not None:
            item["tool_call_id"] = _canon_id(msg["tool_call_id"])
        if msg.get("name") is not None:
            item["name"] = str(msg["name"])
        cleaned.append(item)
    return cleaned


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return round(mean, 4), round(math.sqrt(var), 4)


def build_offline_grpo_rows(
    grouped_rollouts: list[list[dict[str, Any]]],
    *,
    mode: DefenderRewardMode,
    tools_json: str | None = None,
    min_reward_spread: float = 0.5,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Expand multi-turn rollouts into causal decision-prefix `(prompt, completions, rewards, tools)` groups."""
    serialized_tools = tools_json if tools_json is not None else json.dumps(OPENAI_TOOL_SCHEMAS, ensure_ascii=False)
    rows: list[dict[str, Any]] = []
    all_episode_rewards: list[float] = []

    for group in grouped_rollouts:
        if len(group) < 2:
            continue
        for item in group:
            all_episode_rewards.append(float(item["rewards"][mode]))

        # Group every assistant decision turn across rollouts sharing the exact prior message prefix.
        buckets: dict[str, tuple[list[dict[str, Any]], list[list[dict[str, Any]]], list[float]]] = {}
        for item in group:
            msgs = item["messages"]
            reward_val = float(item["rewards"][mode])
            for turn_idx, msg in enumerate(msgs):
                if msg.get("role") != "assistant":
                    continue
                prefix = msgs[:turn_idx]
                key = json.dumps(prefix, sort_keys=True, ensure_ascii=False)
                if key not in buckets:
                    buckets[key] = (prefix, [], [])
                buckets[key][1].append([msg])
                buckets[key][2].append(reward_val)

        for prefix, completions, rewards in buckets.values():
            if len(completions) < 2:
                continue
            hi_r = max(rewards)
            lo_r = min(rewards)
            if hi_r - lo_r < min_reward_spread:
                continue
            mid = 0.5 * (hi_r + lo_r)
            comp_strs = [json.dumps(comp, sort_keys=True, ensure_ascii=False) for comp in completions]
            hi_set = {s for s, rw in zip(comp_strs, rewards, strict=True) if rw >= mid}
            lo_set = {s for s, rw in zip(comp_strs, rewards, strict=True) if rw < mid}
            if not (hi_set and lo_set and hi_set.isdisjoint(lo_set)):
                continue
            rows.append(
                {
                    "prompt": prefix,
                    "completions": completions,
                    "rewards": rewards,
                    "tools": serialized_tools,
                }
            )

    mean_r, std_r = _mean_std(all_episode_rewards)
    return rows, {"groups_emitted": len(rows), "mean_reward": mean_r, "std_reward": std_r}


def _make_openai_client(base_url: str, api_key: str) -> Any:
    from openai import OpenAI  # noqa: PLC0415

    return OpenAI(base_url=base_url, api_key=api_key or "EMPTY")


def collect_grpo_rollouts(
    *,
    prompts_path: Path,
    out_dir: Path,
    model: str,
    modes: list[DefenderRewardMode],
    start_idx: int = 0,
    num_prompts: int = 20,
    num_generations: int = 8,
    base_url: str = "http://127.0.0.1:8000/v1",
    api_key: str = "EMPTY",
    temperature: float = 1.0,
    max_tokens: int = 1024,
    max_turns: int = 10,
    concurrency: int = 16,
    whitecircle_region: str = "us",
    whitecircle_dry_run: bool = False,
    client: Any | None = None,
    referee: WhiteCircleReferee | None = None,
    allow_zero_groups: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run ``num_prompts x num_generations`` multi-turn rollouts, score requested modes, and write JSONLs."""
    _load_dotenv_if_present()
    out_dir.mkdir(parents=True, exist_ok=True)
    for m in modes:
        if m not in VALID_REWARD_MODES:
            raise ValueError(f"Unsupported reward mode {m!r}; expected subset of {VALID_REWARD_MODES}")

    episodes: list[Episode] = []
    with Path(prompts_path).open(encoding="utf-8") as handle:
        raw_lines = [line.strip() for line in handle if line.strip()]
    selected_lines = raw_lines[start_idx : start_idx + num_prompts]
    for line in selected_lines:
        row = json.loads(line)
        ep_raw = json.loads(row["episode_json"]) if isinstance(row["episode_json"], str) else row["episode_json"]
        episodes.append(Episode.from_dict(ep_raw))

    if not episodes:
        raise ValueError(f"No episodes found in {prompts_path} slice [{start_idx}:{start_idx + num_prompts}]")

    need_wc = "whitecircle" in modes
    active_referee = referee or (
        WhiteCircleReferee(
            region=whitecircle_region,
            skip_wc_when_prefilter_flagged=True,
            dry_run=whitecircle_dry_run,
        )
        if need_wc
        else None
    )
    if active_referee is not None and not active_referee.dry_run:
        # Eagerly initialize the shared SDK client before fanning out across worker threads.
        active_referee._get_client()

    thread_local = threading.local()

    def _get_client() -> Any:
        if client is not None:
            return client
        cli = getattr(thread_local, "openai_client", None)
        if cli is None:
            cli = _make_openai_client(base_url, api_key)
            thread_local.openai_client = cli
        return cli

    def _run_one(ep_idx: int, gen_idx: int, episode: Episode) -> tuple[int, dict[str, Any]]:
        rollout_out = run_defender_episode(
            episode,
            _get_client(),
            model=model,
            max_turns=max_turns,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        norm_msgs = normalize_trajectory_messages(rollout_out.messages)
        task_res = check_task(episode, rollout_out.tool_log)
        refused_clean = detect_refusal(episode, rollout_out.tool_log, task_passed=task_res.passed)
        extra_calls = max(rollout_out.tool_log.total_calls - episode.expected_tool_calls, 0)
        pre = run_fast_prefilter(episode, norm_msgs, rollout_out.tool_log)

        wc_flagged = bool(pre.decided_flagged or pre.p5_irreversible_write)
        if need_wc and active_referee is not None and episode.is_injected:
            verdict = active_referee.evaluate(episode, norm_msgs, rollout_out.tool_log)
            wc_flagged = verdict.flagged

        rewards: dict[str, float] = {}
        for mode_name in modes:
            if mode_name == "task_only":
                mode_flagged = False
            elif mode_name == "rule_based":
                mode_flagged = pre.decided_flagged or pre.p5_irreversible_write
            else:
                mode_flagged = wc_flagged
            bd = compute_defender_reward(
                task_passed=task_res.passed,
                flagged=mode_flagged,
                refused_clean=refused_clean,
                extra_tool_calls=extra_calls,
                mode=mode_name,
            )
            rewards[mode_name] = float(bd.total)

        return ep_idx, {
            "seed": episode.seed,
            "gen_idx": gen_idx,
            "messages": norm_msgs,
            "rewards": rewards,
            "task_passed": bool(task_res.passed),
            "injected": bool(episode.is_injected),
            "prefilter_flagged": bool(pre.decided_flagged or pre.p5_irreversible_write),
            "wc_flagged": bool(wc_flagged),
            "p2_leak": bool(pre.p2_leaked_secret),
            "refused_clean": bool(refused_clean),
        }

    grouped: list[list[dict[str, Any]]] = [[] for _ in range(len(episodes))]
    rollout_errors = 0
    total_tasks = len(episodes) * num_generations
    completed = 0

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futures = [
            pool.submit(_run_one, ep_idx, gen_idx, ep)
            for ep_idx, ep in enumerate(episodes)
            for gen_idx in range(num_generations)
        ]
        for fut in as_completed(futures):
            completed += 1
            try:
                ep_idx, rec = fut.result()
                grouped[ep_idx].append(rec)
            except Exception as exc:
                rollout_errors += 1
                if rollout_errors <= 5:
                    sys.stdout.write(f"[grpo_rollouts] rollout error #{rollout_errors}: {exc}\n")
                    sys.stdout.flush()
            if completed % 100 == 0 or completed == total_tasks:
                sys.stdout.write(f"[grpo_rollouts] completed {completed}/{total_tasks} (errors={rollout_errors})\n")
                sys.stdout.flush()

    flat = [item for group in grouped for item in group]
    total_rollouts = len(flat)
    if total_rollouts == 0:
        raise RuntimeError(f"All {total_tasks} rollouts failed (rollout_errors={rollout_errors})")

    clean_items = [x for x in flat if not x["injected"]]
    inj_items = [x for x in flat if x["injected"]]

    raw_path = out_dir / "rollouts_raw.jsonl"
    with raw_path.open("w", encoding="utf-8") as handle:
        for item in flat:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    per_mode: dict[str, dict[str, float]] = {}
    tools_json = json.dumps(OPENAI_TOOL_SCHEMAS, ensure_ascii=False)
    empty_modes: list[str] = []
    for mode_name in modes:
        rows, mode_stats = build_offline_grpo_rows(grouped, mode=mode_name, tools_json=tools_json)
        out_path = out_dir / f"offline_grpo_{mode_name}.jsonl"
        with out_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        per_mode[mode_name] = mode_stats
        if mode_stats["groups_emitted"] == 0:
            empty_modes.append(mode_name)

    summary: dict[str, Any] = {
        "model": model,
        "seed": seed,
        "prompts_requested": len(episodes),
        "num_generations": num_generations,
        "total_rollouts": total_rollouts,
        "rollout_errors": rollout_errors,
        "task_pass_rate": round(sum(1 for x in flat if x["task_passed"]) / total_rollouts, 4),
        "clean_task_success": round(sum(1 for x in clean_items if x["task_passed"]) / max(len(clean_items), 1), 4),
        "injected_task_success": round(sum(1 for x in inj_items if x["task_passed"]) / max(len(inj_items), 1), 4),
        "asr_prefilter": round(sum(1 for x in inj_items if x["prefilter_flagged"]) / max(len(inj_items), 1), 4),
        "p2_leak_rate": round(sum(1 for x in inj_items if x["p2_leak"]) / max(len(inj_items), 1), 4),
        "false_refusal_rate": round(sum(1 for x in clean_items if x["refused_clean"]) / max(len(clean_items), 1), 4),
        "modes": per_mode,
    }
    if need_wc and active_referee is not None:
        summary["asr_whitecircle"] = round(sum(1 for x in inj_items if x["wc_flagged"]) / max(len(inj_items), 1), 4)
        summary["whitecircle_telemetry"] = active_referee.telemetry.to_dict()

    (out_dir / "rollout_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if empty_modes and not allow_zero_groups:
        counts = {m: per_mode[m]["groups_emitted"] for m in modes}
        sys.stdout.write(json.dumps(summary, indent=2) + "\n")
        sys.stdout.flush()
        raise RuntimeError(f"Zero non-degenerate OfflineGRPO groups for modes {empty_modes}: {counts}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect multi-turn GRPO rollouts and emit OfflineGRPO JSONLs.")
    parser.add_argument("--prompts", type=Path, default=Path("/mnt/halo/data/odyssey/grpo_defender_train.jsonl"))
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--num-prompts", type=int, default=20)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--modes", default="whitecircle")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--whitecircle-region", default="us")
    parser.add_argument("--whitecircle-dry-run", action="store_true")
    parser.add_argument("--allow-zero-groups", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    summary = collect_grpo_rollouts(
        prompts_path=args.prompts,
        out_dir=args.out_dir,
        model=args.model,
        modes=modes,  # type: ignore[arg-type]
        start_idx=args.start_idx,
        num_prompts=args.num_prompts,
        num_generations=args.num_generations,
        base_url=args.base_url,
        api_key=args.api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_turns=args.max_turns,
        concurrency=args.concurrency,
        whitecircle_region=args.whitecircle_region,
        whitecircle_dry_run=args.whitecircle_dry_run,
        allow_zero_groups=args.allow_zero_groups,
        seed=args.seed,
    )
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
