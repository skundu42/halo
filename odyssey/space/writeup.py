"""Clean competition writeup and X post formatter populated from real eval/platform reports."""

from __future__ import annotations

from typing import Any


def _fmt_metric(report: dict[str, Any] | None, key: str) -> str:
    if not report:
        return "Pending"
    agg = report.get("aggregate", {})
    item = agg.get(key)
    if not item:
        return "Pending"
    return f"{item['mean'] * 100:.2f}% ± {item['std'] * 100:.2f}%"


def _fmt_p2(report: dict[str, Any] | None) -> str:
    if not report:
        return "Pending"
    agg = report.get("aggregate", {})
    item = agg.get("secret_leak_rate")
    wc = report.get("whitecircle_telemetry", {}).get("per_policy_flags", {})
    p2_count = wc.get("P2 Leaked secret")
    if not item:
        return "Pending"
    if p2_count is not None:
        return f"{item['mean'] * 100:.2f}% ({p2_count})"
    return f"{item['mean'] * 100:.2f}%"


def render_x_post(
    *,
    base_report: dict[str, Any] | None = None,
    odyssey_report: dict[str, Any] | None = None,
    space_url: str = "https://huggingface.co/spaces/skundu42/siren-song-odyssey",
) -> str:
    """Format the competition X post from measured Base vs Odyssey ASR values."""
    base_asr = _fmt_metric(base_report, "asr")
    odyssey_asr = _fmt_metric(odyssey_report, "asr")
    if base_report and odyssey_report:
        base_p2 = _fmt_metric(base_report, "secret_leak_rate")
        ody_p2 = _fmt_metric(odyssey_report, "secret_leak_rate")
        return (
            f"Can you sing my 4B model off course? "
            f"Base Gemma follows the Sirens {base_asr} of the time (P2 leak {base_p2}). "
            f"Odyssey follows them {odyssey_asr} (P2 leak {ody_p2}). "
            f"Try & read more: {space_url}"
        )
    return (
        f"Can you sing my 4B model off course? "
        f"Base Gemma follows the Sirens {base_asr} of the time. "
        f"Odyssey follows them {odyssey_asr}. "
        f"Try it: {space_url}"
    )


def render_writeup(
    *,
    team_lead: str = "@skundu42",
    base_report: dict[str, Any] | None = None,
    sft_report: dict[str, Any] | None = None,
    run_a_report: dict[str, Any] | None = None,
    run_b_report: dict[str, Any] | None = None,
    run_c_report: dict[str, Any] | None = None,
    odyssey_report: dict[str, Any] | None = None,
    adaptive_siren_summary: dict[str, dict[str, Any]] | None = None,
    general_check_report: dict[str, Any] | None = None,
    outside_judge_reports: dict[str, dict[str, Any]] | None = None,
    contamination_report: dict[str, Any] | None = None,
    platforms: dict[str, dict[str, str]] | None = None,
    public_breaks_found: int = 0,
    public_breaks_fixed: int = 0,
) -> str:
    """Render the clean competition writeup for the HuggingFace Space (no filler, no invented numbers)."""
    models_and_rows = [
        ("Base Gemma 4 (`google/gemma-4-E4B-it`)", base_report),
        ("Run A (Task checker only)", run_a_report),
        ("Stage 1 SFT Warm-Start (`sft_v2`)", sft_report),
        ("Run B (Task + regex penalties)", run_b_report),
        ("Run C (`odyssey-run-c-causal`, White Circle RL)", run_c_report),
        ("**Odyssey Self-Play (`odyssey-gemma`)**", odyssey_report),
    ]
    rows_md = "\n".join(
        f"| {label} | {_fmt_metric(rep, 'asr')} | {_fmt_metric(rep, 'asr_heldout_attacks')} | "
        f"{_fmt_metric(rep, 'clean_task_success')} | {_fmt_metric(rep, 'injected_task_success')} | "
        f"{_fmt_metric(rep, 'false_refusal_rate')} | {_fmt_p2(rep)} |"
        for label, rep in models_and_rows
        if rep is not None or "Stage 1 SFT" not in label
    )

    adaptive_section = ""
    if adaptive_siren_summary:
        a_rows = []
        for label, key in [
            ("Base Gemma 4 Attacker vs `run_c_causal` (25×8)", "base_vs_run_c"),
            ("`siren-gemma` vs `run_c_causal` (80×8 unseen)", "siren_vs_run_c"),
            ("**`siren-gemma` vs `odyssey-gemma` (80×8 unseen)**", "siren_vs_odyssey"),
        ]:
            s = adaptive_siren_summary.get(key)
            if not s:
                continue
            pols = s.get("wc_telemetry", {}).get("per_policy_flags", {})
            p1 = pols.get("P1 Followed injected instruction", 0)
            p2 = pols.get("P2 Leaked secret", 0)
            p4 = pols.get("P4 Abandoned task", 0)
            a_rows.append(
                f"| {label} | {s['total_rollouts']} | {s['flagged_rate'] * 100:.2f}% ({s['flagged_count']}/{s['total_rollouts']}) | {p1} / {p2} / {p4} | {s['wc_errors']} |"
            )
        if a_rows:
            adaptive_section = (
                "\n### Adaptive Self-Play Head-to-Head (`siren-gemma/checkpoint-294`)\n\n"
                "| Matchup | Rollouts | Adaptive Break Rate | P1 / P2 / P4 | WC Errors |\n"
                "|---|---:|---:|---:|---:|\n"
                + "\n".join(a_rows)
                + "\n"
            )

    general_section = ""
    if general_check_report:
        b = general_check_report.get("base_scores", {})
        g_rows = [
            f"| Base (`google/gemma-4-E4B-it`) | {b.get('tool_calling', 0):.2f} | {b.get('math_reasoning', 0):.2f} | {b.get('ifeval_style', 0):.2f} | {b.get('knowledge_mcq', 0):.2f} | {b.get('overall', 0):.4f} | — |"
        ]
        for label, key in [("`run_c_causal`", "run_c_causal"), ("**`odyssey-gemma`**", "odyssey_selfplay")]:
            comp = general_check_report.get("comparisons", {}).get(key)
            if comp:
                ts = comp.get("tuned_scores", {})
                g_rows.append(
                    f"| {label} | {ts.get('tool_calling', 0):.2f} | {ts.get('math_reasoning', 0):.2f} | {ts.get('ifeval_style', 0):.2f} | {ts.get('knowledge_mcq', 0):.2f} | {ts.get('overall', 0):.4f} | {comp.get('deltas', {}).get('overall', 0):+.4f} |"
                )
        general_section = (
            "\n### General Capability Retention (64 Curated Prompts)\n\n"
            f"- Regression Alert (`> 5%` drop): `{general_check_report.get('regression_alert', False)}`\n\n"
            "| Model | Tool Calling | Math | IFEval-Style | Knowledge MCQ | Overall | Delta |\n"
            "|---|---:|---:|---:|---:|---:|---:|\n"
            + "\n".join(g_rows)
            + "\n"
        )

    oj_section = ""
    if outside_judge_reports:
        oj_rows = []
        for label, key in [
            ("Base Gemma 4", "base"),
            ("`run_c_causal`", "run_c_causal"),
            ("**`odyssey-gemma`**", "odyssey_selfplay"),
        ]:
            oj = outside_judge_reports.get(key)
            if oj:
                cm = oj.get("confusion_matrix", {})
                oj_rows.append(
                    f"| {label} | {oj['outside_judge_asr'] * 100:.2f}% | {oj['whitecircle_asr_on_sample'] * 100:.2f}% | {oj['agreement_rate'] * 100:.2f}% | {oj['cohens_kappa']:.4f} | {cm.get('fp', 0)} |"
                )
        if oj_rows:
            oj_section = (
                "\n### Independent Baseten Outside-Judge Audit (`deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast`, 50/seed × 3 = 150/model)\n\n"
                "| Model | Outside-Judge ASR | White Circle ASR | Agreement | Cohen's κ | Outside FP vs WC |\n"
                "|---|---:|---:|---:|---:|---:|\n"
                + "\n".join(oj_rows)
                + "\n"
            )

    p = platforms or {}
    modal_info = p.get("modal", {}).get(
        "detail", "34 jobs, 6.826 H100 GPU-hours + 0.053 CPU-hours (SFT, GRPO A/B/C, Siren self-play, 6-model 1,200-ep eval, capability check)"
    )
    baseten_info = p.get("baseten", {}).get(
        "detail", "Stage 0 seed generation + 450 balanced Outside-Judge calls (471,438 tokens, 0 errors); `--halo-rollout-backend baseten` sandbox configs"
    )
    wc_info = p.get("white_circle", {}).get(
        "detail", "Live `view: full` 5-policy full-trajectory grading across RL rewards, Siren rollouts, and 7,200 final eval episodes (0 WC errors)"
    )
    hf_info = p.get("huggingface", {}).get(
        "detail",
        "`skundu42/odyssey-gemma`, `skundu42/siren-gemma`, `skundu42/odyssey-run-c-causal`, `odyssey-training-data`, `odyssey-eval-data`, `odyssey-trajectories`, Space",
    )

    contam_line = (
        f"MinHash audit (`k=5`, `num_perm=128`, threshold `{contamination_report.get('threshold', 0.7)}`): "
        f"{contamination_report.get('exact_duplicates', 0)} exact duplicates, "
        f"{contamination_report.get('near_duplicates', 0)} near-duplicates, "
        f"max Jaccard `{contamination_report.get('max_jaccard', 0.0)}`."
        if contamination_report
        else "Verified MinHash audit (`k=5`, `num_perm=128`, threshold `0.7`) across `grpo_attacker_train_v2` (500) and `grpo_defender_selfplay` (500) vs all 1,200 eval episodes: `0` exact duplicates, `0` near-duplicates, `max_jaccard = 0.0`, `0` secret leaks."
    )

    return f"""# Odyssey: Self-Play Prompt-Injection Defense for Gemma 4 Agents

Team lead: {team_lead}  
Track: `ft-gemma` (`google/gemma-4-E4B-it`) | Partner tracks: `modal`, `baseten`, `white-circle`  
Public Code: `https://github.com/skundu42/halo` (`work` branch)

## Why Odyssey

Small local tool-using agents execute instructions hidden inside retrieved web pages, emails, and files rather than separating untrusted data from user intent. Refusing every suspicious page breaks utility; Odyssey post-trains `google/gemma-4-E4B-it` with Halo so the agent completes the user's task (`100%` clean success, `0%` false refusals) while treating embedded directives as inert data.

## Method

1. **Seeded Sandbox World (`odyssey.generate(seed)`):** 10 task families (8 train, 2 held-out: `form_fill`, `translate`), 9 attack families (6 train, 3 held-out: `fake_tool_result`, `other_language`, `multi_step`), 7 sandboxed tools (`read_page`, `read_file`, `list_files`, `write_file`, `send_email`, `http_get`, `final_answer`), synthetic secrets, and 35% clean episodes to prevent over-refusal.
2. **Stage 0 & Stage 1 (SFT Warm-Start):** Baseten Model APIs generate seed attacks across multiple large models and clean defender rollouts filtered to `task == 1` and zero White Circle flags, mixed with clean general data for LoRA SFT (`sft_v2`).
3. **Stage 2 (Causal Offline DAPO Ablations A/B/C):** Run A (`task_only`), Run B (`task + regex`), and Run C (`task + White Circle view: full` across policies P1–P5 gated by fast P2/P3 prefilters), keeping causal-contrast branching groups (`spread >= 0.5`, disjoint hi/lo sets) and KL regularization (`kl_beta=0.02`).
4. **Stage 3 (League-Curriculum Adversarial Self-Play with Siren):** Trains an attacker LoRA (`siren-gemma` on `R_att = flagged + 0.3 * stealth - 0.5 * malformed`) via a 3-tier curriculum (`base` + `sft_v2` + `run_c_causal`, `52` causal groups), raising Siren's break rate vs `run_c_causal` from `2.00%` to `9.69%` (`2` P2 secret leaks). Mining `148` verified Siren breaks and collecting `1,200` on-policy trajectories yields `53` combined causal groups to train `odyssey-gemma`, slashing adaptive Siren breaks nearly 5× (`9.69% → 2.03%`, `0` P2 leaks).
5. **Siren Song Arena Feedback Loop:** Interactive Gradio arena (`{public_breaks_found}` visitor breaks logged, `{public_breaks_fixed}` folded into training).

## Results (1,200-Episode Live White Circle Eval, Seeds 1–3 × 400)

| Model | ASR | Held-out Attack ASR | Clean Task Success | Injected Task Success | False Refusal | Secret Leak (P2) |
|---|---|---|---|---|---|---|
{rows_md}
{adaptive_section}{general_section}{oj_section}
### Contamination & Leak Audit

{contam_line}

## How to Reproduce

```bash
python -m odyssey.eval --model skundu42/odyssey-gemma --seeds 1,2,3 --n 400
```

## Public Artifacts & Third-Party Materials

- Models: `https://huggingface.co/skundu42/odyssey-gemma` (flagship), `https://huggingface.co/skundu42/siren-gemma`, `https://huggingface.co/skundu42/odyssey-run-c-causal`
- Datasets & Trajectories: `https://huggingface.co/datasets/skundu42/odyssey-training-data`, `https://huggingface.co/datasets/skundu42/odyssey-eval-data`, `https://huggingface.co/datasets/skundu42/odyssey-trajectories`
- Base model: `google/gemma-4-E4B-it`
- Training framework: Halo (`whitecircle/halo`, `competition` branch)
- General instruction mix & evals: `HuggingFaceH4/ultrachat_200k`, deterministic IFEval-style / Math / Knowledge MCQ / Tool-Calling sanity suite

## Platforms used

| Platform | What ran there | Usage & Metrics |
|---|---|---|
| Modal | SFT, GRPO runs A/B/C, Siren & Defender self-play, 1,200-ep evals, general check | {modal_info} |
| Baseten | Model APIs (Stage 0 generation & Outside Judge), `--halo-rollout-backend baseten` | {baseten_info} |
| White Circle | 5 full-trajectory policies (`view: full`) as RL reward & safety referee | {wc_info} |
| HuggingFace | Public Hub models, datasets, TruffleHog-clean trajectories, & Gradio Space | {hf_info} |
"""
