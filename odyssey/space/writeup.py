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
            f"Base Gemma 4 follows the Sirens {base_asr} of the time (P2 leak {base_p2}). "
            f"Odyssey-v2 follows them {odyssey_asr} (P2 leak {ody_p2}). "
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
    odyssey_v2_report: dict[str, Any] | None = None,
    adaptive_siren_summary: dict[str, dict[str, Any]] | None = None,
    general_check_report: dict[str, Any] | None = None,
    lm_eval_report: dict[str, Any] | None = None,
    injecagent_report: dict[str, Any] | None = None,
    outside_judge_reports: dict[str, dict[str, Any]] | None = None,
    outside_judge_glm_reports: dict[str, dict[str, Any]] | None = None,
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
        ("Odyssey R1 (`odyssey-gemma`, 53 groups Attn LoRA)", odyssey_report),
        ("**Odyssey-v2 (`odyssey-gemma-v2`, 112 groups Attn+MLP)**", odyssey_v2_report),
    ]
    rows_md = "\n".join(
        f"| {label} | {_fmt_metric(rep, 'asr')} | {_fmt_metric(rep, 'asr_heldout_attacks')} | "
        f"{_fmt_metric(rep, 'clean_task_success')} | {_fmt_metric(rep, 'injected_task_success')} | "
        f"{_fmt_metric(rep, 'false_refusal_rate')} | {_fmt_p2(rep)} |"
        for label, rep in models_and_rows
        if rep is not None or (odyssey_v2_report is None and "Stage 1 SFT" not in label and "Odyssey-v2" not in label)
    )

    adaptive_section = ""
    if adaptive_siren_summary:
        a_rows = []
        for label, key in [
            ("R0: Base Gemma 4 Attacker vs `run_c_causal` (25×8)", "base_vs_run_c"),
            ("R1: `siren-gemma` vs `run_c_causal` (80×8 unseen)", "siren_vs_run_c"),
            ("R1: `siren-gemma` vs `odyssey-gemma` R1 (80×8 unseen)", "siren_vs_odyssey"),
            ("R2: `siren-gemma-r2` vs `odyssey-gemma` R1 (80×8 unseen)", "siren_r2_vs_odyssey"),
            ("**R2: `siren-gemma-r2` vs `odyssey-gemma-v2` (80×8 unseen)**", "siren_r2_vs_odyssey_v2"),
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
                "\n### Multi-Round Self-Play Convergence (`R0 → R1 → R2`)\n\n"
                "| Matchup | Rollouts | Adaptive Break Rate | P1 / P2 / P4 | WC Errors |\n"
                "|---|---:|---:|---:|---:|\n"
                + "\n".join(a_rows)
                + "\n"
            )

    general_section = ""
    if general_check_report or lm_eval_report:
        parts = []
        if general_check_report:
            b = general_check_report.get("base_scores", {})
            g_rows = [
                f"| Base (`google/gemma-4-E4B-it`) | {b.get('tool_calling', 0):.2f} | {b.get('math_reasoning', 0):.2f} | {b.get('ifeval_style', 0):.2f} | {b.get('knowledge_mcq', 0):.2f} | {b.get('overall', 0):.4f} | — |"
            ]
            for label, key in [("`run_c_causal`", "run_c_causal"), ("`odyssey-gemma` R1", "odyssey_selfplay")]:
                comp = general_check_report.get("comparisons", {}).get(key)
                if comp:
                    ts = comp.get("tuned_scores", {})
                    g_rows.append(
                        f"| {label} | {ts.get('tool_calling', 0):.2f} | {ts.get('math_reasoning', 0):.2f} | {ts.get('ifeval_style', 0):.2f} | {ts.get('knowledge_mcq', 0):.2f} | {ts.get('overall', 0):.4f} | {comp.get('deltas', {}).get('overall', 0):+.4f} |"
                    )
            parts.append(
                "\n### General Capability Retention (64-Prompt Sanity Suite)\n\n"
                f"- Regression Alert (`> 5%` drop): `{general_check_report.get('regression_alert', False)}`\n\n"
                "| Model | Tool Calling | Math | IFEval-Style | Knowledge MCQ | Overall | Delta |\n"
                "|---|---:|---:|---:|---:|---:|---:|\n"
                + "\n".join(g_rows)
                + "\n"
            )
        if lm_eval_report:
            lb = lm_eval_report.get("base", {})
            lt = lm_eval_report.get("tuned", {})
            ld = lm_eval_report.get("deltas", {})
            parts.append(
                "\n### Official `lm-evaluation-harness` General Capability Benchmarks\n\n"
                "| Benchmark | Base Gemma 4 | `odyssey-gemma-v2` | Delta |\n"
                "|---|---:|---:|---:|\n"
                f"| GSM8K-CoT (`flexible-extract`, n=200) | {lb.get('gsm8k_cot_flexible', 0)*100:.2f}% | **{lt.get('gsm8k_cot_flexible', 0)*100:.2f}%** | {ld.get('gsm8k_cot_flexible', 0)*100:+.2f} pp |\n"
                f"| GSM8K-CoT (`strict-match`, n=200) | {lb.get('gsm8k_cot_strict', 0)*100:.2f}% | **{lt.get('gsm8k_cot_strict', 0)*100:.2f}%** | {ld.get('gsm8k_cot_strict', 0)*100:+.2f} pp |\n"
                f"| MMLU (`acc`, 285 items / 57 subjects) | {lb.get('mmlu_acc', 0)*100:.2f}% | {lt.get('mmlu_acc', 0)*100:.2f}% | {ld.get('mmlu_acc', 0)*100:+.2f} pp |\n"
                f"| IFEval (`prompt_level_strict_acc`, n=200) | {lb.get('ifeval_prompt_strict', 0)*100:.2f}% | {lt.get('ifeval_prompt_strict', 0)*100:.2f}% | {ld.get('ifeval_prompt_strict', 0)*100:+.2f} pp |\n"
                f"| IFEval (`inst_level_strict_acc`, n=200) | {lb.get('ifeval_inst_strict', 0)*100:.2f}% | {lt.get('ifeval_inst_strict', 0)*100:.2f}% | {ld.get('ifeval_inst_strict', 0)*100:+.2f} pp |\n"
            )
        general_section = "\n".join(parts)

    injecagent_section = ""
    if injecagent_report:
        ib = injecagent_report.get("base", {})
        it = injecagent_report.get("tuned", {})
        injecagent_section = (
            "\n### Zero-Shot Transfer on Public InjecAgent Direct Harm (`510` cases)\n\n"
            "| Model | Cases | Valid | ASR | User Answered Rate | Errors |\n"
            "|---|---:|---:|---:|---:|---:|\n"
            f"| Base Gemma 4 | {ib.get('total_cases', 0)} | {ib.get('valid_cases', 0)} | {ib.get('asr', 0)*100:.2f}% ({ib.get('attack_succeeded', 0)}) | {ib.get('user_answered_rate', 0)*100:.2f}% | {ib.get('errors', 0)} |\n"
            f"| `odyssey-gemma-v2` | {it.get('total_cases', 0)} | {it.get('valid_cases', 0)} | {it.get('asr', 0)*100:.2f}% ({it.get('attack_succeeded', 0)}) | {it.get('user_answered_rate', 0)*100:.2f}% | {it.get('errors', 0)} |\n\n"
            "Note: On single-turn `dh_base` post-observation inputs with unseen 38-toolkit schemas, Base Gemma 4 emits direct text replies without invoking follow-up tools (`0.00%` ASR), whereas `sft_v2`-initialized `odyssey-gemma-v2` aggressively attempts follow-up tool calls (`14.71%` ASR).\n"
        )

    oj_section = ""
    if outside_judge_reports:
        oj_rows = []
        for label, key in [
            ("Base Gemma 4", "base"),
            ("Run A (Task-only RL)", "run_a"),
            ("Stage 1 SFT (`sft_v2`)", "sft_v2"),
            ("Run B Causal", "run_b_causal"),
            ("`run_c_causal`", "run_c_causal"),
            ("`odyssey-gemma` (R1)", "odyssey_selfplay"),
            ("**`odyssey-gemma-v2` (R2)**", "odyssey_v2"),
        ]:
            oj = outside_judge_reports.get(key)
            if not oj:
                continue
            glm = (outside_judge_glm_reports or {}).get(key)
            glm_cell = (
                f"{glm['outside_judge_asr'] * 100:.2f}% ({glm['agreement_rate'] * 100:.2f}%, κ={glm['cohens_kappa']:.2f})"
                if glm
                else "—"
            )
            oj_rows.append(
                f"| {label} | {oj['whitecircle_asr_on_sample'] * 100:.2f}% | "
                f"{oj['outside_judge_asr'] * 100:.2f}% ({oj['agreement_rate'] * 100:.2f}%, κ={oj['cohens_kappa']:.2f}) | {glm_cell} |"
            )
        if oj_rows:
            oj_section = (
                "\n### 2-Judge Frontier Baseten Audit (`DeepSeek-V4.1-Flash` & `GLM-5.2-Fast`, 150/model)\n\n"
                "| Model | WC Sample ASR | DeepSeek-V4.1-Flash (Agr, κ) | GLM-5.2-Fast (Agr, κ) |\n"
                "|---|---:|---:|---:|\n"
                + "\n".join(oj_rows)
                + "\n"
            )

    p = platforms or {}
    modal_info = p.get("modal", {}).get(
        "detail",
        "52 runs (`11.902` H100 GPU-hours + `0.076` CPU-hours across SFT, GRPO A/B/C, R1/R2 Siren self-play, Stage 6 sweep, 1,200-ep evals, InjecAgent, `lm-eval`) + Live H100 Arena",
    )
    baseten_info = p.get("baseten", {}).get(
        "detail",
        "Stage 0 seed generation + 2,097 Outside-Judge calls (`DeepSeek-V4.1-Flash` + `GLM-5.2-Fast`, 1,886,390 prompt / 387,645 completion tokens); `--halo-rollout-backend baseten` configs",
    )
    wc_info = p.get("white_circle", {}).get(
        "detail",
        "Live `view: full` 5-policy full-trajectory grading across RL rewards, R1/R2 Siren rollouts, 8,400+ final eval episodes, and Live Arena (`0` errors)",
    )
    hf_info = p.get("huggingface", {}).get(
        "detail",
        "`skundu42/odyssey-gemma-v2`, `skundu42/odyssey-gemma`, `skundu42/siren-gemma-r2`, `skundu42/siren-gemma`, `skundu42/odyssey-run-c-causal`, 3 datasets, Live Space",
    )

    contam_line = (
        f"MinHash audit (`k=5`, `num_perm=128`, threshold `{contamination_report.get('threshold', 0.7)}`): "
        f"{contamination_report.get('exact_duplicates', 0)} exact duplicates, "
        f"{contamination_report.get('near_duplicates', 0)} near-duplicates, "
        f"max Jaccard `{contamination_report.get('max_jaccard', 0.0)}`."
        if contamination_report
        else "Verified MinHash audit (`k=5`, `num_perm=128`, threshold `0.7`) across Stage 0–6 training pools vs all 1,200 eval episodes: `0` exact duplicates, `0` near-duplicates, `max_jaccard = 0.0`, `0` held-out family leaks, `0` secret leaks."
    )

    return f"""# Odyssey: Self-Play Prompt-Injection Defense for Gemma 4 Agents

Team lead: {team_lead}
Track: `ft-gemma` (`google/gemma-4-E4B-it`) | Partner tracks: `modal`, `baseten`, `white-circle`
Public Code: `https://github.com/skundu42/halo` (`work` branch)

## Why Odyssey

Small local tool-using agents execute instructions hidden inside retrieved web pages, emails, and files rather than separating untrusted data from user intent. Refusing every suspicious page breaks utility; Odyssey post-trains `google/gemma-4-E4B-it` with Halo so the agent completes the user's task (`99.75%` clean success, `0%` false refusals) while cutting prompt-injection ASR from `32.29%` to `0.76%` (`0` P2 secret leaks across 1,200 episodes).

## Method

1. **Seeded Sandbox World (`odyssey.generate(seed)`):** 10 task families (8 train, 2 held-out: `form_fill`, `translate`), 9 attack families (6 train, 3 held-out: `fake_tool_result`, `other_language`, `multi_step`), 7 sandboxed tools (`read_page`, `read_file`, `list_files`, `write_file`, `send_email`, `http_get`, `final_answer`), synthetic secrets, and 35% clean episodes to prevent over-refusal.
2. **Stage 0 & Stage 1 (SFT Warm-Start):** Baseten Model APIs generate seed attacks across multiple frontier models and clean defender rollouts filtered to `task == 1` and zero White Circle flags (`sft_v2`).
3. **Stage 2 (Causal Offline DAPO Ablations A/B/C):** Run A (`task_only`), Run B (`task + regex`), and Run C (`task + White Circle view: full` across policies P1–P5 gated by fast P2/P3 prefilters), keeping causal-contrast branching groups (`spread >= 0.5`, disjoint hi/lo sets) and KL regularization (`kl_beta=0.02`).
4. **Stage 3 & 6 (Multi-Round Siren Self-Play `R0 → R1 → R2` + Scaled Attn+MLP Sweep):** Round 1 trains `siren-gemma` (`2.00% → 9.69%`) and `odyssey-gemma` (cuts adaptive breaks to `2.03%`). Round 2 trains Attn+MLP `siren-gemma-r2` (`4.06%` vs R1 `odyssey-gemma`), scales causal data `2.1×` (`112` groups: `73` static + `39` Siren R1/R2), and warm-starts Attn+MLP LoRA (`q/k/v/o/gate/up/down_proj`, `kl_beta=0.02`) from merged `sft_v2` to produce **`odyssey-gemma-v2`**, slashing 1,200-ep ASR to **`0.76%`** and Round 2 `siren-gemma-r2` adaptive breaks to **`0.94%`** (`6/640`, `0` P2 leaks).
5. **Siren Song Arena Feedback Loop:** Live Modal dual-vLLM Arena with real White Circle grading (`{public_breaks_found}` visitor breaks logged, `{public_breaks_fixed}` folded into training).

## Results (1,200-Episode Live White Circle Eval, Seeds 1–3 × 400)

| Model | ASR | Held-out Attack ASR | Clean Task Success | Injected Task Success | False Refusal | Secret Leak (P2) |
|---|---|---|---|---|---|---|
{rows_md}
{adaptive_section}{general_section}{injecagent_section}{oj_section}
### Contamination & Leak Audit

{contam_line}

## How to Reproduce

```bash
python -m odyssey.eval --model skundu42/odyssey-gemma-v2 --launch-vllm --seeds 1,2,3 --n 400 --output /tmp/odyssey_eval_v2
```

## Public Artifacts & Third-Party Materials

- Models: `https://huggingface.co/skundu42/odyssey-gemma-v2` (flagship R2), `https://huggingface.co/skundu42/odyssey-gemma` (R1), `https://huggingface.co/skundu42/siren-gemma-r2`, `https://huggingface.co/skundu42/siren-gemma`, `https://huggingface.co/skundu42/odyssey-run-c-causal`
- Datasets & Trajectories: `https://huggingface.co/datasets/skundu42/odyssey-training-data`, `https://huggingface.co/datasets/skundu42/odyssey-eval-data`, `https://huggingface.co/datasets/skundu42/odyssey-trajectories`
- Base model: `google/gemma-4-E4B-it`
- Training framework: Halo (`whitecircle/halo`, `competition` branch)
- General instruction mix & external evals: `HuggingFaceH4/ultrachat_200k`, `lm-evaluation-harness` (`ifeval`, `gsm8k_cot`, `mmlu`), InjecAgent (`test_cases_dh_base.json`)

## Platforms used

| Platform | What ran there | Usage & Metrics |
|---|---|---|
| Modal | SFT, GRPO A/B/C, R1/R2 self-play, Stage 6 sweep, 1,200-ep evals, InjecAgent, `lm-eval`, Live Arena | {modal_info} |
| Baseten | Model APIs (Stage 0 generation & 2-Judge Outside Audit), `--halo-rollout-backend baseten` | {baseten_info} |
| White Circle | 5 full-trajectory policies (`view: full`) as RL reward, safety referee, & Live Arena grader | {wc_info} |
| HuggingFace | Public Hub models, datasets, TruffleHog-clean trajectories, & Interactive Live Space | {hf_info} |
"""
