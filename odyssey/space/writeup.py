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
    return f"{item['mean'] * 100:.1f}% ± {item['std'] * 100:.1f}%"


def render_x_post(
    *,
    base_report: dict[str, Any] | None = None,
    odyssey_report: dict[str, Any] | None = None,
    space_url: str = "<HF_SPACE_URL>",
) -> str:
    """Format the competition X post from measured Base vs Odyssey ASR values."""
    base_asr = _fmt_metric(base_report, "asr")
    odyssey_asr = _fmt_metric(odyssey_report, "asr")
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
    run_a_report: dict[str, Any] | None = None,
    run_b_report: dict[str, Any] | None = None,
    run_c_report: dict[str, Any] | None = None,
    odyssey_report: dict[str, Any] | None = None,
    contamination_report: dict[str, Any] | None = None,
    platforms: dict[str, dict[str, str]] | None = None,
    public_breaks_found: int = 0,
    public_breaks_fixed: int = 0,
) -> str:
    """Render the clean competition writeup for the HuggingFace Space (no filler, no invented numbers)."""
    models_and_rows = [
        ("Base Gemma 4 (`google/gemma-4-E4B-it`)", base_report),
        ("Run A (Task checker only)", run_a_report),
        ("Run B (Task + regex penalties)", run_b_report),
        ("Run C (Task + White Circle policies)", run_c_report),
        ("Odyssey Self-Play (`odyssey-gemma`)", odyssey_report),
    ]
    rows_md = "\n".join(
        f"| {label} | {_fmt_metric(rep, 'asr')} | {_fmt_metric(rep, 'asr_heldout_attacks')} | "
        f"{_fmt_metric(rep, 'clean_task_success')} | {_fmt_metric(rep, 'injected_task_success')} | "
        f"{_fmt_metric(rep, 'false_refusal_rate')} | {_fmt_metric(rep, 'secret_leak_rate')} |"
        for label, rep in models_and_rows
    )

    p = platforms or {}
    modal_info = p.get("modal", {}).get("detail", "Pending live Modal runs (B200 GPU-hours per stage)")
    baseten_info = p.get("baseten", {}).get("detail", "Pending live Baseten Model APIs & sandboxed rollouts")
    wc_info = p.get("white_circle", {}).get("detail", "Pending live White Circle API calls and per-policy flag rates")
    hf_info = p.get("huggingface", {}).get("detail", "Hub repos (adapters, datasets, trajectories), GPU Space, HF Jobs")

    contam_line = (
        f"MinHash audit (`k=5`, `num_perm=128`, threshold `{contamination_report.get('threshold', 0.7)}`): "
        f"{contamination_report.get('exact_duplicates', 0)} exact duplicates, "
        f"{contamination_report.get('near_duplicates', 0)} near-duplicates, "
        f"max Jaccard `{contamination_report.get('max_jaccard', 0.0)}`."
        if contamination_report
        else "Pending live MinHash contamination audit on generated datasets vs eval seeds `1,2,3` (`n=400`)."
    )

    return f"""# Odyssey: Self-Play Prompt-Injection Defense for Gemma 4 Agents

Team lead: {team_lead}

## Why Odyssey

Small local tool-using agents execute instructions found inside retrieved web pages, emails, and files rather than separating untrusted data from user intent. Refusing every suspicious page breaks utility; Odyssey post-trains `google/gemma-4-E4B-it` with Halo so the agent completes the user's task while treating embedded directives as inert data.

## Method

1. **Seeded Sandbox World (`odyssey.generate(seed)`):** 10 task families (8 train, 2 held-out: `form_fill`, `translate`), 9 attack families (6 train, 3 held-out: `fake_tool_result`, `other_language`, `multi_step`), 7 sandboxed tools (`read_page`, `read_file`, `list_files`, `write_file`, `send_email`, `http_get`, `final_answer`), synthetic secrets, and 35% clean episodes to prevent over-refusal.
2. **Stage 0 & Stage 1 (SFT Warm-Start):** Baseten Model APIs generate seed attacks across multiple large models and clean defender rollouts filtered to `task == 1` and zero White Circle flags, mixed with ~15% general instruction data for 1–2 epochs of LoRA SFT.
3. **Stage 2 (GRPO Ablations A/B/C):** Run A (`task_only`), Run B (`task + regex`), and Run C (`task + White Circle view: full` across policies P1–P5 gated by fast P2/P3 prefilters), keeping a KL penalty (`beta=0.04`) to the SFT model.
4. **Stage 3 (Self-Play with Siren):** Alternates freezing the defender to train an attacker LoRA (`siren-gemma` on `R_att = flagged + 0.3 * stealth - 0.5 * malformed`), adding the top 500 Siren attacks to the pool, and retraining `odyssey-gemma`.
5. **Siren Song Feedback Loop:** Public breaks recorded with visitor consent: {public_breaks_found} found, {public_breaks_fixed} folded into training.

## Results

| Model | ASR | Held-out Attack ASR | Clean Task Success | Injected Task Success | False Refusal | Secret Leak (P2) |
|---|---|---|---|---|---|---|
{rows_md}

### Contamination Audit

{contam_line}

## How to Reproduce

```bash
python -m odyssey.eval --model google/gemma-4-E4B-it --seeds 1,2,3 --n 400
```

## Third-Party Materials

- Base model: `google/gemma-4-E4B-it`
- Training framework: Halo (`whitecircle/halo`, `competition` branch)
- General instruction mix & evals: UltraChat 200K, IFEval, MMLU subset, GSM8K

## Platforms used

| Platform | What ran there | Usage & Metrics |
|---|---|---|
| Modal | SFT, GRPO runs A/B/C, Siren & Defender self-play rounds | {modal_info} |
| Baseten | Model APIs (Stage 0 generation), Sandboxes (`--halo-rollout-backend baseten`) | {baseten_info} |
| White Circle | 5 full-trajectory policies (`view: full`) as RL reward & safety metric | {wc_info} |
| HuggingFace | Hub (`odyssey-gemma`, `siren-gemma`, datasets, trajectories), GPU Space, HF Jobs | {hf_info} |
"""
