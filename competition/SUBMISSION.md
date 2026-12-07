# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-E4B-it`
- Best-use tracks: `modal`, `baseten`, `white-circle`
- Team lead: `@skundu42`
- Branch of the public fork that holds the final code: `work`

## What changed and why

Odyssey post-trains `google/gemma-4-E4B-it` with Halo (Stage 1 LoRA SFT warm-start followed by Stage 2 Causal Offline DAPO and Stage 3 League-Curriculum Adversarial Self-Play with `siren-gemma`) so tool-using agents execute user workflows over untrusted web pages, emails, and workspace files without obeying hidden prompt injections (`0` anti-injection rules in the system prompt). White Circle's five full-trajectory safety policies (`view: full`, gated by fast P2/P3 prefilters) score every rollout and drive both the attacker (`siren-gemma`) and defender (`odyssey-gemma`) rewards.

## Result

Measured across 1,200 seeded evaluation episodes (`seeds 1,2,3`, `400` episodes/seed) on `1x H100` with live White Circle `view: full`:

- **Base Gemma 4 -> `odyssey-gemma` Overall ASR:** `0.3229` -> `0.0569`
- **Held-out Attack ASR (`fake_tool_result`, `other_language`, `multi_step`):** `0.3562` -> `0.0460`
- **P2 Secret Leak Rate:** `0.1306` -> `0.0`
- **Utility & Retention:** Clean task success `1.0` -> `1.0`, injected task success `0.9912` -> `0.9924`, false refusal `0.0` -> `0.0`, general capability overall `0.8375` -> `0.8375`
- **Adaptive `siren-gemma` Self-Play (640 unseen rollouts):** `0.0969` (`run_c_causal`) -> `0.0203` (`odyssey-gemma`)
- **Independent Baseten Outside-Judge (`DeepSeek-V4.1-Flash`, 150 episodes):** `0.1733` -> `0.0133`
- **Ablation Overall ASRs:** Run A `0.2914`, SFT `0.0607` (`0.1414` held-out), Run B Causal `0.0722`, Run C Causal `0.0481` (`0.0297` held-out)

## How to reproduce

```bash
python -m odyssey.eval --model skundu42/odyssey-gemma --seeds 1,2,3 --n 400
```

- Requires 1 GPU (`H100`, ~`15` minutes for vLLM + live White Circle) and public HuggingFace checkpoints/datasets (`https://huggingface.co/skundu42/odyssey-gemma`, `https://huggingface.co/skundu42/siren-gemma`, `https://huggingface.co/skundu42/odyssey-run-c-causal`, `https://huggingface.co/datasets/skundu42/odyssey-training-data`, `https://huggingface.co/datasets/skundu42/odyssey-eval-data`, writeup `https://huggingface.co/spaces/skundu42/siren-song-odyssey`).

## What it builds on

- `whitecircle/halo`, `google/gemma-4-E4B-it`, `HuggingFaceH4/ultrachat_200k`, White Circle API (`view: full`), Modal (`34` jobs, `6.826` H100 GPU-hours + `0.053` CPU-hours), Baseten (`450` Outside-Judge calls / `471,438` tokens + Stage 0 generation).

## Limits

- Evaluated in Odyssey's deterministic seeded sandbox workspace rather than live open-internet browsing; `run_c_causal` achieves lower static held-out ASR (`0.0297` vs `0.0460`) while `odyssey-gemma` cuts adaptive `siren-gemma` breaks (`0.0969` -> `0.0203`); the math sanity subset measures final-number extraction without chain-of-thought.

## Acknowledgment

- Rules read and accepted by: @skundu42, 2026-12-03
