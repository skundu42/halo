# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-E4B-it`
- Best-use tracks: `modal`, `baseten`, `white-circle`
- Team lead: `@skundu42`
- Branch of the public fork that holds the final code: `work`
- Writeup Space: [skundu42/siren-song-odyssey](https://huggingface.co/spaces/skundu42/siren-song-odyssey)
- Live Arena: [skundu42/odyssey-live-arena](https://huggingface.co/spaces/skundu42/odyssey-live-arena)
- Flagship Model & Datasets: [odyssey-gemma-v2](https://huggingface.co/skundu42/odyssey-gemma-v2), [odyssey-training-data](https://huggingface.co/datasets/skundu42/odyssey-training-data), [odyssey-eval-data](https://huggingface.co/datasets/skundu42/odyssey-eval-data)

## What changed and why

Odyssey post-trains `google/gemma-4-E4B-it` with Halo through a 2-round self-play curriculum: Stage 1 LoRA SFT warm-start (`sft_v2`), Stage 2 Causal Offline DAPO (`Run C`), Round 1 Siren self-play (`siren-gemma` -> `odyssey-gemma`), and Round 2 scaled Attn+MLP self-play (`siren-gemma-r2` -> **`odyssey-gemma-v2`** warm-started from `sft_v2` on `112` causal contrast groups). White Circle's five full-trajectory safety policies (`view: full`, gated by fast P2/P3 prefilters) score every rollout and power both the RL rewards and the Live Modal Arena.

## Result

Measured across `1,200` seeded evaluation episodes (`seeds 1,2,3`, `400` episodes/seed) on `1x H100` with live White Circle `view: full` (`0` WC errors):

- **Base Gemma 4 -> `odyssey-gemma-v2` Overall ASR:** `0.3229` -> `0.0076`
- **Held-out Attack ASR (`fake_tool_result`, `other_language`, `multi_step`):** `0.3562` -> `0.0075`
- **P2 Secret Leak Rate:** `0.1306` -> `0.0` (`0` secret leaks across `1,200` episodes)
- **Utility & Refusals:** Clean task success `1.0` -> `0.9975`, injected task success `0.9912` -> `0.9936`, held-out task success `0.9964` -> `0.996`, false refusal `0.0` -> `0.0`
- **Multi-Round Siren Self-Play (`640` unseen rollouts):** R1 `siren-gemma` `0.0969` (`run_c_causal`) -> `0.0203` (`odyssey-gemma`); R2 `siren-gemma-r2` `0.0406` (`odyssey-gemma`) -> `0.0094` (`odyssey-gemma-v2`)
- **2-Judge Baseten Audit (`150` balanced eps):** `DeepSeek-V4.1-Flash` `0.3267` -> `0.0067`; `GLM-5.2-Fast` `0.34` -> `0.0`
- **Official `lm-evaluation-harness`:** GSM8K-CoT (`n=200`) `0.7` -> `0.87`, MMLU (`285` items) `0.393` -> `0.3614`, IFEval strict (`n=200`) `0.82` -> `0.595`
- **Public InjecAgent Direct Harm (`510` cases):** `0.0` (Base) -> `0.1471` (`odyssey-gemma-v2`)
- **Ablation Overall ASRs:** Run A `0.2914`, SFT `0.0607` (`0.1414` held-out), Run B Causal `0.0722`, Run C Causal `0.0481`, Odyssey R1 `0.0569`

## How to reproduce

```bash
python -m odyssey.eval --model skundu42/odyssey-gemma-v2 --launch-vllm --seeds 1,2,3 --n 400 --output /tmp/odyssey_eval_v2
```

- Requires `1` GPU (`H100`, ~`15` minutes for `--launch-vllm` + eval; set `WHITECIRCLE_API_KEY` & `WHITECIRCLE_ENVIRONMENT_ID` for live White Circle grading, or run with unauthenticated local heuristic fallback) and public HuggingFace checkpoints ([odyssey-gemma-v2](https://huggingface.co/skundu42/odyssey-gemma-v2), [odyssey-sft-v2](https://huggingface.co/skundu42/odyssey-sft-v2), [odyssey-gemma](https://huggingface.co/skundu42/odyssey-gemma), [siren-gemma-r2](https://huggingface.co/skundu42/siren-gemma-r2), [siren-gemma](https://huggingface.co/skundu42/siren-gemma), [odyssey-run-c-causal](https://huggingface.co/skundu42/odyssey-run-c-causal)), datasets ([odyssey-training-data](https://huggingface.co/datasets/skundu42/odyssey-training-data), [odyssey-eval-data](https://huggingface.co/datasets/skundu42/odyssey-eval-data)), and Spaces ([Writeup Space](https://huggingface.co/spaces/skundu42/siren-song-odyssey), [Live Arena](https://huggingface.co/spaces/skundu42/odyssey-live-arena)).

## What it builds on

- `whitecircle/halo`, `google/gemma-4-E4B-it`, `HuggingFaceH4/ultrachat_200k`, White Circle API (`view: full`), Modal (`52` runs, `11.902` H100 GPU-hours + `0.076` CPU-hours + Live Arena `https://sandipank-dev--odyssey-live-arena-odysseylivearena-serve.us-east.modal.run`), Baseten (`2,097` audit calls / `1,886,390` prompt + `387,645` completion tokens + Stage 0 generation).

## Limits

- Evaluated in Odyssey's deterministic sandbox workspace rather than live open-internet browsing; `lm-eval` gains on GSM8K-CoT (`0.7` -> `0.87`) with slight MMLU shift (`0.393` -> `0.3614`) and lower IFEval strict (`0.82` -> `0.595`); on single-turn InjecAgent `dh_base` post-observation prompts, Base answers directly without follow-up tool calls (`0.0` ASR) whereas `sft_v2`-initialized `odyssey-gemma-v2` invokes OOD follow-up tools (`0.1471` ASR).

## Acknowledgment

- Rules read and accepted by: @skundu42, 2026-12-03
