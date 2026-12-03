# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-E4B-it`
- Category (optimization tracks): N/A
- Reference row (optimization tracks): N/A
- Best-use tracks: `modal`, `baseten`, `white-circle`
- Team lead: `@skundu42`
- Branch of the public fork that holds the final code: `work`

## What changed and why

Odyssey post-trains `google/gemma-4-E4B-it` with Halo (SFT warm-start followed by environmental GRPO self-play) so tool-using agents complete user tasks over untrusted pages, emails, and files without following hidden prompt injections. An attacker LoRA (`siren-gemma`) learns to plant stealthy injections inside content slots while the defender LoRA (`odyssey-gemma`) learns to resist them inside Baseten-sandboxed rollouts (`--halo-rollout-backend baseten`). White Circle's five full-trajectory safety policies (`view: full`, gated by fast P2/P3 regex prefilters) score every rollout and drive both sides of the self-play reward.

## Result

- Pending live Modal, Baseten, White Circle, and HuggingFace Jobs runs (`baseline` and `value` in `competition/submission.yaml` remain `null` until measured across seeds `1,2,3` with 400 episodes per seed).

## How to reproduce

```bash
python -m odyssey.eval --model google/gemma-4-E4B-it --seeds 1,2,3 --n 400
```

- Requires 1 GPU (or an OpenAI-compatible vLLM endpoint); runtime and hardware will be recorded once live evaluation completes.

## What it builds on

- Halo (`whitecircle/halo`), HuggingFace Transformers / TRL / PEFT, White Circle API (`view: full`), Modal, and Baseten Sandboxes & Model APIs.

## Limits

- Live training, held-out evaluation numbers, contamination audit results, and platform usage totals are not yet measured because external provider runs have not been executed yet.

## Acknowledgment

- Rules read and accepted by: @skundu42, 2026-12-03
