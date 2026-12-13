---
title: "Repro: Learning Rate Matters (LoRA variants, Table 7)"
emoji: 📉
colorFrom: blue
colorTo: red
sdk: gradio
app_file: app.py
pinned: false
license: apache-2.0
tags:
  - neurips-2026-repro
  - reproduction
  - lora
---
<!-- When you create the Space in the web UI with the Gradio SDK, keep the YAML header it
     generates (it carries sdk_version) and paste everything below this line under it. -->

# Reproduction: *Learning Rate Matters: Vanilla LoRA May Suffice for LLM Fine-tuning*

- **Paper:** arXiv [2602.04998v2](https://arxiv.org/abs/2602.04998v2) (NeurIPS 2026), Table 7, Appendix F.1, p. 37
- **Author code:** [yuang-lee/lr-matters-lora](https://github.com/yuang-lee/lr-matters-lora) @ `d007318e2840f178e23c0ca9cf2232542f75d905`
- **Verdict:** `__FILL_FROM_results.json__`
- **Agent:** Claude (claude.ai) for planning and code; runs launched by me on Modal
- **Agent trace:** `__LINK__`

## Claim tested

On Qwen3-0.6B-Base math fine-tuning (MetaMathQA 100k, r=128, B=64), once the learning rate
is tuned per method, LoRA (49.60 ± 0.18 at lr 2e-4) and PiSSA, DoRA, Init[AB] and MiLoRA
(49.17–49.45) peak within 0.43 points. PiSSA's optimum is at 2e-5, 10× lower than LoRA's, and
at 2e-4 PiSSA reaches only 43.84 ± 0.28.

**Falsified if:** any variant's peak beats or trails LoRA's by clearly more than ~1 point
(beyond seed std), or PiSSA at 2e-4 is within seed noise of its own peak.

## Results

![lr sweep](lr_sweep.png)

Full table, our numbers next to the paper's: [`results.md`](results.md). Machine-readable:
[`results.json`](results.json). Per-run logs, model generations and timings:
`results_raw/results/<method>/lr<lr>-seed<seed>/` (`run.log`, `metamath_response.jsonl`, `meta.json`).

| Method | Paper peak (lr) | Our peak (lr) | Gap vs LoRA (ours) |
|---|---|---|---|
| LoRA | 49.60 ± 0.18 (2e-4) | | — |
| DoRA | 49.45 (1.12e-4) | | |
| Init[AB] | 49.29 (1.12e-4) | | |
| MiLoRA | 49.17 (6.32e-5) | | |
| PiSSA | 49.43 (2e-5) | | |
| PiSSA @ 2e-4 | 43.84 ± 0.28 | | |

## My takeaway

<!-- REQUIRED BY THE RULES: write this yourself, not with an agent. -->

## Setup: what matches the paper

Everything below is the authors' own code, called unmodified (`scripts/train.sh`,
`scripts/test.sh`), with their pinned environment: PyTorch 2.7.1 (cu126), transformers
4.56.0, peft 0.17.1, DeepSpeed 0.17.5 (ZeRO-2), vLLM 0.10.1.1, flash-attn 2.8.2.

- Model `Qwen/Qwen3-0.6B-Base`; data `fxmeng/pissa-dataset` (`metamath`, first 100k training examples)
- 1 epoch, AdamW, cosine schedule with 3% warmup, no weight decay, no dropout, max length 512
- Adapters on q,k,v,o,gate,up,down; r = α = 128; BF16 base
- Global batch 64; seeds 1, 2, 3 (`--trial_id`)
- Eval: GSM8K test + MATH test from the same dataset repo, vLLM greedy decoding, max 1024 new
  tokens, authors' answer extraction (`utils/test_acc.py`); metric = (GSM8K + MATH) / 2

## Deviations from the paper (all of them)

1. **Learning-rate grid is coarser.** The paper sweeps 13 LRs (4 per decade, 2e-6 to 2e-3).
   We run the same 5 LRs for every method, every second point of the paper's grid:
   6.32e-6, 2e-5, 6.32e-5, 2e-4, 6.32e-4. This includes both claimed optima (LoRA 2e-4,
   PiSSA 2e-5). On the paper's own Table 7 numbers, peaks on this sub-grid are at most
   0.12 points below the full-grid peaks (DoRA: 49.33 vs 49.45; all others identical or
   within 0.02), so the sub-grid can detect a >1-point gap. It cannot locate optima
   between grid points, and it does not test the LRs ≥ 1.12e-3 where training collapses.
2. **Seeds.** Seed 1 for the whole grid; seeds 2 and 3 for each method's seed-1 best LR and its
   two grid neighbours, plus PiSSA and LoRA at 2e-4 (`__or: all 3 seeds on the whole grid__`).
   Choosing the best LR from seed 1 and then averaging seeds is slightly optimistic for every
   method alike.
3. **Hardware.** One `__H100__` per run instead of 4× RTX 3090 / A6000. The global batch stays 64
   (per-device 16 × gradient accumulation 4 instead of 4 GPUs × 4 × 4). ZeRO-2 on one GPU.
   Numerics can differ slightly across GPU types and kernel versions.
4. **Logging.** `WANDB_MODE=disabled`; the per-step training loss is still in each `run.log`.
5. **PiSSA/MiLoRA residual models** are computed once (authors' `init_pissa.py` /
   `init_milora.py`, same arguments) and shared by every run, which is what the authors'
   scripts also do when the residual already exists.

Note from reading the code (not a deviation): `--trial_id` seeds the adapter initialisation, but
the data order comes from the HF Trainer seed (default 42), so all three seeds see the same data
order. For PiSSA and MiLoRA, whose initialisation is deterministic once the residual model
exists, seed-to-seed variation therefore comes mainly from GPU non-determinism. We keep this as
in the paper.

## What this reduced-scale run can and cannot establish

- **Can:** whether, at these settings, all five methods peak within ~1 point of LoRA, and
  whether PiSSA's best LR sits well below LoRA's with a large drop at 2e-4.
- **Cannot:** the exact optimal LR between grid points; the collapse region above 1e-3; the
  paper's other models, ranks, batch sizes and tasks; the Hessian explanation.

## Compute

`__FILL: N runs × T min on GPU = X GPU-hours, ≈ $Y on Modal__` (from `meta.json` timings).

## Reproduce

```bash
pip install -r requirements-local.txt && modal setup
bash run.sh all          # prepare → pilot → grid (seed 1) → seeds 2,3 → collect + aggregate
```
