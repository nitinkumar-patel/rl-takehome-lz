# GRPO Scaling Laws Analysis — Qwen2-0.5B vs. Qwen2-1.5B vs. Qwen2-7B on GSM8K

## Setup

0.5B and 1.5B were trained with identical hyperparameters (`num_chains=16`, `learning_rate=5e-6`, `kl_weight_beta=0.04`, `gradient_accumulation_steps=4`, `max_completion_length=786`), 1000 GRPO iterations each, on a single rented H100 SXM.

7B (the optional stretch target) required 2-GPU-pair data-parallel training (4x H100 NVL, DDP: each rank owns a policy+reference GPU pair) and, after real OOMs at 7B scale, two hyperparameters had to shrink from the 0.5B/1.5B baseline: `num_chains=4` (down from 16) and `max_completion_length=400` (down from 786). `gradient_accumulation_steps=8` (per the task spec's compute notes). Everything else (`learning_rate`, `kl_weight_beta`, `warmup_percent`, seed) is unchanged. See **Multi-GPU deviations** below for why, and **Limitations** for what this means for comparability.

| | Qwen2-0.5B-Instruct | Qwen2-1.5B-Instruct | Qwen2-7B-Instruct |
|---|---|---|---|
| Params | ~0.494B | ~1.543B | ~7.62B |
| GPUs | 1x H100 SXM | 1x H100 SXM | 4x H100 NVL (2-way DDP) |
| Wall-clock | 1:50:24 | 1:51:43 | 3:39:56 |
| `num_chains` | 16 | 16 | 4 |
| `max_completion_length` | 786 | 786 | 400 |
| Eval accuracy @ step 0 | 1.7% | 19.7% | 75.3% |
| Eval accuracy, **last logged eval** (step 900*) | 38.5% | 55.4% | 92.9% |
| Eval accuracy, **peak** (best eval) | 38.5% (step 900) | **72.5% (step 500)** | 92.9% (step 900) |

*No model was evaluated at the literal final step (1000) — `main.py`'s eval trigger (`round_num % eval_iterations == 0`) never fires on the last round, so step 900 is the latest available eval point for all three runs, not just an artifact of the 7B run.

## Multi-GPU deviations (7B only)

Getting 7B to train stably surfaced real, non-obvious memory engineering issues that are themselves informative about scaling GRPO past what fits on one GPU:

1. **Vocab-driven logits memory is a fixed cost, not proportional to model size.** Qwen2's ~152k vocab makes the full-vocab logits/log-softmax tensor in `get_per_token_logps` (`(num_chains, completion_len, vocab_size)`, bf16) an absolute-sized cost, independent of parameter count. At 0.5B/1.5B, ample headroom hid this; at 7B, the model's own weight+gradient footprint eats most of a card's 80-93GB, leaving too little room for `num_chains=16`'s version of this tensor. Cut to `num_chains=8` first.
2. **CUDA allocator fragmentation**, not a real leak — confirmed via added `cuda_mem_allocated_gb`/`cuda_mem_reserved_gb` telemetry: `allocated` (live tensors) stayed flat round-over-round while `reserved` (the allocator's claimed pool) grew 58→77→98GB and OOM'd, because each round's completions have a slightly different length, and the caching allocator couldn't always reuse a differently-shaped freed block. Fixed with `torch.cuda.empty_cache()` every round (not just at the optimizer-step boundary).
3. **AdamW's lazy state allocation is a real, one-time step change.** The first `optimizer.step()` (at the `gradient_accumulation_steps`-th round) allocates ~30GB of optimizer state that didn't exist before — dropping available headroom for that round's activations from ~45GB to ~17GB. Combined with GSM8K's natural variance in completion length, a longer-than-typical sampled response after this point could still OOM. Cut `num_chains` again, to 4.
4. **Tail-risk from rare long completions.** Even at `num_chains=4`, one crash happened at round 195 (of 1000) when memory spiked from a stable ~76GB to 91GB in a single round — not a gradual trend (confirmed: memory was flat for 184 straight rounds beforehand). Capped `max_completion_length` from 786 to 400 to bound the worst case directly, since GSM8K reasoning chains in this run never averaged above ~380 tokens anyway.

Net effect: the 7B run's per-round sample size (4 chains × 2 ranks = 8 total, across 2 different questions) is smaller and structured differently than 0.5B/1.5B's 16-chains-of-one-question. Treat cross-model comparisons involving 7B as directional, not a clean controlled comparison.

## Plots

**Accuracy vs. training step, overlaid (all three models):**

![Eval accuracy comparison](./scaling_analysis_assets/eval_accuracy_comparison.png)

**Final/peak accuracy vs. model parameter count (log scale, all three models):**

![Accuracy vs params](./scaling_analysis_assets/accuracy_vs_params.png)

**Reward and KL overlays** (referenced in the analysis below):

![Reward comparison](./scaling_analysis_assets/reward_comparison.png)
![KL comparison](./scaling_analysis_assets/kl_comparison.png)

All four plots were regenerated via `plotter.py --compare output/Qwen-0.5B output/Qwen-1.5B output/Qwen-7B` (full 14-page output at `scaling_comparison_3way.pdf`, repo root) plus a small one-off scatter script for the log-scale params plot, same approach as the original 0.5B-vs-1.5B comparison.

## Analysis questions

### Does the larger model achieve higher peak accuracy?

Yes, and the trend continues cleanly through 7B — **38.5% → 72.5% → 92.9%** peak accuracy across 0.5B → 1.5B → 7B. Even step-0 (pre-RL) accuracy climbs the same way: 1.7% → 19.7% → **75.3%** — most of 7B's advantage is really "the base model already mostly knows how to do grade-school math," with GRPO adding a further ~18 points on top (75.3% → 92.9%) rather than teaching the skill from scratch the way it has to for 0.5B.

### Does the larger model converge in fewer steps (better data efficiency)?

Yes, and 7B is the clearest case yet: it's at **90.5% by step 100** (10% of the training budget) and never meaningfully improves past that — the entire step 100-900 range is a noisy band between 87% and 93% with no clear upward trend. Compare to 0.5B, which is still visibly climbing at step 900 with no ceiling in sight, and 1.5B, which needed until step 500 to peak. Data efficiency clearly improves with scale.

**The 1.5B "overtrain-and-decline" pattern does not repeat at 7B** — 7B's curve ends at its peak (92.9% at step 900, the single highest value in the whole run), not degraded like 1.5B's (72.5% → 55.4%). Two candidate explanations, and the data can't fully separate them:

1. **A genuine scale effect**: mirrors the KL story from 1.5B — 7B's mean KL divergence is dramatically *lower* and flatter across the whole run than either 0.5B or 1.5B's (visible in `kl_comparison.png`/page 3 of `scaling_comparison_3way.pdf` — 7B's line sits near 0 for all 1000 steps, while 0.5B and 1.5B both show real KL activity). A model this capable may simply need much smaller policy updates to solve GSM8K, so it never drifts far enough from the reference to degrade the way 1.5B did.
2. **A confound from the forced hyperparameter changes**: 7B trained with `num_chains=4` and `max_completion_length=400` (vs. 16/786 for 0.5B/1.5B) — smaller groups per GRPO advantage estimate and a tighter completion cap both change the training dynamics independent of model scale, so "7B doesn't overtrain" and "7B was trained with a smaller batch and shorter completion budget" are confounded here. A controlled follow-up (7B with matched `num_chains`/`max_completion_length`, if memory allowed) would be needed to fully attribute this to scale alone.

Given both are plausible and this analysis can't cleanly separate them, the honest takeaway is: **at minimum, the 1.5B decline is not an inevitable "bigger models drift more" pattern** — 7B (nominally even more capacity to drift) didn't show it under this particular training configuration.

### What is the cost-per-accuracy-point (GPU-hours / accuracy gain)?

0.5B and 1.5B cost almost the same in wall-clock/GPU-hours (1.84h vs. 1.86h on the same 1x H100 SXM, ≈$1.87/hr per the GPU-selection research in Task 1 → **≈$3.44 vs. $3.48**) — the larger model wasn't meaningfully slower per step at this scale, likely because generation and the fixed 74-example eval pass dominate wall-clock more than the forward/backward FLOPs difference between 0.5B and 1.5B.

7B is a different story: 3:39:56 wall-clock on a **4x H100 NVL** box (2-way DDP — both GPU pairs rented and running the whole time, not just the 2 doing the heaviest compute). Using the same ≈$1.87/hr-per-H100 baseline as a rough estimate (H100 NVL often prices differently from SXM/PCIe — check actual Vast.ai billing for the precise figure): 4 × $1.87/hr × 3.67h ≈ **$27.44** for the full run.

- Cost per final/peak-accuracy-point: 0.5B ≈ **$0.089/point**; 1.5B (full run) ≈ **$0.063/point**; 1.5B (stopped at its step-500 peak, ≈half the wall-clock) ≈ **$0.024/point** — the best efficiency observed; 7B ≈ $27.44 / 92.9 ≈ **$0.295/point** — by far the *worst* efficiency observed, despite having the highest absolute accuracy.

This is a genuinely useful, somewhat counterintuitive finding: **bigger isn't cheaper per accuracy point once you need multiple GPUs to fit the model at all.** 1.5B on a single GPU (especially stopped at its peak) is over 10x more cost-efficient than 7B here. Some of 7B's cost disadvantage is inherent (4 GPUs vs. 1), but some is also self-inflicted by this analysis's own constraints — the reduced `num_chains`/`max_completion_length` needed to fit memory means 7B's 1000 steps process less total data per step than 0.5B/1.5B's, so part of its 3:40 wall-clock isn't "buying" more learning, just more real-time overhead per unit of data. If cost efficiency is the goal rather than absolute accuracy, single-GPU mid-size models with checkpoint-selection (stop at the eval peak) are the clear winner in this analysis.

## Limitations

- Single run per model size, no repeated seeds — the accuracy curves (especially the exact peak/decline shape) could partly reflect run-to-run noise, not a deterministic property of model scale.
- Eval set is only 74 examples (1% split, per `rl_datasets.py`), so each eval accuracy point has real sampling noise — the 0.5B step-600 dip, the exact shape of 1.5B's decline, and 7B's 87-93% oscillation should all be read as trends, not precise values.
- 0.5B and 1.5B used identical hyperparameters by design (to isolate the model-size variable); 7B could **not** use the same `num_chains`/`max_completion_length` (see **Multi-GPU deviations** above) — its results should be read as "7B under memory-constrained settings," not "7B under the same protocol," and this confound is explicitly unresolved in the convergence-speed analysis above.
- 7B's cost figure assumes a rough $/H100/hr estimate carried over from Task 1's single-GPU research; H100 NVL pricing on Vast.ai may differ meaningfully from the SXM figure that estimate was based on.
- No repeated 7B run at matched settings to confirm whether its lack of an overtraining decline is a real scale effect or an artifact of the smaller `num_chains`/shorter completions — flagged explicitly in the analysis above rather than resolved.
