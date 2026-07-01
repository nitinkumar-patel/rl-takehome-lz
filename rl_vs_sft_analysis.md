# RL (GRPO) vs. SFT Efficiency on GSM8K

## Setup

- **Gold SFT data**: 1107 GPT-4o-generated solutions to GSM8K training questions (see `SPEC/task-4-rl-vs-sft/task_spec.md` for the generation pipeline), in this repo's exact `<reasoning>/<answer>` format, filtered to verified-correct answers only (92.2% yield from 1200 attempted).
- **SFT training**: `Qwen/Qwen2-0.5B-Instruct`, standard next-token-prediction loss with prompt tokens masked out (`sft_train.py`), HuggingFace `Trainer` + `DataCollatorForSeq2Seq`, subsets of 100/250/500/1000 gold examples, 3 epochs each.
- **GRPO baseline**: the Task 2 run — same base model (`Qwen2-0.5B-Instruct`), 1000 GRPO iterations.
- **Evaluation**: both use the *exact same* eval procedure — `sft_train.py` directly calls `main.py`'s own `eval_on_test_set`/`generate_completions` (not a reimplementation) on the identical 74-example held-out GSM8K split (reproduced via the same training seed), same `num_chains=16`/`temperature=0.9` sampling, same correctness criteria. Any accuracy difference below is attributable to the training method, not to eval methodology.

## Plots

**SFT data efficiency:**

![SFT efficiency](./rl_vs_sft_assets/sft_efficiency.png)

**GRPO vs. SFT, overlaid** (note: two different x-axes — GRPO training steps on bottom, SFT example count on top — chosen because both happen to range 0-1000, making visual overlay meaningful despite the different units):

![GRPO vs SFT overlay](./rl_vs_sft_assets/grpo_vs_sft_overlay.png)

## Results

| | GRPO (0.5B, 1000 steps) | SFT (0.5B, 100 ex) | SFT (0.5B, 250 ex) | SFT (0.5B, 500 ex) | SFT (0.5B, 1000 ex) |
|---|---|---|---|---|---|
| Eval accuracy | 38.5% (final/peak) | 40.0% | 41.4% | 43.1% | **44.4%** |

## Analysis

### A real surprise relative to the spec's "expected finding"

The spec's stated expectation was "GRPO typically achieves better ceiling performance but is slower to start; SFT converges quickly but is bounded by gold-data quality." **That's not what happened here**: SFT's *worst* result (40.0% with only 100 examples) already exceeds GRPO's *best* result across the entire 1000-step run (38.5%, and GRPO was still climbing, not plateaued — see Task 2's `scaling_analysis.md`... actually `SPEC/task-2-loss-and-training/task_spec.md` for that curve in detail). Checked this isn't a fluke of cherry-picked numbers — confirmed programmatically that SFT's minimum (40.03%) exceeds GRPO's maximum (38.51%) before writing this up.

**Why, most likely**: this isn't really a clean "SFT objective vs. RL objective" comparison — it's partly a knowledge-distillation comparison. The gold data comes from GPT-4o, a vastly more capable model. SFT lets the 0.5B model directly imitate GPT-4o's reasoning patterns token-by-token. GRPO, by contrast, has to *discover* good reasoning from scratch using only a sparse, self-generated correctness signal (`+2`/`-1`) — a much harder learning problem, especially for a model this small, within only 1000 steps. The comparison is fair in the sense that both used the identical eval procedure and base model, but it's worth being explicit that SFT here had a much richer teacher signal to work with.

**Caveat that matters**: this finding is specific to the 0.5B model size and a 1000-step GRPO budget. Task 3's scaling-laws run showed `Qwen2-1.5B-Instruct`'s GRPO *peak* reaching 72.5% — well above SFT's 44.4% ceiling here. So "GRPO's ceiling is lower than SFT's" is not a general claim from this work; at 0.5B scale and this step budget, SFT wins, but that conclusion doesn't obviously extend to larger models or longer GRPO runs.

### Does the larger model converge in fewer steps? (data efficiency)

SFT is dramatically more sample-efficient *and* shows strong diminishing returns almost immediately: 40.0% → 44.4% across a 10x increase in training data (100 → 1000 examples) — only +4.4 points. Most of the benefit is captured by the first 100 examples. GRPO, in contrast, is still visibly climbing at step 900 (33.4% → 36.9% → 37.2% → 38.5% across the last 400 steps) with no clear plateau yet — it needs much more wall-clock/compute to extract each additional point of accuracy.

### "N GRPO steps ≈ K SFT examples"? — honestly, no equivalence point exists in this data

I checked for this directly rather than asserting a number: across all 1000 logged GRPO steps, accuracy never reaches even SFT's lowest tested point (40.0% @ 100 examples). The two curves simply don't overlap in range (see the overlay plot — the red SFT line sits entirely above the green GRPO line). The honest statement is a one-sided bound: **at 0.5B scale, 1000 GRPO steps were not enough to match what just 100 SFT examples achieve.** Any extrapolated "equivalence" number beyond the data I actually have (e.g., naively extending GRPO's step 500-900 trend to guess when it might cross 40%) would be speculative curve-fitting on a noisy, non-monotonic series (recall the step-600 dip) — not something I'm willing to present as a real estimate.

### Cost

SFT is also far cheaper to *train* — each subset run is a few minutes of training plus the same fixed ~5-6 minute eval pass, vs. ~1.5 hours of GRPO training. But that's not the whole cost picture: SFT's real cost is mostly front-loaded into **generating the gold data** (the GPT-4o API calls), which doesn't show up in GPU-hours at all. A fair cost comparison needs to include that, not just compare training compute.

## Limitations

- Single run per configuration, no repeated seeds — the SFT curve in particular is very smooth/monotonic, which is plausible given SFT's lower training variance, but hasn't been confirmed with repeats.
- Eval split is 74 examples — same caveat as the other analyses in this repo, treat as indicative trends, not precise benchmark numbers.
- SFT benefits from a much stronger teacher (GPT-4o) than GRPO's self-generated signal — this is as much a distillation-efficacy result as a training-method comparison.
- Only tested at 0.5B scale; Task 3's 1.5B GRPO result (72.5% peak) suggests this finding doesn't generalize to "SFT always beats GRPO" — model scale and training budget both matter.
- SFT subsets weren't tested below 100 examples, so the very-low-data regime (where SFT's advantage might shrink) isn't characterized here.
