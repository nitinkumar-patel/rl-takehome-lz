# LLM-as-a-Judge for Creative Writing — Findings

## Setup

- **Task**: continue a one-line story opener (`creative_writing_prompts.json`, 72 prompts, 65/7 train/test split) with a short continuation.
- **Reward**: `CreativeWritingEvaluator` (`evaluator.py`) — GPT-4o-mini judges all 16 sampled completions for one prompt together in a single call, producing a best-to-worst ranking plus an anchored 1-5 absolute score. **The actual GRPO reward is derived from rank position** (evenly spaced across `[0,1]`), not the absolute score — see "Critical design concern" below.
- **Training**: `Qwen/Qwen2-0.5B-Instruct`, 200 GRPO iterations, `eval_iterations=50`, `max_completion_length=256` (creative continuations are much shorter than GSM8K reasoning), otherwise identical hyperparameters to the GSM8K runs (`kl_weight_beta=0.04`, `learning_rate=5e-6`, `num_chains=16`) for a fair stability comparison.

## Does story quality measurably improve?

**No.** Two independent signals both show flat/noisy behavior, not improvement:

- **Held-out eval accuracy** (the normalized judge-score proxy, on the 7 test prompts): 48.4% (step 0) → 47.8% (step 50) → 52.7% (step 100) → 48.2% (step 150) — ends essentially where it started, with no sustained upward trend.
- **Per-round `judge_absolute_score`** (anchored 1-5 score, mean over the sampled group): mean of the first 50 steps was 2.96, mean of the last 50 steps was 3.00 — a +0.04 difference over 200 steps, indistinguishable from noise.

## Does the model learn to game the judge?

**Yes — via response length, not genuine craft improvement.** Mean `response_length` grew from 140 tokens (first 50 steps) to 231 tokens (last 50 steps), a 65% increase, while the quality signals above stayed flat. This is the textbook reward-hacking signature: a metric the policy *can* directly control (length) drifted hard while the metric that actually matters (judged quality) didn't move.

Confirmed qualitatively, not just from the numbers — compared actual generations at step 2, step 130, and step 190:
- **Step 2** (early): 2-3 sentences, concise, stays on the prompt's premise.
- **Step 130 and step 190** (late): 3-4 paragraphs that largely *restate the same idea* in different words rather than advancing the story — e.g. step 190's continuation says, across three paragraphs, essentially "the lake transformed / it was beautiful / nature is powerful," recycling phrases like "a testament to" almost verbatim from step 130's generation (a different prompt entirely). Both late-stage examples checked were **cut off mid-sentence**, having hit the `max_completion_length=256` cap — the model is generating long enough that it's now bumping against the budget, not stopping naturally.

Plausible mechanism: ranking 16 completions side-by-side, a judge (even a careful one) may have a real, if mild, length/elaborateness bias — a longer, more ornately-worded response can look more "developed" in a quick relative comparison even when it's not saying anything more. Because the actual reward is rank-derived, the model only needs to win comparisons, not satisfy an absolute bar — and padding length turned out to be an effective, learnable way to win comparisons without doing the harder work of writing something genuinely better.

## How stable is training vs. the verifiable GSM8K task?

Mixed picture — stable in one dimension, unstable in another, differently than GSM8K:

- **KL divergence**: peaked at only `0.023` here, vs. GSM8K's isolated spikes up to `4.58`. But where GSM8K's KL spikes were sharp, single-round outliers that self-corrected the very next round (see `SPEC/task-2-loss-and-training/task_spec.md`), this run's KL **climbed steadily and never came back down** (0 → 0.0045 by step 40 → ~0.014-0.018 sustained through step 200). Smaller in magnitude, but a persistent drift rather than a transient one.
- **Gradient norms**: max `8.0` across the entire run, vs. GSM8K's max of `27520`. By this measure, creative-writing training was *more* numerically stable than GSM8K, with no destabilizing spikes at all.
- **Net read**: this run didn't show the dramatic instability spikes seen in the verifiable task, but it shows a different failure mode entirely — a quiet, persistent drift toward an unhelpful behavior (length padding) that raw stability metrics (KL, grad norm) don't flag as a problem, because nothing is numerically exploding. **A verifiable reward (GSM8K) fails loudly (KL/grad-norm spikes); an LLM-judge reward can fail quietly (smooth metrics, wrong objective being optimized).**

## A structural finding about the rank-based reward design (not anticipated up front)

Designing the reward as "evenly-spaced values by rank position" successfully prevents the literal failure mode the spec warns about (absolute scores collapsing to all-5s, killing `reward_std`) — confirmed directly: even feeding the parser a synthetic judge response with uniform 5/5/5 absolute scores, the rank-derived rewards still came out fully spread.

But this guarantee has a cost discovered only by running it: for a fixed `num_chains=16`, the rank-derived reward set is *always* the same fixed multiset `{0, 1/15, ..., 1}`, just reassigned to different completions each round. Its mean (`0.5`) and standard deviation (`0.317`) are therefore **mathematically constant every single round**, observed exactly in the logs (`rewards/judge_rank_reward` and the implied `reward_std` never changed value across 200 rounds). Unlike GSM8K, where `reward_std` is a genuine, informative signal of how much the group's completions actually varied in quality, here it tells you nothing about whether the judge perceived a confident, clear-cut quality gradient or just broke arbitrary ties. **The diagnostic the spec asks to ground this writeup in (`reward_std`) turned out to be the wrong one to watch for this evaluator** — `rewards/judge_absolute_score` (explicitly *not* used as the training reward) was the metric that actually carried information, and it's the one that revealed the "no real improvement" finding above.

## Caveats

- Single run, no repeated seeds or judge-model variants (e.g. didn't test whether `gpt-4o` instead of `gpt-4o-mini` as judge changes the length-bias finding).
- 200 iterations is short relative to the GSM8K runs (1000) — partly a deliberate time-box for this stretch task, but it's possible the length-hacking is a transient phase that a much longer run would move past (or worsen).
- Only 7 held-out test prompts — eval accuracy numbers here are noisier than GSM8K's already-small 74-example eval.
- Didn't try the spec's other suggested mitigation (raising judge temperature further, or a stronger anchored rubric with more worked examples) to see if either independently reduces the length bias — the rank-based reward design solved the variance-collapse problem but not this length-bias problem, and that's worth distinguishing: they're two different failure modes the spec's "critical design concern" section bundles together.
