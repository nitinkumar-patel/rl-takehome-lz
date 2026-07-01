# Engineering Log — GRPO-Lite Take-Home

This is a synthesized account of how all five tasks were actually worked through: the real bugs found, the engineering decisions made and why, and the headline results. The three dedicated analysis documents (`scaling_analysis.md`, `rl_vs_sft_analysis.md`, `rl_judge_analysis.md`) contain the full plots and statistical detail for Tasks 3-5; this document focuses on the engineering process and findings across all five.

| Task | Status | Headline result |
|---|---|---|
| 1 — Environment & bug fixes | Done | `uv` migration verified on real hardware; 3 real bugs found and fixed |
| 2 — `compute_loss` & train | Done | Model learns cleanly (1.7% → 38.5% accuracy); 1 real bug caught by a smoke test |
| 3 — Scaling laws | Done | Bigger model peaks higher but *degrades* with continued training — non-monotonic; 7B (multi-GPU stretch) breaks that pattern but costs the most per accuracy point |
| 4 — RL vs. SFT | Done | SFT's worst result beat GRPO's best result at 0.5B scale — contradicts the spec's own expectation |
| 5 — LLM-as-a-judge | Done | Quality stayed flat; model gamed the judge via response length, not craft |

---

## Task 1 — Environment Setup & Bug Fixes

### Part A: migrating to `uv`

The original `requirements.txt` was a raw `pip freeze` of an entire devbox, not a project dependency list — it included Ubuntu/cloud-init system packages (`dbus-python`, `python-apt`, `ufw`, `cloud-init`, ...) and libraries that are never imported anywhere in the codebase (`wandb`, `trl`, `tensorflow`, `jax`, `openai`). Confirmed this by grepping actual imports across every `.py` file before deciding what to keep, rather than translating the freeze line-by-line.

A few things were verified rather than assumed:
- Tested `uv init` in an isolated scratch directory first — confirmed it doesn't clobber existing `README.md`/`main.py`/`.git`, but its default `requires-python` is the *newest* available toolchain (`>=3.14` on this machine), which would have silently been wrong against the flash-attn/torch versions actually needed. Pinned explicitly instead.
- The flash-attn wheel was matched by querying the GitHub releases API directly for the exact asset filename (`flash_attn-2.7.4.post1+cu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl`) and letting `uv lock` actually download and hash it — not by guessing a filename pattern.
- This dev machine is Intel macOS, which has had no PyTorch wheel for any recent version (an upstream platform-support gap, not a version-pinning problem). Solved by marking `torch`/`flash-attn` with `sys_platform == 'linux'` markers on the dependencies themselves (later refined further in Task 4, once a real need arose to run non-GPU scripts locally — see below) rather than blanket-excluding the whole project from this machine.
- Verified end-to-end on the actual rented H100, not just locally: `uv sync` succeeded cleanly, `torch.cuda.is_available()` → `True` with the expected `cu124` build, and `flash_attn` imported without an ABI mismatch.

### Part B: three real bugs fixed

1. **`pre_prompt` indentation breaking the strict-format reward.** `rl_datasets.py`'s few-shot example inherited 8 spaces of indentation from its source-code position, but `STRICT_RE` in `evaluator.py` requires the tags to start at column 0 with no leading whitespace. A model imitating the example (which it's shown) would silently score 0 on the strict-format reward even with an otherwise-perfect response. Verified the bug and the fix with a standalone regex test, not just by inspection.
2. **No penalty for wrong answers.** `_correctness_reward` returned `0.0` for incorrect answers — not a penalty, just an absence of reward. The README explicitly asks for "appropriate penalties," so this was a required fix (not just a tuning preference): changed to `-1.0`.
3. **Swapped argparse help strings.** `--clamp_epsilon`'s help text described `--kl_weight_beta` and vice versa — harmless to training (the values themselves were correct) but actively misleading when reading the flags to implement `compute_loss`.

Two other things were investigated and deliberately left unchanged: the `accuracy` metric's definition (mean per-chain pass rate, not pass@1 — fine as a training-progress signal, just worth not misreading) and `_xml_count_reward`'s penalty caps (intentional cold-start protection).

---

## Task 2 — Implement `compute_loss` & Train

`compute_loss` was implemented per the GRPO formula (per-token KL via the Schulman approximation, advantage-weighted importance ratio, masked/length-normalized loss). One subtlety worth surfacing: the "ratio" in this implementation isn't policy-vs-its-own-rollout the way textbook PPO frames it — generation and the loss call happen back-to-back with no optimizer step in between, so it's actually measuring drift from the (slowly-or-never-updated) frozen reference, which in practice means "drift from initialization." That's the real trust-region mechanism here, not the unused `clamp_epsilon` PPO-clip.

This machine can't run torch at all (see above), so verification happened in two stages: a pure-numpy reimplementation of the loss math first (checked known edge cases — identical policy/reference gives KL=0 and ratio=1; variable-length completions normalize correctly), then a real smoke test on the GPU box. **The smoke test caught a real bug the numpy version couldn't have**: the `kl` metric's denominator called `.mean()` directly on an integer-dtype tensor (the real `completion_mask` is built via `.int()`), which PyTorch rejects — `response_length` on the next line already had a `.float()` cast, `kl`'s didn't. Fixed, then verified clean: real `generate → compute_loss → backward()`, gradients flowing, `flash_attention_2` confirmed active.

The actual training run (`Qwen2-0.5B-Instruct`, 1000 iterations) showed clean learning: eval accuracy 1.7% → 38.5%, reward trending up, `reward_std` never collapsing toward zero (so the gradient signal stayed real throughout). Reviewed all 19 pages of the generated plots (not just trusted that the file existed) and found three isolated single-round KL spikes (max 4.58) that each self-corrected the very next round — transient outliers, not real divergence, contained by the existing gradient clipping.

Separately, reviewing those plots surfaced a piece of dead code: `plotter.py` reads `corr_advantage_length`/`corr_advantage_kl` metrics that `main.py`'s training loop never actually computed (`utils.correlation()` existed but was never called), so the Advantage Correlations plot was silently flat-zero for the entire run. Fixed before Task 3's runs so they'd have a real (non-flat) version of that plot going forward — verified the fix with both a numpy sanity check and a real smoke test on the box.

---

## Task 3 — Scaling Laws

Trained `Qwen2-0.5B-Instruct` (reusing Task 2's completed run) and a new `Qwen2-1.5B-Instruct` run, same hyperparameters, same 1000-step budget. Two pieces of pre-run housekeeping mattered: disk math showed a 1.5B model's checkpoints run ~3x larger than 0.5B's, so intermediate checkpoints from the completed 0.5B run were deleted (kept the final checkpoint + all logs — the logs are 12MB, all the actual analysis needs, vs. 28GB of intermediate weights); and a habitual `rsync --delete` dry-run caught, before it happened, that the real command would have wiped a box-only log file and nearly synced a harness-internal lock file to the remote box.

**Headline finding**: the 1.5B model converges faster and peaks much higher (72.5% by step 500, vs. 0.5B's eventual 38.5%) — but then *degrades* with continued training under the same hyperparameters, falling to 55.4% by step 900. This is non-monotonic in a way 0.5B's curve isn't. Investigated rather than just reported: mean KL in the back half of the 1.5B run is roughly double the front half, with several large gradient-norm spikes concentrated there — a gradual, sustained drift rather than 0.5B's pattern of sharp, self-correcting outliers. The likely explanation: the same `kl_weight_beta` tuned implicitly at 0.5B scale is a weaker relative constraint on a higher-capacity model, so it keeps wandering past its own best policy the longer training runs. A practical implication that came out of this: cost-per-*peak*-accuracy-point for 1.5B (had it stopped at step 500) is roughly 3.7x better than cost-per-*final*-accuracy-point — a real argument for checkpoint selection by eval accuracy rather than always training to the full budget.

The optional 7B run was initially evaluated and skipped on a single H100 — the memory math (~76GB fixed cost for two model copies + optimizer state + gradients, before any activation memory, on a card with ~79.6GB usable) suggested it wouldn't fit, and this was verified by loading both model copies and forcing one `optimizer.step()` on the real box, which OOM'd exactly as predicted.

Both trained models were published to Hugging Face Hub (public, with model cards disclosing the 1.5B repo's checkpoint is the final, not peak, state). Along the way, hit an auth gotcha worth noting since it recurred in Task 4 too: a token set via `hf auth login` appeared "already logged in" in the user's own shell but wasn't visible to separate SSH sessions, because it lived in an environment variable in that one shell, never written to the on-disk token cache. Fixed by writing the token to disk explicitly.

### 7B revisited: real multi-GPU hardware, 4 real crashes, 1 working config

The 7B decision got revisited once real multi-GPU hardware became available (a 4x H100 NVL box). Rather than sharding a single model with FSDP/`device_map="auto"`, the natural fit was to split GRPO's *existing* two model copies across GPUs directly — one rank owns a policy+optimizer GPU and a frozen-reference GPU, DDP-synced across 2 ranks for a 4-GPU total. This is a much smaller, lower-risk code change than real model-parallelism, and it left the existing single-GPU codepath completely untouched (`torchrun` env vars absent → the script behaves exactly as it did for 0.5B/1.5B).

Getting this stable took four real crashes, each with a different root cause, each diagnosed empirically rather than patched by guesswork:

1. **`num_chains=16` OOM'd almost immediately.** Root cause wasn't model size at all — Qwen2's ~152k vocab makes the full-vocab logits/log-softmax tensor in `get_per_token_logps` an absolute-sized cost, invisible at 0.5B/1.5B scale (ample headroom) but binding at 7B, where the model's own weight+gradient footprint eats most of a card. Fixed by cutting `num_chains` to 8 (tried `gradient_as_bucket_view=True` and gradient checkpointing first — neither helped, since checkpointing only wraps decoder layers, not the final logits step).
2. **A 1000-iteration run crashed at round 31**, seemingly from gradual growth. Added `cuda_mem_allocated_gb`/`cuda_mem_reserved_gb` telemetry to the training log rather than keep guessing — this showed *allocated* (live tensors) staying completely flat while *reserved* (the allocator's claimed pool) ballooned 58→98GB: classic CUDA allocator fragmentation from round-to-round variance in completion length, not a leak. Fixed with `torch.cuda.empty_cache()` every round instead of only at the optimizer-step boundary.
3. **Next attempt crashed at round 8** — the telemetry this time showed a legitimate, expected jump: the *first* `optimizer.step()` lazily allocates ~30GB of AdamW state, permanently cutting available headroom. Cut `num_chains` again, to 4, and verified with a short test that memory then held flat across multiple full accumulation cycles.
4. **The real run still crashed once more, at round 195** — a genuine tail-risk spike (76GB→91GB in one round after 184 flat rounds), not a trend. Fixed by capping `max_completion_length` from 786 to 400, since GSM8K completions in this run never averaged above ~380 tokens anyway. Verified with a 200-iteration test before re-launching the full run.

The user asked directly whether renting even more/bigger GPU memory would have been the better fix. It wouldn't have been: all 4 GPUs were already in use (2 DDP replicas, nothing idle), and every crash traced back to a tail-risk or fragmentation issue rather than genuinely insufficient aggregate capacity — a bigger box would have meant re-provisioning and re-verifying for a problem that a cheap software-side cap already solved.

The completed run (`num_chains=4`, `max_completion_length=400`, otherwise matching 0.5B/1.5B's hyperparameters) finished cleanly in 3:39:56: 75.3% accuracy before any GRPO update, peaking at 92.9% by step 900 with **no sign of the 1.5B overtraining decline** — though whether that's a genuine scale effect or a byproduct of the smaller `num_chains`/completion cap is an open, explicitly-flagged confound, not a resolved finding. Economically, 7B turned out to be the *worst* cost-per-accuracy-point of the three model sizes (≈$0.295/point vs. 1.5B's ≈$0.024/point at its peak) despite having the highest absolute accuracy — a real "bigger isn't automatically better" result once multiple GPUs are required just to fit the model. Model weights (excluding the 29GB optimizer state, which only matters for resuming training) were published to Hugging Face Hub alongside the other two, after first confirming a local copy — the local disk only had 26GB free against a 43GB full checkpoint, so this needed an explicit decision on what to keep.

---

## Task 4 — RL vs. SFT Efficiency

Generated a gold SFT dataset by calling GPT-4o to solve GSM8K training questions in this repo's exact output format. One correctness detail mattered a lot here: the script replicates the exact training seed before rebuilding the train/test split, so it provably samples only from the same training questions GRPO used — without this, there'd be a real risk of silently leaking one of the held-out GRPO eval questions into the SFT training set, invalidating the entire downstream comparison.

The first full generation attempt failed badly — only 19% of 1200 attempted questions yielded a usable example, and the script didn't even log *why* the rest failed. Added error logging before touching anything else, which immediately revealed the real cause: the account's gpt-4o rate limit (30,000 tokens/minute), combined with a retry loop that had zero backoff delay between attempts (useless against rate limiting). Fixed both, validated with a small diagnostic batch, then reran the full batch successfully (1107 of 1200, 92.2%).

`sft_train.py` was deliberately built to reuse `main.py`'s actual `eval_on_test_set`/`generate_completions` functions for evaluation, rather than reimplementing similar logic — same prompt format, same sampling parameters, same correctness criteria as the GRPO runs, so any accuracy difference is attributable to the training method, not to a difference in how each was measured.

**Headline finding**: SFT's *worst* configuration (100 examples, 40.0% accuracy) beat GRPO's *best* result across the entire 1000-step run (38.5%) — directly contradicting the spec's own stated expectation that GRPO would have the better ceiling. Checked this programmatically before writing it up, rather than eyeballing a couple of numbers. The likely explanation: this isn't a clean RL-vs-SFT comparison in the abstract — SFT's gold data comes from GPT-4o, a vastly more capable model, so SFT benefits from direct knowledge distillation rather than having to discover good reasoning from a sparse, self-generated reward signal the way GRPO does. Worth the caveat that this is scale-specific: Task 3's 1.5B GRPO run peaked at 72.5%, well above SFT's 44.4% ceiling here, so "SFT beats GRPO" isn't a general claim from this work.

The spec also asks for an estimate of "N GRPO steps ≈ K SFT examples." Checked for this honestly rather than forcing a number: the two accuracy ranges never overlap at all (SFT's minimum exceeds GRPO's maximum), so no such equivalence point exists in the data. Reported that directly instead of extrapolating a number by curve-fitting a short, noisy, non-monotonic GRPO series.

---

## Task 5 — LLM-as-a-Judge for Creative Writing

Built a 72-prompt creative-writing dataset (generated directly — no need for an external API for generic, non-factual creative prompts) and a `CreativeWritingEvaluator` using GPT-4o-mini as judge.

The spec's "critical design concern" was that LLM judges tend to give uniformly high absolute scores, which would collapse `reward_std` toward zero and kill GRPO's gradient signal. Rather than relying on the spec's three suggested mitigations to *reduce* that risk, the actual reward fed into GRPO was made a direct function of **rank position** (the judge ranks all sampled completions for one prompt against each other in a single call; rank position maps to an evenly-spaced reward), with the judge's anchored absolute score kept as a diagnostic-only metric, never used as the training signal. This makes variance collapse structurally impossible for ≥2 completions, not just less likely — verified directly by feeding the parser a synthetic judge response with uniform 5/5/5 absolute scores and confirming the rank-derived rewards still came out fully spread.

The first live training attempt crashed immediately on a real, generic bug: `utils.write_generation_log` hardcoded GSM8K's specific reward-breakdown key names when writing per-round logs, so it broke the moment a different evaluator returned different keys. Fixed to iterate whatever keys exist dynamically — a general fix, not specific to creative writing, and it doesn't change GSM8K's logged output at all.

A genuinely useful nuance turned up while reviewing the first few rounds of real training: `reward_std` (and the mean) came out as the *exact same number* every single round. This isn't a bug — for a fixed number of sampled completions, the rank-derived reward set is mathematically always the same evenly-spaced multiset, just reassigned to different completions each round, so its variance is structurally constant regardless of how clearly the judge actually distinguished quality. This matters because the spec explicitly asks to ground the writeup in observed `reward_std` behavior — but for this particular reward design, that metric turns out to carry no information at all. The anchored absolute score (deliberately *not* used as the reward) was the metric that actually mattered.

**Headline finding from the full 200-iteration run**: story quality didn't measurably improve — both the held-out eval accuracy (noisy, ending near where it started) and the mean absolute judge score (a +0.04 change over 200 steps, indistinguishable from noise) show no real trend. But response length grew 65% (140 → 231 tokens) over the same period — the textbook reward-hacking signature. Confirmed qualitatively, not just from the numbers: directly compared early vs. late-stage generations and found the later ones were longer but largely repetitive, restating the same idea across several paragraphs (with near-identical stock phrasing recurring across *different* prompts), and both late-stage samples checked were cut off mid-sentence by the generation length cap rather than ending naturally.

On stability vs. the verifiable GSM8K task: by raw numbers, this run was actually *more* stable (max KL 0.023 vs. GSM8K's spikes to 4.58; max grad norm 8.0 vs. 27520) — but where GSM8K's instability showed up as sharp, self-correcting outliers, this run's KL crept up steadily and never came back down. The framing that emerged: a verifiable reward tends to fail loudly (numerical spikes that are easy to notice); an LLM-judge reward can fail quietly, with every stability metric looking clean while the model optimizes the wrong thing entirely.

---

## Recurring engineering themes across all five tasks

A few patterns showed up repeatedly enough to be worth naming directly, since they're as much a part of "how this was built" as any individual finding:

- **Verify on the real target, don't trust math or assumptions alone — but use the math to know what to check.** The flash-attn wheel match, the 7B OOM decision, and the `compute_loss` smoke test all started from a calculation, then got confirmed (or, in the `kl` dtype case, refuted) by actually running the real thing. The smoke test in particular caught a bug the numpy-only version structurally couldn't have, since it only existed in how PyTorch handles integer-dtype tensors.
- **A dry-run habit paid for itself exactly once, which was enough.** Running `rsync -n` before every remote sync caught one real near-miss (a `--delete` flag that would have destroyed a box-only log file) — cheap insurance that only needs to work once to be worth the habit.
- **Detached remote SSH sessions hang on stdin in a way that looks like failure but isn't.** This happened on essentially every long-running job launched this session. The fix (verify the actual remote process state independently rather than trust the local connection's exit status) became routine by Task 3.
- **Real external APIs surface failure modes synthetic tests can't.** The OpenAI rate-limiting bug in Task 4 only appeared at real concurrency and volume — a small smoke test passed cleanly and gave no warning of it.
- **Secrets that look "set" in one shell aren't necessarily set anywhere I can see them.** The same env-var-vs-on-disk-token gotcha hit both the Hugging Face token (Task 3) and the OpenAI key (Task 5) — a persistent, recurring class of mistake worth naming once clearly rather than re-discovering each time.
- **When an OOM's cause isn't obvious, add telemetry before trying another fix.** The 7B multi-GPU work hit three OOMs in a row that all *looked* similar from the crash message alone, but were three unrelated causes (a vocab-size-driven fixed cost, allocator fragmentation, and AdamW's lazy state allocation). Adding `cuda_mem_allocated_gb`/`cuda_mem_reserved_gb` to the training log turned "guess and retry" into "read the actual numbers and fix the real thing" — each fix landed on the first try once the telemetry existed.
- **Reporting a surprising or negative finding honestly was more valuable than forcing the data to match the spec's stated expectations.** Task 4's "SFT beats GRPO" result, the non-existent steps-to-examples equivalence, and Task 5's "reward_std is uninformative for this design" are all places where the straightforward, expected answer wasn't the true one — and saying so directly, with the evidence, mattered more than producing a tidier-looking number.
