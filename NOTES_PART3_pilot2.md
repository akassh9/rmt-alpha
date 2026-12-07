# RL pilot 2: novelty-archive reward, validation year, three independent runs

*Part III of `rmt-alpha`, run 2026-12-07 on Tinker's free tier (`thinkingmachines/Inkling-2-Mini:peft:65536:free`). Three 30-step training runs (16–20 minutes of training each), checkpoint selection on 2024, then the same evaluation as pilot 1. Cost: $0. Follows [NOTES_PART3_pilot1.md](NOTES_PART3_pilot1.md), which is unchanged.*

## Did it beat simple selection? No.

| Held-out 2025–26 | Whole-pool Sharpe | Hit rate |
|---|---|---|
| Trained runs (3) | **+0.06, +0.21, +0.40** | 53–73% |
| Matched-budget baseline: untrained model, best 80 of 1,920 by 2021–23 Sharpe, no training | **+1.35** | 88% |
| Best 80 of 1,920 random formulas, same selection | +1.01 | 78% |

All three trained runs beat the untrained model (−0.45) and land about level with Random DSL without selection (+0.26). None comes close to selection alone. Pilot 1's verdict holds with the changed reward.

## The short version

- **The novelty reward partly fixed collapse.** Two of the three runs kept broad pools:
  - breadth 2.89 and 3.59, against 2.60 untrained and 1 formula in pilot 1
  - most samples still distinct strings at step 30 (85% and 87%)
- **The third run still collapsed, through a gap in the reward.** Run 1 piled onto one family, `ts_corr(close, volume, 20)` blends:
  - breadth 1.24, seed agreement +1.00
  - the family scored novelty ~0.2–0.3, just under the archive's 0.5 entry bar, so it was never added to the archive and never zeroed out
  - once ~15–30 batch-mates were writing it, sharing cut each copy's reward to ~0.01, the same as everything else, so nothing pushed the model back out
- **Independently trained models do not land on the same corner.** Held-out book correlation between runs averages **+0.02 ± 0.29**; within a run, seeds agree at +0.91. Two comparisons:
  - Untrained Inkling's seeds agree at +0.98.
  - Plain selection, which beats training on returns, is itself crowded: the three baseline draws agree at +0.93.
- **The validation year misled, and in a known direction.** 2024 was a momentum year (60-day momentum Sharpe +0.65 in 2024; −0.40 in 2021–23; −0.86 in 2025–26). The 2024 rule therefore favoured the momentum-tilted checkpoint: run 1, momentum loading +0.59. That checkpoint had the best 2024 Sharpe of any arm (+1.09) and the worst held-out (+0.06). Across arms, 2024 rank order came out roughly the reverse of held-out.
- **The reward is much harder to climb than plain Sharpe.** By step 30 the batch's median 2021–23 Sharpe was +0.63, +0.02 and +0.05, against +1.32 in pilot 1. Runs 2 and 3 were still improving on 2024 at their last checkpoint, so 30 steps may be too few for this reward.

## Checkpoints deleted on Tinker (with the user's approval)

Midway, Tinker's free storage cap (100 GB) stopped all three runs: each optimizer-state checkpoint is 4.4 GB. With the user's approval, relayed by the parent session, 16 checkpoints from 2026-12-07 were permanently deleted (~62 GB), and nothing else:

| Deleted | Count | Size |
|---|---|---|
| Smoke tests `smoke-s002`, `smoke2-s002`, `smoke2-s003` (state + sampler each) | 6 | 17.7 GB |
| Pilot 1 optimizer states `pilot_a-s010`, `pilot_a-s020`, `pilot_b-s010`, `pilot_b-s020` | 4 | 17.7 GB |
| Pilot 2 runs 1–2 optimizer states `pilot2_s{1,2}-s005`, `-s010`, `-s015` | 6 | 26.6 GB |

**Kept:**
- every sampler checkpoint (pilot 1's evaluation pools can still be resampled)
- pilot 1's step-30 states
- the user's own `first-sft`

**After the cleanup:**
- Optimizer state is now saved only every 10 steps, with a 2-day expiry, because it's only needed to resume.
- Sampler weights are still saved every 5 steps (30-day expiry).
- Runs 1–2 resumed from their step-25 states.
- Run 3 was restarted from scratch; it had saved nothing when the cap hit.

Storage after the runs: about 70 GB.

## What changed from pilot 1

| | Pilot 1 | Pilot 2 |
|---|---|---|
| Reward window | 2021–24 | **2021–23 only.** `train/scorer2.py` cuts the panel at 2023-12-31 and also drops the last 2 trading days of 2023, whose forward returns use 2024 prices. Checked: train-window returns match the full panel exactly. |
| Reward | In-sample Sharpe | **Novelty against an archive, shared within the batch** (below) |
| Checkpoint choice | Not pre-registered | **Fixed rule on 2024** (below). 2025–26 untouched until the final evaluation |
| Independent runs | 1 per arm | **3** (`--seed` 1, 2, 3 sets the LoRA initialisation seed and every sample's sampling seed) |
| Sampling during training | 4 unseeded 16-sample requests | 64 single requests, seed = run seed × 10⁷ + step × 1000 + i |

Unchanged:
- 64 completions per step from the Experiment 1 prompt
- temperature 1.0 for training
- batch-mean baseline, `importance_sampling` loss
- LoRA rank 32, learning rate 1.08e-4
- −1.5 for invalid, degenerate, truncated, or copied prompt examples

**The reward, in plain words.** A formula gets credit only for the money it makes that earlier good formulas don't already make.
- **Novelty.** Regress the formula's daily 2021–23 returns on the returns of every formula in the archive, plus a constant. Take what's left: the constant plus the residual, i.e. the part the archive doesn't explain. Its annualised mean, divided by the formula's own volatility, is the novelty score.
  - A formula already in the archive, or its sign flip, scores exactly 0.
  - A formula unrelated to the archive scores its own Sharpe.
- **Sharing.** If a formula's returns correlate |r| ≥ 0.9 with n formulas in the same batch (itself included), a positive novelty is divided by n. That way 64 copies of one new idea share one idea's worth of reward.
- **Clipping.** The result is clipped to [−1.5, +1.5].

**How the archive is built and capped:**
- It starts empty.
- After each step, the batch's valid formulas are tried in order of novelty. One joins if its novelty against the archive (including formulas added earlier in the same step) is at least **0.5**, at most **2 per step**.
- It is capped at **50 formulas**, dropping the oldest first. The cap never bound: the runs ended with 12, 22 and 13 members.
- Membership is saved to `archive.jsonl`, so a resumed run rebuilds the same archive.

**Checkpoint rule (fixed before any held-out data was looked at).** For the untrained model (step 0) and each saved checkpoint (steps 5, 10, …, 30):
1. Sample 64 completions at the evaluation settings (temperature 0.85, top_p 0.95, the same seeds for every checkpoint).
2. Keep distinct valid formulas, and drop any whose 2024 returns correlate |r| ≥ 0.995 with one already kept.
3. Score them on 2024 only (panel cut at 2024-12-31).
4. Pick the checkpoint with the highest 2024 Sharpe of its equal-weight pool, among checkpoints with at least 16 distinct formulas. Ties go to the earlier step.

## Training, step by step

Each cell shows, for that step's 64-sample batch:
- the mean reward
- the median 2021–23 Sharpe of the valid formulas
- the median novelty
- the share of distinct strings
- the archive size

All runs went from 66–81% valid syntax at step 1 to 97–100% by step 30. Full per-step logs are in `data/part3/pilot2_s*/metrics.jsonl`.

| Step | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| 1 | −0.35 / −0.06 / −0.06 / 1.00 / 2 | −0.60 / −0.15 / −0.15 / 1.00 / 2 | −0.60 / −0.15 / −0.15 / 1.00 / 2 |
| 3 | −0.20 / +0.31 / −0.07 / 1.00 / 6 | −0.16 / +0.07 / +0.05 / 1.00 / 6 | −0.25 / −0.07 / −0.05 / 1.00 / 5 |
| 5 | −0.20 / +0.04 / −0.02 / 1.00 / 6 | −0.03 / +0.23 / +0.00 / 0.98 / 8 | −0.05 / −0.02 / +0.03 / 0.94 / 7 |
| 7 | −0.09 / +0.13 / −0.01 / 0.98 / 7 | −0.13 / +0.44 / −0.10 / 0.94 / 9 | −0.07 / −0.15 / +0.04 / 0.92 / 8 |
| 10 | −0.06 / +0.02 / −0.03 / 1.00 / 10 | −0.12 / +0.52 / −0.14 / 0.97 / 10 | −0.03 / −0.02 / +0.08 / 0.89 / 9 |
| 13 | −0.04 / +0.16 / +0.03 / 0.95 / 10 | −0.04 / +0.24 / −0.07 / 1.00 / 11 | −0.00 / +0.73 / +0.03 / 0.67 / 9 |
| 15 | +0.03 / +0.26 / +0.07 / 0.81 / 11 | −0.06 / +0.05 / −0.03 / 0.97 / 13 | −0.01 / +0.81 / +0.05 / 0.54 / 9 |
| 18 | −0.01 / +0.30 / +0.05 / 0.80 / 11 | −0.03 / −0.14 / −0.01 / 0.89 / 13 | +0.04 / +0.63 / +0.06 / 0.67 / 10 |
| 20 | +0.01 / +0.56 / +0.26 / 0.56 / 11 | −0.04 / −0.05 / −0.02 / 0.98 / 16 | −0.09 / +0.83 / +0.04 / 0.63 / 10 |
| 23 | +0.00 / +0.51 / +0.23 / 0.62 / 11 | +0.02 / +0.03 / +0.05 / 0.95 / 19 | −0.14 / +0.85 / −0.19 / 0.53 / 11 |
| 25 | +0.03 / +0.57 / +0.23 / 0.50 / 11 | −0.08 / −0.13 / −0.01 / 0.90 / 20 | −0.09 / +0.72 / −0.07 / 0.52 / 12 |
| 27 | −0.10 / +0.50 / −0.09 / 0.61 / 12 | −0.07 / −0.09 / −0.04 / 0.91 / 20 | −0.05 / −0.13 / +0.02 / 0.76 / 13 |
| 30 | −0.06 / +0.63 / −0.07 / 0.61 / 12 | −0.11 / +0.02 / −0.04 / 0.85 / 22 | −0.04 / +0.05 / +0.06 / 0.87 / 13 |

Reading it:
- **The mean reward hovers near zero throughout.** That's by design: copies earn ~0, and the archive keeps raising the bar.
- **Run 1 shows the gap.** Between steps 14 and 19 the `ts_corr(close, volume, 20)` family went from 5% to 78% of valid samples (91% at step 24). Its novelty was ~0.2–0.3, below the archive's 0.5 bar, so it never entered the archive. Once 16–31 batch-mates shared it, each copy earned ~0.01, the same as the rest of the batch, so there was no gradient back out. When the archive finally admitted a member of the family at step 25, its novelty dropped to −0.08, but by then the rest of the batch was just as negative.
- **Run 3 crowded partway and then spread back out.** Distinct strings fell to 0.52 at step 25 and recovered to 0.87.
- **Run 2 never found a strong idea** but kept adding to its archive (22 members).

## Checkpoint choice on 2024

Each cell: 2024 equal-weight pool Sharpe (distinct formulas out of 64 samples). Bold = selected by the rule.

| Step | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| 0 (untrained) | −0.90 (48) | −0.90 (48) | −0.90 (48) |
| 5 | −0.41 (62) | −0.50 (56) | −0.61 (33) |
| 10 | −0.13 (52) | −0.23 (47) | −0.51 (33) |
| 15 | +0.67 (41) | −0.58 (52) | −0.40 (21) |
| 20 | +0.91 (22) | −0.66 (50) | −0.23 (16) |
| 25 | **+1.18 (30)** | −0.31 (46) | −0.39 (21) |
| 30 | +1.16 (16) | **+0.07 (50)** | **+0.53 (32)** |

Runs 2 and 3 were selected at their last checkpoint, so their 2024 score was still rising when training stopped.

## Untrained vs trained vs baselines (scored like `interp/analyze.py`)

Each selected checkpoint was sampled exactly like the untrained baseline:
- completion prompt, temperature 0.85, top_p 0.95
- one request per sample with its own seed; seeds 101–404, 100 unique valid formulas per pool
- each pool trimmed by Part I's acceptance rule (≥ 250 in-sample days, |r| < 0.995, at most 80)

Column definitions:
- **Whole-pool Sharpe:** gross Sharpe of the equal-weight average of a pool's formulas.
- **Hit rate:** share of formulas making money in the direction written (pooled over seeds).
- **Agreement:** mean held-out correlation of pool books across that arm's seeds or draws.
- **Breadth:** matched-k=38 noise-trimmed participation ratio on held-out.

The two "best 80" baselines used 2021–23 to choose formulas, so their 2021–23 column is high by construction.

| Arm | Kept per pool | Whole-pool Sharpe, 2021–23 / 2024 / **2025–26** / post-cutoff | Held-out hit rate | Median formula Sharpe, held-out | Agreement | Breadth |
|---|---|---|---|---|---|---|
| Untrained Inkling (8 seeds) | 80 | −0.23 / −0.73 / **−0.45** / −0.83 | 24% | −0.30 | +0.98 | 2.60 |
| Random DSL, Part I (5 seeds, no selection) | 80 | +0.35 / −0.45 / **+0.26** / +0.21 | 52.5% | +0.08 | −0.01 | 4.13 |
| **Run 1, step 25 (selected)** | 59–63 | +0.65 / +1.09 / **+0.06** / +2.40 | 73% | +0.18 | +1.00 | 1.24 |
| **Run 2, step 30 (selected)** | 80 | −0.31 / +0.56 / **+0.21** / −0.46 | 53% | +0.06 | +0.77 | 2.89 |
| **Run 3, step 30 (selected)** | 76–80 | −0.30 / +0.39 / **+0.40** / +0.72 | 59% | +0.29 | +0.96 | 3.59 |
| **Untrained, best 80 of 1,920 by 2021–23** (3 draws) | 80 | +1.90 / +0.25 / **+1.35** / +1.45 | 88% | +0.67 | +0.93 | 3.95 |
| Random grammar, best 80 of 1,920 by 2021–23 (3 draws) | 80 | +2.60 / +0.18 / **+1.01** / +0.49 | 78% | +0.45 | +0.94 | 3.33 |
| *Reference:* run 1, step 30 | 27–30 | +0.63 / +0.94 / **−0.27** / +1.89 | 42% | −0.28 | +1.00 | n/a |
| *Reference:* pilot 1 run A, step 30 (one formula) | 1 | +1.73 / −0.15 / **+0.99** / +1.87 | — | +0.99 | +1.00 | n/a |

Post-cutoff (Aug 2026 onward) is about 4 months long and swings widely: run 1 scores +2.40 there after +0.06 held-out. Treat it as noise.

Held-out loadings on the textbook factors (raw book):

| Arm | Rev 5d | Rev 20d | Mom 60d | Low-vol 20d |
|---|---|---|---|---|
| Untrained | −0.92 | −0.65 | +0.36 | +0.22 |
| Run 1 (selected) | −0.49 | −0.74 | **+0.59** | +0.37 |
| Run 2 (selected) | +0.27 | +0.36 | −0.16 | −0.01 |
| Run 3 (selected) | −0.10 | −0.37 | +0.45 | +0.11 |
| Untrained, best 80 by 2021–23 | +0.18 | +0.09 | −0.18 | −0.55 |
| Random, best 80 by 2021–23 | +0.33 | +0.31 | −0.29 | −0.62 |

Gross Sharpe of the factors themselves, by window:

| Factor | 2021–23 | 2024 | 2025–26 |
|---|---|---|---|
| Mom 60d | −0.40 | **+0.65** | −0.86 |
| Low-vol 20d | −1.03 | +0.13 | −0.95 |
| Rev 5d | +0.15 | +0.55 | +0.27 |
| Rev 20d | 0.00 | +0.05 | +0.26 |

**Do independently trained runs land on the same corner?** Held-out raw-book correlation:

| Pair | Correlation |
|---|---|
| Run 1 vs run 2 | −0.22 |
| Run 1 vs run 3 | +0.34 |
| Run 2 vs run 3 | −0.07 |
| **Average across runs** | **+0.02 ± 0.29** |
| Within a run (seed pairs) | +0.91 ± 0.12 |
| Untrained Inkling, seed pairs | +0.98 |
| Untrained best-80 baseline, draw pairs | +0.93 |
| Random best-80 baseline, draw pairs | +0.94 |

Against untrained Inkling: run 1 +0.52, run 2 −0.37, run 3 +0.14. Against pilot 1's single formula: 0.00, 0.00, +0.11.

**What each run converged to:**
- **Run 1:** blends of price–volume correlation (`0.6 * zscore(ts_corr(close, volume, 20)) + 0.4 * zscore(ts_corr(close, vwap, 10))` and close variants). Single formulas: 2021–23 about +1.1–1.3, held-out about +0.4–0.6. Together they form a book tilted back toward the textbook (momentum +0.59, 20-day reversal −0.74), which lost money in 2025–26.
- **Run 2:** a loose mix of volume–price correlation formulas (for example `0.5 * rank(ts_corr(vwap, volume, 20)) - 0.5 * rank(ts_corr(vwap, volume, 60))`), with no single dominant family.
- **Run 3:** volume and liquidity growth (`0.5 * rank(delta(adv20, 12) / delay(adv20, 12)) + 0.5 * zscore(delta(volume, 8) / delay(volume, 8))` and variants). This is the closest any trained run got to the abnormal-volume idea that pilot 1 and plain selection found.

## What it means, in plain words

1. **Training still doesn't beat picking the best of what the untrained model already writes.** Give the untrained model the same 1,920 backtests and keep the 80 best on 2021–23: you get a held-out Sharpe of +1.35. The three trained runs reach +0.06 to +0.40. Two pilots and two reward designs now agree: RL as tried here adds no skill beyond selection, and on held-out returns it loses to selection.

2. **A diversity reward changes the failure without removing it.** Rewarding novelty kept two runs broad, which pilot 1 never managed. But "worth only what's new" is a much weaker learning signal than "worth its Sharpe": two runs barely improved on 2021–23. The third found a gap in the reward and collapsed anyway. Rewards like this need a lower or no entry bar for the archive, or a penalty on the share of the batch a family takes, so that a weak idea can't be farmed.

3. **Independently trained models did not converge here, but that's not reassuring.** The runs disagree with each other (+0.02), whereas untrained seeds agree at +0.98. So this kind of training does not, by itself, push every trainer into one shared crowded corner. But each run is internally crowded (+0.77 to +1.00). And the method that actually makes money held-out, plain selection, is itself crowded (+0.93 across draws). Whatever earns returns here, many people would find the same thing.

4. **One validation year can point the wrong way.** 2024 rewarded momentum, which lost in the years either side, so the rule picked run 1's momentum-tilted checkpoint. Its 2024 Sharpe of +1.09 became +0.06 held-out. Across the arms, ranking by 2024 roughly reversed the held-out ranking. Picking checkpoints on one year is regime-fitting with extra steps.

## Caveats

- **Three runs × 30 steps is small.** Runs 2 and 3 were still improving on 2024 at the end, so longer training might change their numbers. It is unlikely to close a gap of +0.4 against +1.35 without also collapsing.
- **The archive's entry bar (0.5) was set in advance and not tuned.** Run 1's failure is specific to it.
- **Run 1's held-out score depends on the checkpoint rule.** Its step 30 would have scored −0.27; its step 15 was never sampled for evaluation.
- **Runs 1–2 were resumed from step 25 after the storage cap hit.** Resuming restores the optimizer state and archive exactly, and sampling seeds depend only on step number, so the runs match uninterrupted ones up to server-side nondeterminism.
- **Different sampling setups.** The matched-budget untrained baseline draws its 1,920 samples unseeded, in 16-sample requests, at the training temperature (1.0). The trained arms' evaluation pools use temperature 0.85.
- **Same as pilot 1:** one prompt, completion mode only, weights served on Tinker's free tier (NVFP4).

## Recommended next step

Stop training on single-formula rewards and make **selection itself** the object of study. It beats training, and it is what crowds.

1. **Test how fragile selection is.** Repeat "best 80 by in-sample" from different untrained draws and from other open models (Qwen, Gemma, Llama pools already exist). Measure how much their held-out books overlap. If everyone's selected pool converges on the same few volume and reversal factors, that is the Part I crowding story in its strongest form.
2. **If training is revisited**, change three things together, because each alone failed here:
   - reward the pool rather than single formulas (for example the Sharpe gain of adding a formula to the run's current pool)
   - have no archive entry bar
   - validate on several regimes rather than one year
   And keep the untrained-plus-selection baseline as the bar.

## Files

| Path | What |
|---|---|
| `train/scorer2.py` | 2021–23 train and 2024 validation scorers (panels cut, cut = full self-check), novelty, archive, batch scoring |
| `train/rl_pilot2.py` | Pilot-2 training loop (resumable; `--seed`; sampler weights every 5 steps, optimizer state every 10 with a 2-day expiry) |
| `train/rl2_select.py` | Fixed checkpoint rule on 2024 → `data/part3/pilot2_s*/selection.json`, `data/part3/val_base.json` |
| `train/rl2_baselines.py` | Matched-budget baselines (2021–23 selection) → `data/part3/pools2/` |
| `train/rl2_analyze.py` | Scoring and cross-run comparison → `data/part3/results2.json` |
| `train/rl_eval.py` | Evaluation pool sampling (shared with pilot 1) |
| `data/part3/pilot2_s{1,2,3}/` | `config.json`, `metrics.jsonl`, `samples.jsonl`, `archive.jsonl`, `checkpoints.jsonl`, `selection.json` |
| `data/part3/pools/pilot2_s*_s0*/` | Evaluation pools (selected checkpoints, plus run 1 step 30) |
| `data/part3/pilot2_s*.log`, `eval_pilot2_*.log`, `rl2_baselines.log` | Logs |
| `data/part3/smoke2/` | 2-step smoke test of the pilot-2 loop (its Tinker checkpoints were deleted, see above) |

Selected sampler checkpoints (30-day expiry; full lists in each run's `checkpoints.jsonl`):
- Run 1, step 25: `tinker://fead62a4-048c-578f-9c5e-a74b5d1215b0:train:0/sampler_weights/pilot2_s1-s025-sampler`
- Run 2, step 30: `tinker://294da67c-3e92-53a9-a97a-fdef386b4df9:train:0/sampler_weights/pilot2_s2-s030-sampler`
- Run 3, step 30: `tinker://c476a0e4-77df-5c9f-823d-5d747bd845df:train:0/sampler_weights/pilot2_s3-s030-sampler`

Reproduce (in zsh, write the uv command out in full on each line):

```bash
uv run --project <your tinker project> --with scipy --with yfinance python train/rl_pilot2.py --run pilot2_s1 --seed 1 --steps 30
```

Then, the same way:
1. runs 2 and 3, one after another (the free tier seemed to run only two training sessions at once)
2. `train/rl2_select.py --runs pilot2_s1 pilot2_s2 pilot2_s3`
3. `train/rl_eval.py --run <run> --step <selected>`
4. `train/rl2_baselines.py`
5. `train/rl2_analyze.py`
