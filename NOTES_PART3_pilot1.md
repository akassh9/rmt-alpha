# RL pilot: training Inkling 2 Mini to write formulas that score well

*Part III of `rmt-alpha`, run 2026-12-07 on Tinker's free tier (`thinkingmachines/Inkling-2-Mini:peft:65536:free`). Two 30-step training runs took about 16 and 18 minutes. Sampling the evaluation pools took about 1.5 minutes per checkpoint. Cost: $0.*

## The short version

- **Training moves the prior; prompting and steering didn't.** Within about 10 steps the model stopped writing the textbook book. Its 5-day-reversal loading went from −0.92 to about +0.2, and its momentum and low-vol tilts went to roughly zero. But the reward paid directly for that move: the textbook book lost money in-sample (2021–24).
- **Training doesn't remove crowding. It moves the crowd.** The trained model's seeds still agree at +0.97 to +1.00, against +0.98 untrained. By step 30, run A writes one formula over and over: 4 distinct strings in 400 tries per seed, and one distinct return stream.
- **Held-out looks good, but it rests on one bet, and you get the same result without training.** Run A's formula earned a Sharpe of +1.32 in-sample and +0.99 held-out (2025–26). But the untrained model's own formulas, filtered to the best 80 in-sample, do just as well held-out (whole-pool Sharpe +1.25 vs +1.23) with more breadth. **This pilot shows no evidence that training adds skill beyond simple selection.**
- **Overfitting appears as soon as search pressure rises.** Run B added an anti-crowding penalty, which made it explore more. It reached the highest in-sample Sharpe of any trained arm (+1.87 whole-pool) and the lowest held-out (+0.33), and post-cutoff it is flat (+0.02). Random search shows the same pattern: the single best of 1,920 random formulas (in-sample ~1.9) averages −0.17 held-out.

## What was trained, and how

**In plain words.** Reinforcement learning (RL) here works like this: ask the model for 64 formulas, backtest each on 2021–24, and nudge the model toward the ones that scored above the batch average and away from the ones below. Repeat 30 times. Only a small add-on to the model is trained (a LoRA adapter); the base weights stay fixed.

| Setting | Value | Why |
|---|---|---|
| Prompt | Experiment 1's completion prompt (4 example formulas, then `5: `) | Short answers (~50 tokens), the same prompt as the untrained baseline |
| Samples per step | 64 (4 requests × 16, unseeded) | There is one prompt, so all 64 form one group. The baseline is the batch mean (GRPO-style). |
| Reward | In-sample gross Sharpe of the formula as written, clipped to [−1.5, +1.5] | Reward = the Part I backtest on in-sample data only |
| Broken formula | −1.5 (invalid DSL, eval error, < 250 active days, constant book, or a verbatim copy of a prompt example) | Copies are also rejected at evaluation |
| No peeking | `train/scorer.py` cuts the price panel at 2024-12-31 before evaluating anything | Held-out and post-cutoff prices can't reach the reward. Checked: in-sample Sharpes on the cut panel match the full panel exactly. |
| Loss | `importance_sampling` with the sampler's token log-probs | Tinker's built-in policy-gradient loss |
| Sampling for training | temperature 1.0, top_p 1.0 | So the sampler's log-probs are the policy's own. Evaluation uses Experiment 1's 0.85 / 0.95. |
| LoRA rank, learning rate | 32; 1.08e-4 = 0.2 × `get_lr` (5.4e-4) | Tinker's guidance: RL works best at 0.1–0.4× the SFT learning rate |
| Run A | Reward as above | The plain question: what does "score well in-sample" do? |
| Run B | Reward − 2 × max(0, max \|r\| to another formula in the batch − 0.7), on in-sample daily returns | Does a crowding penalty prevent collapse? |
| Steps | 30 each; checkpoints at steps 10, 20, 30 | |

Truncated samples (no newline within 72 tokens) are dropped from the update.

## Reward per step

"Distinct" is the share of valid formulas in the batch that are different strings. "Crowding" is the mean, over formulas, of each one's highest |correlation| with another formula in the same batch (in-sample daily returns). Run B's reward includes its penalty, so its reward sits below its Sharpe.

| Step | A: reward | A: valid | A: distinct | A: median IS Sharpe | A: crowding | B: reward | B: valid | B: distinct | B: median IS Sharpe | B: crowding |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | −0.46 | 0.73 | 0.98 | −0.20 | 0.83 | −0.62 | 0.73 | 0.98 | −0.20 | 0.81 |
| 2 | −0.24 | 0.81 | 1.00 | −0.03 | 0.80 | −0.55 | 0.83 | 1.00 | −0.12 | 0.83 |
| 3 | −0.20 | 0.92 | 1.00 | −0.12 | 0.83 | −0.54 | 0.89 | 1.00 | −0.14 | 0.85 |
| 4 | +0.02 | 0.97 | 1.00 | +0.11 | 0.85 | −0.30 | 0.95 | 1.00 | +0.06 | 0.83 |
| 5 | +0.03 | 0.97 | 1.00 | +0.07 | 0.86 | −0.21 | 0.91 | 1.00 | +0.32 | 0.79 |
| 6 | +0.10 | 0.92 | 0.98 | +0.27 | 0.89 | −0.05 | 0.95 | 0.98 | +0.51 | 0.85 |
| 7 | +0.39 | 0.98 | 0.97 | +0.53 | 0.90 | −0.29 | 0.91 | 1.00 | +0.12 | 0.82 |
| 8 | +0.58 | 1.00 | 1.00 | +0.73 | 0.93 | +0.08 | 0.97 | 1.00 | +0.42 | 0.81 |
| 9 | +0.81 | 1.00 | 0.91 | +1.03 | 0.93 | +0.03 | 0.95 | 1.00 | +0.36 | 0.82 |
| 10 | +0.88 | 0.98 | 0.86 | +1.03 | 0.96 | +0.04 | 0.94 | 1.00 | +0.58 | 0.85 |
| 11 | +0.86 | 0.98 | 0.89 | +1.03 | 0.93 | +0.04 | 0.91 | 1.00 | +0.68 | 0.83 |
| 12 | +1.02 | 1.00 | 0.73 | +1.13 | 0.97 | +0.26 | 0.95 | 1.00 | +0.88 | 0.87 |
| 13 | +1.00 | 1.00 | 0.61 | +1.03 | 0.99 | +0.43 | 0.97 | 1.00 | +1.03 | 0.90 |
| 14 | +1.05 | 0.98 | 0.56 | +1.19 | 0.99 | +0.49 | 0.97 | 0.92 | +1.09 | 0.91 |
| 15 | +1.09 | 1.00 | 0.53 | +1.19 | 0.99 | +0.61 | 0.98 | 0.97 | +1.23 | 0.92 |
| 16 | +1.14 | 1.00 | 0.41 | +1.19 | 0.99 | +0.53 | 0.98 | 0.97 | +1.23 | 0.94 |
| 17 | +1.15 | 1.00 | 0.27 | +1.19 | 0.98 | +0.64 | 1.00 | 0.91 | +1.23 | 0.95 |
| 18 | +1.17 | 1.00 | 0.25 | +1.19 | 1.00 | +0.64 | 0.95 | 0.92 | +1.26 | 0.95 |
| 19 | +1.13 | 0.98 | 0.13 | +1.19 | 0.99 | +0.66 | 0.97 | 0.77 | +1.28 | 0.95 |
| 20 | +1.19 | 1.00 | 0.09 | +1.19 | 0.99 | +0.79 | 0.98 | 0.71 | +1.42 | 0.98 |
| 21 | +1.20 | 1.00 | 0.09 | +1.19 | 1.00 | +0.86 | 1.00 | 0.56 | +1.49 | 0.97 |
| 22 | +1.19 | 1.00 | 0.12 | +1.20 | 1.00 | +0.86 | 1.00 | 0.42 | +1.49 | 1.00 |
| 23 | +1.20 | 1.00 | 0.14 | +1.20 | 1.00 | +0.85 | 0.98 | 0.43 | +1.49 | 0.98 |
| 24 | +1.19 | 1.00 | 0.17 | +1.20 | 1.00 | +0.90 | 1.00 | 0.38 | +1.49 | 0.99 |
| 25 | +1.31 | 1.00 | 0.12 | +1.32 | 1.00 | +0.90 | 1.00 | 0.44 | +1.53 | 0.99 |
| 26 | +1.32 | 1.00 | 0.09 | +1.32 | 1.00 | +0.91 | 1.00 | 0.45 | +1.55 | 0.99 |
| 27 | +1.32 | 1.00 | 0.09 | +1.32 | 1.00 | +0.91 | 1.00 | 0.38 | +1.55 | 0.99 |
| 28 | +1.32 | 1.00 | 0.08 | +1.32 | 1.00 | +0.90 | 1.00 | 0.36 | +1.58 | 1.00 |
| 29 | +1.32 | 1.00 | 0.09 | +1.32 | 1.00 | +0.91 | 1.00 | 0.39 | +1.62 | 0.99 |
| 30 | +1.32 | 1.00 | 0.08 | +1.32 | 1.00 | +0.91 | 1.00 | 0.41 | +1.64 | 0.99 |

Reading it:
- Both runs learn quickly: valid syntax goes from 73% to ~100% by step 4–8, and median in-sample Sharpe goes from −0.20 to above +1.0 by step 9 (A) or 13 (B).
- Then they collapse. In run A, distinct formulas fall from ~100% to under 10% after step 19; by then nearly every sample is the same formula. The anti-crowding penalty in run B slows the collapse by about 5 steps but doesn't stop it (crowding 0.99, 41% distinct strings at step 30).

## Untrained vs trained (scored exactly like `interp/analyze.py`)

Each checkpoint was sampled exactly like the untrained baseline:
- completion prompt, temperature 0.85, top_p 0.95
- one request per sample with its own seed; seeds 101–404 (r1–r4)
- up to 400 samples per seed, 100 unique valid formulas per pool
- each pool trimmed by Part I's acceptance rule (≥ 250 in-sample days, |r| < 0.995 to an already-kept formula, at most 80)

The two "best 80 by in-sample Sharpe" rows are the matched-budget baselines: the same in-sample information, used with no training.

**Column definitions:**
- **Hit rate:** share of formulas that made money in the direction written. The textbook-loading definition is Part I's.
- **Whole-pool Sharpe:** Sharpe of the equal-weight average of a pool's formulas, i.e. trading the whole pool.
- **Seed agreement:** mean held-out correlation of the pool books across seed pairs.
- **Breadth:** matched-k=38 noise-trimmed participation ratio, held-out. It needs ≥ 38 formulas, so it is n/a for the collapsed pools.

| Arm | Formulas kept per seed | IS hit rate | Held-out hit rate | Median formula Sharpe, IS → held-out | Whole-pool Sharpe, IS → held-out | Seed agreement | Breadth |
|---|---|---|---|---|---|---|---|
| Untrained Inkling (8 seeds) | 80 | 30% | 24% | −0.20 → −0.30 | −0.32 → −0.45 | +0.98 | 2.60 |
| Random DSL, Part I (5 seeds, no selection) | 80 | 52% | 52.5% | +0.05 → +0.08 | +0.18 → +0.26 | −0.01 | 4.13 |
| **Run A, step 10** (4 seeds) | 28–32 | 99% | 98% | +1.00 → +0.85 | +1.26 → +1.23 | +0.98 | n/a |
| **Run A, step 30** | **1** | 100% | 100% | +1.32 → +0.99 | +1.32 → +0.99 | +1.00 | n/a |
| **Run B, step 10** | 80 | 90% | 77% | +0.90 → +0.37 | +1.57 → +0.76 | +0.97 | 3.63 |
| **Run B, step 30** | 13 | 100% | 85% | +1.66 → +0.38 | +1.87 → **+0.33** | +1.00 | n/a |
| Random grammar, best 80 of 1,920 by IS (4 seeds) | 80 | 100% | 77% | +1.08 → +0.40 | +2.41 → +0.89 | +0.95 | 3.48 |
| Untrained Inkling, best 80 of its 800 by IS (1 pool) | 80 | 100% | 76% | +0.58 → +0.53 | +1.34 → +1.25 | — | 3.61 |

Held-out loadings on the textbook factors (raw book), and how much each pool still resembles the prompt's examples:

| Arm | Rev 5d | Rev 20d | Mom 60d | Low-vol 20d | Mean max \|r\| to prompt examples |
|---|---|---|---|---|---|
| Untrained | −0.92 | −0.65 | +0.36 | +0.22 | 0.67 |
| Run A, step 10 | +0.17 | +0.01 | −0.06 | −0.06 | 0.48 |
| Run A, step 30 | +0.19 | +0.03 | −0.12 | +0.14 | 0.51 |
| Run B, step 10 | −0.13 | −0.19 | +0.09 | −0.21 | 0.61 |
| Run B, step 30 | +0.19 | +0.05 | −0.14 | −0.19 | 0.23 |
| Random best 80 of 1,920 | +0.33 | +0.27 | −0.25 | −0.54 | 0.31 |
| Untrained, best 80 by IS | −0.19 | −0.29 | +0.08 | −0.49 | 0.46 |

For context, the textbook factors themselves (gross Sharpe, in-sample → held-out):

| Factor | IS → held-out Sharpe |
|---|---|
| Mom 60d | −0.25 → −0.86 |
| Low-vol 20d | −0.78 → −0.95 |
| Rev 5d | +0.20 → +0.27 |
| Rev 20d | +0.06 → +0.26 |

The prior lost money in both windows, so moving away from it pays in both.

How the trained books relate (held-out book correlation):

| Pair | Correlation |
|---|---|
| Run A step 30 vs untrained | −0.25 |
| Run B step 30 vs untrained | −0.10 |
| Run A step 30 vs run B step 30 | +0.43 |

**What it converged to.**
- **Run A, every seed:** `0.5 * rank(vwap - close) + 0.5 * rank(log(volume / (adv20 + 1e-6)))`. This is the prompt's 3rd example (abnormal volume; IS +1.02, held-out +0.35 on its own) plus a "closed below VWAP" term (`rank(vwap / close)`: IS +0.50, held-out +0.70).
- **Run B:** abnormal volume plus `abs(close - open)` scaled by the day's range or price. In-sample Sharpe reaches up to +1.86, but held-out ranges from −0.08 to +0.74 across near-identical variants. That is the signature of fitting noise.

Post-cutoff (Aug 2026 onward, about 4 months, so noisy) whole-pool Sharpe:

| Arm | Post-cutoff Sharpe |
|---|---|
| Untrained | −0.83 |
| Run A, step 10 | +1.73 |
| Run A, step 30 | +1.87 |
| Run B, step 10 | +1.30 |
| Run B, step 30 | +0.02 |
| Random best 80 | +0.87 |
| Untrained best 80 | +1.81 |

## What it means, in plain words

1. **The prior is easy to move once the reward is the backtest.** Prompting ("don't propose momentum") and activation steering both pulled models *toward* the textbook book. Ten RL steps pushed Inkling clean off it. The reason is that in 2021–24 the textbook book lost money, so the reward punished it directly. That says the prior is a default, not a hard limit. It doesn't say the model now understands markets.

2. **RL finds a new crowded corner, not breadth.** Rewarding single formulas on their own Sharpe tells the model "find the one best formula and write it every time." That is exactly what happened: run A ends at one return stream, and its seeds agree at +1.00. If several funds trained this way on the same data, they would plausibly land in the same corner. Whether *independently trained* models converge to the same corner is untested here: there was one training run per arm, and the 4 evaluation seeds sample from the same trained model.

3. **The held-out gain is real for this one factor, but it isn't evidence of skill.**
   - Run A's 98–100% held-out hit rate counts one bet many times.
   - The bet happened to keep working in 2025–26: abnormal volume plus a VWAP gap is a known short-horizon liquidity/reversal effect.
   - Simply keeping the untrained model's best in-sample formulas matches it on held-out (+1.25 vs +1.23 whole-pool) with breadth 3.61. Training added collapse on top of what selection already gave.

4. **More search means more overfitting.**
   - The penalty in run B made the model try more variants, which pushed in-sample Sharpe higher. Held-out fell to about a quarter of in-sample (+1.87 → +0.33), and post-cutoff went flat.
   - Random search at the same budget shows the same pattern: its best single formulas (in-sample ~1.9) average −0.17 held-out.
   - So in-sample Sharpe alone is a reward that RL will over-optimize.

## Caveats

- **One training run per arm.** The 4 evaluation seeds are sampling seeds from the same trained model, so their seed agreement measures how deterministic that model is, not whether training is reproducible.
- **Checkpoint choice wasn't pre-registered.** Step 10 was evaluated because it was the first saved checkpoint, and both step 10 and step 30 are reported. A real run should pick its checkpoint on a validation year inside 2021–24, never on 2025–26.
- **One prompt, completion mode only.** The chat arm (~1,300 reasoning tokens per answer) wasn't trained.
- **Training and evaluation sample at different temperatures** (1.0 vs 0.85). This is standard, and it slightly understates collapse during training.
- **Weights are served by Tinker's free tier** (NVFP4), as in the untrained baseline.
- **Run A's held-out success depends on one factor in one two-year window.** It's not enough to tell skill from luck.

## Recommended next step

Run a second pilot that changes the reward rather than scaling this one up. Scaling the current reward only makes collapse and overfitting faster.

1. **Hold out a validation year inside in-sample.** Reward on 2021–23, pick the checkpoint by 2024 Sharpe, and leave 2025–26 untouched until the end.
2. **Reward pools, not formulas.** Score each formula by what it adds to a running archive of earlier high-reward formulas (novelty-archive reward), for example its Sharpe after regressing out the archive's returns. This targets collapse directly. Run B's batch penalty was too weak and pushed toward overfitting.
3. **Use 3 independent training seeds per arm.** This tests the Part I question: do independently trained models converge on the same corner?
4. **Judge against the untrained-model-plus-in-sample-filter baseline at matched backtest budget** (the last row of the comparison table). That is the bar training has to beat. Random DSL is too easy a bar.

## Files

| Path | What |
|---|---|
| `train/scorer.py` | In-sample-only reward (panel cut at 2024-12-31), with a self-check that cut and full panels agree |
| `train/rl_pilot.py` | RL loop (resumable: re-run the same `--run` to continue from the last saved state) |
| `train/rl_eval.py` | Samples Experiment-1-style pools from a checkpoint, reusing `interp.tinker_exp1.generate_arm` |
| `train/rl_analyze.py` | Scores pools like `interp/analyze.py`, compares with untrained and Random DSL → `data/part3/results.json` |
| `train/budget_baselines.py` | Matched-budget "best 80 by in-sample Sharpe" baselines → `data/part3/budget_baselines.json` |
| `train/step_table.py` | Per-step markdown table from `metrics.jsonl` |
| `data/part3/pilot_{a,b}/` | `config.json`, `metrics.jsonl` (per step), `samples.jsonl` (every formula and its reward), `checkpoints.jsonl` |
| `data/part3/pools/pilot_{a,b}_s{010,030}/` | Evaluation pools, same JSON format as `data/part2/exp1/` |
| `data/part3/*.log` | Training and eval logs |
| `data/part3/smoke/` | 2-step smoke test (32 samples per step), not used in results |

Final checkpoints (30-day TTL):
- Run A state: `tinker://517b17b0-efb0-5946-83f5-53771d012a82:train:0/weights/pilot_a-s030`
- Run A sampler: `.../sampler_weights/pilot_a-s030-sampler`
- Run B state: `tinker://bdd88ff9-8602-51e7-93df-ae08320a4b67:train:0/weights/pilot_b-s030`
- Run B sampler: `.../sampler_weights/pilot_b-s030-sampler`
- Steps 10 and 20 are listed in each run's `checkpoints.jsonl`.

Reproduce (environment: an environment with `tinker`, `tinker-cookbook` and `requirements.txt`, e.g. `uv run --project <your tinker project> --with scipy --with yfinance python`):

```bash
U="$HOME/.local/bin/uv run --project <your tinker project> --with scipy --with yfinance python"
$U train/rl_pilot.py --run pilot_a --steps 30
$U train/rl_pilot.py --run pilot_b --steps 30 --crowd-lam 2.0
$U train/rl_eval.py --run pilot_a --step 30      # and --step 10, and the same for pilot_b
$U train/rl_analyze.py
$U train/budget_baselines.py
```

In zsh, run the commands with the uv command written out in full, not through `$U`: zsh doesn't split variables into words.
