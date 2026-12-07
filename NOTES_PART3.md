# Part III: Can training move the prior?

*Run 2026-12-07 on Thinking Machines' Tinker service (free tier, `thinkingmachines/Inkling-2-Mini:peft:65536:free`), cost $0. Part II's results are in [NOTES_PART2.md](NOTES_PART2.md).*

Part II found that Inkling 2 Mini, untrained, is the most textbook and most crowded open model tested. Prompting and activation steering only pushed models *toward* the textbook book. Part III asks whether training on the backtest itself can do better. Two reinforcement-learning (RL) pilots fine-tune a LoRA adapter on Inkling 2 Mini, then sample new pools and score them exactly like Part II.

Full write-ups:
- **[NOTES_PART3_pilot1.md](NOTES_PART3_pilot1.md)** — reward = in-sample Sharpe (run A), plus a variant with a within-batch crowding penalty (run B).
- **[NOTES_PART3_pilot2.md](NOTES_PART3_pilot2.md)** — reward = novelty against an archive of earlier good formulas; 2024 held back as a validation year to choose the checkpoint; three independent training runs.

## Headline

**Training moves the prior easily, but it does not beat simply keeping the untrained model's best in-sample formulas.**

| Held-out (2025–26), whole-pool gross Sharpe | Sharpe | Hit rate | Seed agreement | Breadth |
|---|---|---|---|---|
| Untrained Inkling 2 Mini (completion, 8 seeds) | −0.45 | 24% | +0.98 | 2.60 |
| Random DSL (Part I, 5 seeds, no selection) | +0.26 | 52.5% | −0.01 | 4.13 |
| Pilot 1, run A, step 30 (reward = IS Sharpe, 2021–24) | +0.99 | 100% (1 formula) | +1.00 | n/a |
| Pilot 1, run B, step 30 (+ crowding penalty) | +0.33 | 85% | +1.00 | n/a |
| Untrained, best 80 of its 800 by 2021–24 Sharpe | +1.25 | 76% | — | 3.61 |
| Pilot 2, three runs, selected on 2024 (reward = novelty, 2021–23) | +0.06 / +0.21 / +0.40 | 53–73% | +0.77 to +1.00 | 1.24–3.59 |
| Untrained, best 80 of 1,920 by 2021–23 Sharpe (3 draws) | **+1.35** | 88% | +0.93 | 3.95 |
| Random grammar, best 80 of 1,920 by 2021–23 Sharpe (3 draws) | +1.01 | 78% | +0.94 | 3.33 |

- **The prior is a default, not a limit.** About ten RL steps took Inkling's 5-day-reversal loading from −0.92 to about +0.2. The textbook book lost money in-sample, so the reward punished it directly.
- **Rewarding single formulas on their own Sharpe moves the crowd rather than removing it.** Pilot 1's run A ends writing one formula (abnormal volume plus a close-below-VWAP term) on every seed.
- **A novelty reward mostly prevents that collapse but learns much more slowly.** Two of pilot 2's three runs stayed broad (breadth 2.89 and 3.59); the third farmed a weak idea that sat just below the archive's entry bar.
- **Independently trained runs did not converge** (cross-run held-out book correlation +0.02 ± 0.29), but the method that earns the most held-out, plain in-sample selection, is itself crowded (+0.93 across draws).
- **Search pressure overfits.** Pilot 1's run B reached the highest in-sample Sharpe (+1.87) and kept only +0.33 held-out. In pilot 2 the 2024 validation year favoured momentum, which lost in the years either side, so the rule picked the worst held-out checkpoint.

## Caveats

- Two small pilots: 30 steps per run, one prompt, completion mode only. Pilot 1 has one training run per arm; pilot 2 has three.
- Pilot 1's checkpoints were not chosen by a pre-registered rule (steps 10 and 30 are both reported). Pilot 2's were, on 2024.
- The matched-budget "best 80" baselines draw their candidates unseeded at the training temperature (1.0); trained arms are evaluated at 0.85, like Part II.
- Weights are served on Tinker's free tier (NVFP4). Inkling 2 Mini was released in November 2026 and may have seen part of the held-out window in pretraining.
- 16 intermediate checkpoints were deleted to stay under the free plan's 100 GB storage cap (listed in pilot 2's notes). Every sampler checkpoint used for evaluation was kept.

## Code and data

| Path | What |
|---|---|
| `train/scorer.py`, `train/scorer2.py` | In-sample-only rewards (pilot 1: panel cut at 2024-12-31; pilot 2: cut at 2023, novelty archive), each with a cut-vs-full self-check |
| `train/rl_pilot.py`, `train/rl_pilot2.py` | RL loops (importance-sampling loss, batch-mean baseline, LoRA rank 32), resumable |
| `train/rl2_select.py` | Pilot 2's fixed checkpoint rule on 2024 |
| `train/rl_eval.py` | Samples Part-II-style pools from a checkpoint with `interp.tinker_exp1.generate_arm` |
| `train/budget_baselines.py`, `train/rl2_baselines.py` | Matched-budget "best 80 by in-sample Sharpe" baselines |
| `train/rl_analyze.py`, `train/rl2_analyze.py` | Scoring like `interp/analyze.py` → `data/part3/results.json`, `data/part3/results2.json` |
| `data/part3/pilot_{a,b}/`, `data/part3/pilot2_s{1,2,3}/` | Per-run config, per-step metrics, every sampled formula and its reward, archive, checkpoints, selection |
| `data/part3/pools/`, `data/part3/pools2/` | Evaluation and baseline pools, same JSON format as `data/part2/exp1/` |
| `data/part3/*.log` | Training and evaluation logs |

Re-scoring needs only this repo's environment (no Tinker): `.venv/bin/python train/rl_analyze.py` and `.venv/bin/python train/rl2_analyze.py`. Training and sampling need `tinker` and `tinker-cookbook` (and a Tinker API key); the exact commands are in each pilot's notes.
