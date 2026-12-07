# Same Brain, Same Book (`rmt-alpha`)

> **Headline:** Frontier models across three separate labs — Anthropic (Claude 5.5), Google (Gemini 4), and OpenAI (GPT-6) — converge on the same few factors and the same textbook directions before seeing a single day of market data, even when stripped of factor hints in a minimal-prompt ablation. None show detectable direction skill over random formulas. Once you backtest, everyone crowds anyway — and forcing orthogonality, with or without an LLM in the loop, was the only thing that widened the set of independent bets, modestly.
>
> **Part II:** in open-weight models (Qwen3-8B, Llama-3.1-8B, Gemma-4-12B), the same textbook direction is already present in *base* models and survives sign-flipped prompt examples, so it comes from pretraining. Post-training adds collapse (the same book every run), not the direction. Inkling 2 Mini, run on Thinking Machines' Tinker service, is the most textbook and most crowded open model tested (seed agreement `+0.98`, inside the frontier range). See [NOTES_PART2.md](NOTES_PART2.md).
>
> **Part III:** reinforcement learning on Inkling 2 Mini (Tinker, free tier) moves the textbook prior within ~10 steps, but it does not beat simply keeping the untrained model's best in-sample formulas: held-out Sharpe `+0.06` to `+0.99` for trained arms against `+1.25`/`+1.35` for selection alone. Rewarding single formulas on their Sharpe collapses the model onto one formula; a novelty reward mostly prevents that but learns slowly. See [NOTES_PART3.md](NOTES_PART3.md).

## Part I

Empirical Random Matrix Theory (Marchenko–Pastur + empirical date-shuffle null), direction-skill, and cross-lab crowding study of AI-generated daily cross-sectional US equity signals across **36 pools (~2,724 real-data signals)**:
- **Controls:** Gaussian i.i.d. null (`P=80`), Random DSL grammar (`5` seeds × `80`), Random + Ortho (`5` seeds × `80`, `|r| < 0.35`), WorldQuant Alpha101 (`44` valid formulas).
- **Anthropic Claude 5.5:** Haiku (`×3`), Sonnet (`×2`), Opus (`×1`), plus Haiku Orthogonal Harness (`×3`, `|r| < 0.35`).
- **Google Gemini 4:** Hydrogen (`×2`), Neon (`×2`), Carbon (`×2`) at uniform `thinkingLevel: "LOW"`, plus `Carbon MEDIUM` (`×2`, ~10.3k thinking tokens/call) reasoning ablation.
- **OpenAI GPT-6:** Luna (`×2`), Terra (`×2`), Sol (`×1`).
- **3-Lab Minimal-Prompt Ablation:** Haiku, Hydrogen, and Luna (`×1` each) with zero factor mechanism hints and no `family` field in the schema.

See **[paper/same_brain_same_book.pdf](paper/same_brain_same_book.pdf)** ([LaTeX source](paper/same_brain_same_book.tex)) for the paper (v2 adds Part II as Section 4; v3 adds Part III as Section 5), **[NOTES.md](NOTES.md)** for Part I's full tables, model-card cutoff citations, reasoning-token logs, statistical tests, and caveats.

## Key Results (Summary)
- **Universal pre-data cross-lab crowding:** Before any backtest, Anthropic, Google, and OpenAI converge onto **`+0.51` to `+0.94`** raw book correlation (`0.93–0.99` PC1 correlation) vs. `-0.01 ± 0.19` for Random DSL — driven by a shared textbook prior (`+0.51–0.84` on 60d momentum, `+0.23–0.75` on low-volatility, `-0.13` to `-0.83` on 20d reversal).
- **Survives stripping factor hints:** Removing all mechanism names and the `family` field in the minimal-prompt ablation *raised* PC1 concentration (`31.8–37.7%`) and preserved `+0.51–0.81` cross-lab raw correlation (`0.98–0.99` PC1).
- **Adding ~10k reasoning tokens doesn't de-crowd:** `Gemini Carbon MEDIUM` (`10,337` thoughts/call) vs. `Carbon LOW` (`0` thoughts/call) stayed `+0.84–0.91` raw-correlated (`3.51` vs. `3.47` trimmed PR; `48.1%` vs. `46.9%` direction hit rate).
- **Zero detectable positive direction skill:** Every AI pool across all three labs sits at or below Random DSL's `52.5%` held-out sign hit rate (vs. `86.4%` for published Alpha101).
- **The `|r| < 0.35` filter drives breadth, at a cost in return per trade:** `Haiku + Ortho` (`4.81 ± 0.41` matched `k=38` trimmed PR) matches `Random + Ortho` (`4.67 ± 0.26`, Welch `p = 0.63`). Across all 36 pools, none clears 5 bps/side net on our pre-declared headline portfolio (`Smoothed EW, α = 0.2, IS-sign-aligned`).

## Part II: where the shared prior comes from

Open-weight models on one Colab A100 (Inkling 2 Mini on Tinker's free tier instead, since it didn't fit), backtested on Part I's exact panel with Part I's code. Full tables, controls and caveats in **[NOTES_PART2.md](NOTES_PART2.md)**.

- **Experiment 1, base vs instruct:** the same 4-example completion prompt (no chat template) for base and instruct weights, plus instruct in chat mode; 8 seeds per arm, 100 unique valid formulas per pool.
  - Gemma-4-12B base leans momentum `+0.44 ± 0.07` and 20d reversal `−0.65 ± 0.09`; Llama-3.1-8B base `+0.39` / `−0.41`. Llama instruct's book on the same prompt correlates with base's (`+0.50`) as closely as two base seeds do (`+0.55`).
  - **Imitation control:** flipping the signs of the prompt's momentum and reversal examples leaves base models' books unchanged (Gemma orig-vs-flip `+0.80`, seed agreement `+0.76`).
  - **Post-training adds collapse:** instruct models in chat mode give nearly the same book every seed (Gemma `+0.95`) and repeat `35–47%` of formulas, without leaning harder toward the textbook factors.
  - **Inkling 2 Mini (instruct only; no public base):** the strongest textbook book of any open model (momentum `+0.36`, 20d reversal `−0.65`, 5d reversal `−0.92` in completion mode), seed agreement `+0.98` completion / `+0.91` chat, and the lowest breadth (`2.60` / `3.21`). In chat it repeats no formula string across 800 samples yet lands on the same book every seed, so duplicate counts understate collapse. Its chat arm reasons ~1,300 tokens per answer even at thinking effort `0.0`.
- **Experiment 2, probes and steering (Qwen3-8B, Llama-3.1-8B-Instruct; 4 seeds per condition):**
  - Ridge probes on last-token activations recover a formula's momentum loading at `R² ≈ 0.35–0.38`, mostly by layer 3 (surface wording).
  - Steering Qwen along the momentum direction *or a random direction* pushes its neutral chat book to the textbook book (momentum `+0.29` to `+0.35`, reversal `−0.51` to `−0.57`). Only the momentum direction cuts breadth (`4.95 → 3.25`; random keeps `4.58`).
  - **Negative prompting backfires:** "Do NOT propose momentum…" moved Qwen's momentum loading from `−0.02` to `+0.33`.
  - Llama-3.1-8B-Instruct shows no measurable steering effect.
- **Scope:** 8–12B models have a weaker, noisier prior than Part I's frontier models (seed agreement `0.15–0.76` vs `0.78–0.96`).

## Part III: can training move the prior?

Two reinforcement-learning pilots fine-tune a LoRA adapter on Inkling 2 Mini with Tinker's free tier, rewarding formulas on in-sample backtests only, then sample new pools and score them like Part II. Full tables and caveats in **[NOTES_PART3.md](NOTES_PART3.md)**.

- **Pilot 1 (reward = 2021–24 Sharpe):** within ~10 steps the 5-day-reversal loading goes from `−0.92` to about `+0.2`. By step 30 run A writes one formula on every seed (held-out Sharpe `+0.99`); adding a crowding penalty (run B) raises in-sample Sharpe to `+1.87` and cuts held-out to `+0.33`.
- **Pilot 2 (reward = novelty against an archive, 2021–23; checkpoint chosen on 2024; 3 independent runs):** two runs stay broad (breadth `2.89`, `3.59`), one farms a weak idea. Held-out Sharpe `+0.06`, `+0.21`, `+0.40`. Independent runs don't converge (`+0.02 ± 0.29`).
- **The bar training misses:** keeping the untrained model's best 80 formulas by in-sample Sharpe, at the same backtest budget, reaches `+1.25` (2021–24 selection) and `+1.35` (2021–23 selection) held-out, and is itself crowded across draws (`+0.93`).

## Repo Layout
```
rmt/
  data.py        # Downloads & caches 210 liquid S&P 500 OHLCV panel (2020–2026)
  dsl.py         # AST-validated, strictly causal cross-sectional & time-series DSL
  backtest.py    # Point-in-time close(t) -> open(t+1)..open(t+2) rank book, EMA smoothing, DSR
  alpha101.py    # 45 WorldQuant Alpha101 baseline formulas (44 valid)
  random_dsl.py  # Depth-limited, dimensionally sensible random DSL grammar + ortho filter
  spectral.py    # Marchenko–Pastur bulk, shuffle edge, trimmed PR, matched-k, crowding, direction skill
  generate.py    # Anthropic / Vertex AI Gemini / OpenAI structured-output signal generator
  experiment.py  # Full 36-pool analysis pipeline -> data/results.json
data/
  universe.json  # 210 S&P 500 tickers + GICS sectors
  pools/*.json   # All 36 generated signal pools with full trial & per-call token logs
  results.json   # Complete pre-computed analysis output
interp/                    # Part II
  prompts.py               # DSL spec, few-shot completion prompts (original + sign-flipped), chat prompts, validator
  gpu_exp1.py              # GPU: base vs instruct generation (completion / chat / completion_flip)
  tinker_exp1.py           # Tinker: the same Experiment 1 arms for Inkling 2 Mini (no local GPU)
  gpu_exp2_steer.py        # GPU: layer probes, difference-in-means steering, random + negative-prompt controls
  build_probe_dataset.py   # Part I signals + in-sample factor loadings -> probe training set
  analyze.py               # Local: backtests Part II pools on Part I's panel -> data/part2/results_*.json
data/part2/
  exp1/, exp2/             # Generated pools, probe summaries, steering vectors (*.npy)
  results_exp1.json, results_exp2.json
  part1_probe_dataset.json
  vm_logs/                 # Raw GPU job logs
train/                     # Part III (RL on Inkling 2 Mini via Tinker)
  scorer.py, scorer2.py    # In-sample-only rewards (pilot 1: Sharpe; pilot 2: novelty archive)
  rl_pilot.py, rl_pilot2.py  # RL loops (importance sampling, LoRA), resumable
  rl2_select.py            # Pilot 2's checkpoint rule on 2024
  rl_eval.py               # Samples Part-II-style pools from a checkpoint
  budget_baselines.py, rl2_baselines.py  # Matched-budget "best 80 by in-sample Sharpe" baselines
  rl_analyze.py, rl2_analyze.py          # Scoring -> data/part3/results*.json
data/part3/                # Per-run metrics, every sampled formula + reward, eval/baseline pools, logs
tests/
  test_rmt.py    # 13 unit tests covering DSL safety, costs, MP/shuffle edge, crowding, loadings
  test_interp.py # 6 tests: output cleaner keeps signs/decimals, validator arity, agreement with Part I signals
NOTES.md         # Part I: full empirical findings, methodology, reasoning settings, and caveats
NOTES_PART2.md   # Part II: base vs instruct, flip control, probes, steering, caveats, GPU commands
NOTES_PART3.md   # Part III overview; NOTES_PART3_pilot1.md, NOTES_PART3_pilot2.md hold the full write-ups
```

## Reproducing the Analysis (Zero API Spend Required)
All generated signal pools (`data/pools/*.json`) and pre-computed metrics (`data/results.json`) are included in the repository:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 1. Run unit tests (19/19)
.venv/bin/python -m unittest discover -s tests -v

# 2. Rebuild the 210-stock OHLCV market cache (data/market.npz) via yfinance
.venv/bin/python -m rmt.data

# 3. Recompute full 36-pool analysis -> data/results.json
.venv/bin/python -m rmt.experiment

# 4. Recompute Part II analysis (no GPU needed; pools are included)
.venv/bin/python -m interp.analyze --only=exp1
.venv/bin/python -m interp.analyze --only=exp2

# 5. Re-score Part III pools (no Tinker needed; pools are included)
.venv/bin/python train/rl_analyze.py
.venv/bin/python train/rl2_analyze.py
```

Part II's GPU generation commands are in [NOTES_PART2.md](NOTES_PART2.md#reproducing); Part III's training commands are in [NOTES_PART3_pilot1.md](NOTES_PART3_pilot1.md) and [NOTES_PART3_pilot2.md](NOTES_PART3_pilot2.md).

To generate new pools, set `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, and/or `VERTEX_PROJECT` (with `gcloud auth` active) in `.env` and run `python -m rmt.generate --help`.

## Disclaimer
This repository is an empirical research study on LLM correlation structure and crowding in quantitative finance. Nothing here is investment advice or a live trading strategy.
