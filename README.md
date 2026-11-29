# Same Brain, Same Book (`rmt-alpha`)

> **Headline:** Frontier models across three separate labs — Anthropic (Claude 5.5), Google (Gemini 4), and OpenAI (GPT-6) — converge on the same few factors and the same textbook directions before seeing a single day of market data, even when stripped of factor hints in a minimal-prompt ablation. None show detectable direction skill over random formulas. Once you backtest, everyone crowds anyway — and forcing orthogonality, with or without an LLM in the loop, was the only thing that widened the set of independent bets, modestly.

Empirical Random Matrix Theory (Marchenko–Pastur + empirical date-shuffle null), direction-skill, and cross-lab crowding study of AI-generated daily cross-sectional US equity signals across **36 pools (~2,724 real-data signals)**:
- **Controls:** Gaussian i.i.d. null (`P=80`), Random DSL grammar (`5` seeds × `80`), Random + Ortho (`5` seeds × `80`, `|r| < 0.35`), WorldQuant Alpha101 (`44` valid formulas).
- **Anthropic Claude 5.5:** Haiku (`×3`), Sonnet (`×2`), Opus (`×1`), plus Haiku Orthogonal Harness (`×3`, `|r| < 0.35`).
- **Google Gemini 4:** Hydrogen (`×2`), Neon (`×2`), Carbon (`×2`) at uniform `thinkingLevel: "LOW"`, plus `Carbon MEDIUM` (`×2`, ~10.3k thinking tokens/call) reasoning ablation.
- **OpenAI GPT-6:** Luna (`×2`), Terra (`×2`), Sol (`×1`).
- **3-Lab Minimal-Prompt Ablation:** Haiku, Hydrogen, and Luna (`×1` each) with zero factor mechanism hints and no `family` field in the schema.

See **[paper/same_brain_same_book.pdf](paper/same_brain_same_book.pdf)** ([LaTeX source](paper/same_brain_same_book.tex)) for the 10-page paper writeup, and **[NOTES.md](NOTES.md)** for full tables, model-card cutoff citations, reasoning-token logs, statistical tests, and caveats.

## Key Results (Summary)
- **Universal pre-data cross-lab crowding:** Before any backtest, Anthropic, Google, and OpenAI converge onto **`+0.51` to `+0.94`** raw book correlation (`0.93–0.99` PC1 correlation) vs. `-0.01 ± 0.19` for Random DSL — driven by a shared textbook prior (`+0.51–0.84` on 60d momentum, `+0.23–0.75` on low-volatility, `-0.13` to `-0.83` on 20d reversal).
- **Survives stripping factor hints:** Removing all mechanism names and the `family` field in the minimal-prompt ablation *raised* PC1 concentration (`31.8–37.7%`) and preserved `+0.51–0.81` cross-lab raw correlation (`0.98–0.99` PC1).
- **Adding ~10k reasoning tokens doesn't de-crowd:** `Gemini Carbon MEDIUM` (`10,337` thoughts/call) vs. `Carbon LOW` (`0` thoughts/call) stayed `+0.84–0.91` raw-correlated (`3.51` vs. `3.47` trimmed PR; `48.1%` vs. `46.9%` direction hit rate).
- **Zero detectable positive direction skill:** Every AI pool across all three labs sits at or below Random DSL's `52.5%` held-out sign hit rate (vs. `86.4%` for published Alpha101).
- **The `|r| < 0.35` filter drives breadth, at a cost in return per trade:** `Haiku + Ortho` (`4.81 ± 0.41` matched `k=38` trimmed PR) matches `Random + Ortho` (`4.67 ± 0.26`, Welch `p = 0.63`). Across all 36 pools, none clears 5 bps/side net on our pre-declared headline portfolio (`Smoothed EW, α = 0.2, IS-sign-aligned`).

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
tests/
  test_rmt.py    # 13 unit tests covering DSL safety, costs, MP/shuffle edge, crowding, loadings
NOTES.md         # Full empirical findings, methodology, reasoning settings, and caveats
```

## Reproducing the Analysis (Zero API Spend Required)
All generated signal pools (`data/pools/*.json`) and pre-computed metrics (`data/results.json`) are included in the repository:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 1. Run unit tests (13/13)
.venv/bin/python -m unittest discover -s tests -v

# 2. Rebuild the 210-stock OHLCV market cache (data/market.npz) via yfinance
.venv/bin/python -m rmt.data

# 3. Recompute full 36-pool analysis -> data/results.json
.venv/bin/python -m rmt.experiment
```

To generate new pools, set `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, and/or `VERTEX_PROJECT` (with `gcloud auth` active) in `.env` and run `python -m rmt.generate --help`.

## Disclaimer
This repository is an empirical research study on LLM correlation structure and crowding in quantitative finance. Nothing here is investment advice or a live trading strategy.
