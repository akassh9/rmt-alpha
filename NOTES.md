# RMT-Alpha — Tri-Lab Empirical Results & Analysis Notes

> **Headline:** Frontier models across three separate labs — Anthropic (Claude 5.5), Google (Gemini 4), and OpenAI (GPT-6) — converge on the same few factors and the same textbook directions before seeing a single day of market data, even when stripped of factor hints in a minimal-prompt ablation. None show detectable direction skill over random formulas. Once you backtest, everyone crowds anyway — and forcing orthogonality, with or without an LLM in the loop, was the only thing that widened the set of independent bets, modestly.

All **36 pools** (WorldQuant Alpha101, Gaussian null, 5× Random DSL, 5× Random-Ortho, Anthropic Claude 5.5: 3× Haiku / 2× Sonnet / 1× Opus / 3× Haiku Orthogonal Harness; Google Gemini 4 uniform `LOW`: 2× Hydrogen / 2× Neon / 2× Carbon + 2× `Carbon MEDIUM` reasoning ablation; OpenAI GPT-6: 2× Luna / 2× Terra / 1× Sol; plus 3× minimal-prompt ablations on Haiku, Hydrogen, and Luna — **1,360 naïve AI signals + 160 Carbon-MEDIUM ablation signals + 240 minimal-ablation signals + 120 ortho-harness signals + 844 control signals**) are analyzed in `data/results.json` (`13/13` unit tests passing in `tests/test_rmt.py`; no commits/pushes).

**Panel:** 210 liquid S&P 500 stocks across 11 GICS sectors (`GOOG` dropped, `GOOGL` kept) × 1,736 trading days (`2020-01-02` → `2026-11-27`).
- **In-sample (IS):** `T = 1,005` days (`2021-01-01` → `2024-12-31`) — used exclusively for IS sign orientation, filtering, and selection.
- **Held-out:** `T = 476` days (`2025-01-01` → `2026-11-24`) — out-of-sample for selection, not model knowledge.
- **Post-cutoff:** `T = 81` days (`2026-08-01` → `2026-11-24`) — **~31 to 120+ days** past stated cutoffs (~31 days past end-of-June 2026 for Claude 5.5, 61 days past June 1 for Terra/Sol, 75 days past May 18 for Luna, ~123 days past March 2026 for Gemini 4). Short window; spectra evaluated at matched `k = 20` (`q = 0.247`), and correlation/subspace structure is the primary claim.
- **Execution:** Signal at `close(t)` → traded at `open(t+1)` to `open(t+2)`, dollar-neutral unit-gross-leverage rank book, 5 bps/side cost. Pre-declared headline portfolio is **equal-weight EMA-smoothed (`α = 0.2`, ~5-day hold), IS-sign-aligned**.

---

## 0. Model Cutoffs & Reasoning Settings (Reproducibility Table)

All usage metrics are aggregated directly from per-call logs in `data/pools/*.json` and surfaced in `data/results.json` (`reasoning_usage`):

| Model | Stated Knowledge Cutoff (Source) | Reasoning Param Sent | Effective Reasoning Setting | Mean Output Tok/Call | Mean Reasoning / Thoughts Tok/Call | Retries / Timeouts |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **`claude-haiku-5-5`** (naïve, `n=3`) | Jun 2026 ([Claude Models Overview](https://platform.claude.com/docs/en/models/overview)) | omitted | Adaptive thinking (default effort: `medium`) | `2,460` | not separated by API | `0 / 0` |
| **`claude-haiku-5-5`** (ortho, `n=3`) | Jun 2026 ([Claude Models Overview](https://platform.claude.com/docs/en/models/overview)) | omitted | Adaptive thinking (default effort: `medium`) | `4,076` | not separated by API | `0 / 0` |
| **`claude-sonnet-5-5`** (`n=2`) | Jun 2026 ([Claude Models Overview](https://platform.claude.com/docs/en/models/overview)) | omitted | Adaptive thinking (default effort: `high`) | `2,710` | not separated by API | `0 / 0` |
| **`claude-opus-5-5`** (`n=1`) | Jun 2026 ([Claude Models Overview](https://platform.claude.com/docs/en/models/overview)) | omitted | Adaptive thinking (always on; default effort: `medium`) | `2,095` | not separated by API | `0 / 0` |
| **`gemini-4-hydrogen`** (`n=2`) | Mar 2026 ([Gemini 4 Hydrogen Model Card](https://deepmind.google/models/model-cards/gemini-4-hydrogen/)) | `thinkingLevel: "LOW"` | Explicit `LOW` (`--thinking-level low`) | `1,663` | `1,375` (`thoughts_tokens`) | `0 / 0` |
| **`gemini-4-neon`** (`n=2`) | Mar 2026 ([Gemini 4 Neon Model Card](https://deepmind.google/models/model-cards/gemini-4-neon/)) | `thinkingLevel: "LOW"` | Explicit `LOW` (`--thinking-level low`) | `1,662` | `1,810` (`thoughts_tokens`) | `0 / 0` |
| **`gemini-4-carbon`** (`n=2`, main) | Mar 2026 ([Gemini 4 Carbon Model Card](https://deepmind.google/models/model-cards/gemini-4-carbon/)) | `thinkingLevel: "LOW"` | Explicit `LOW` — **emits 0 thinking tokens** *(see rule)* | `2,488` | `0` (`thoughtsTokenCount` absent) | `0 / 0` |
| **`gemini-4-carbon`** (`n=2`, ablation) | Mar 2026 ([Gemini 4 Carbon Model Card](https://deepmind.google/models/model-cards/gemini-4-carbon/)) | `thinkingLevel: "MEDIUM"` | Explicit `MEDIUM` (`>0` thoughts on all 9 calls) | `2,178` | `10,337` (`669–20,946`) | `1 / 1` *(+1 empty call)* |
| **`gpt-6-luna`** (`n=2`) | May 18, 2026 ([GPT-6 Luna Docs](https://developers.openai.com/api/docs/models/gpt-6-luna)) | omitted | API default reasoning | `3,461` | `2,316` (`reasoning_tokens`) | `0 / 0` |
| **`gpt-6.1-terra`** (`n=2`) | Jun 1, 2026 ([GPT-6.1 Terra Docs](https://developers.openai.com/api/docs/models/gpt-6.1-terra)) | omitted | API default reasoning | `3,294` | `1,828` (`reasoning_tokens`) | `0 / 0` |
| **`gpt-6.2-sol`** (`n=1`) | Jun 1, 2026 ([GPT-6.2 Sol Docs](https://developers.openai.com/api/docs/models/gpt-6.2-sol)) | omitted | API default reasoning | `3,813` | `1,313` (`reasoning_tokens`) | `0 / 0` |
| **Minimal ablation** (`Haiku / Hyd / Luna`) | As above | omitted / `LOW` / omitted | As above (no mechanism list, no `family` field) | `2,148 / 1,579 / 4,227` | `n/a / 1,350 / 2,934` | `0 / 0` |

- **Main-row rule for Carbon (`LOW` vs. `MEDIUM`):** Pre-declared rule: use `Carbon MEDIUM` as Carbon's main row only if its mean `thoughts_tokens/call` landed roughly in Hydrogen/Neon's range (`~1.4–1.8k`); otherwise keep `LOW` as Carbon's uniform-Gemini main row and report `MEDIUM` as the reasoning ablation. Across all 9 calls (`r1`: 5 calls `[669, 4972, 13493, 20946, 14369]` including 1 empty round-1 batch and 1 logged `360s` timeout/retry on round 3; `r2`: 4 calls `[7062, 9067, 12591, 9864]` with 0 retries/timeouts), `Carbon MEDIUM` averaged **`10,337` thoughts/call** (`thoughts_tokens > 0` on every call) — ~6–7× higher than Hydrogen/Neon at `LOW` — so **`LOW` stays Carbon's main row and `MEDIUM` is reported as the reasoning ablation**.
- **Verified raw `gemini-4-carbon` `usageMetadata` at `LOW`:** Direct inspection of a raw `gemini-4-carbon` `LOW` response (`promptTokenCount = 867`, `candidatesTokenCount = 295`, `totalTokenCount = 1,162`, 1 text part of `1,094` chars ≈ `3.71 chars/tok` pure JSON, `thoughtsTokenCount` key absent) confirms Carbon genuinely emits zero thinking tokens at `LOW`. Comparing `Carbon LOW` (`0` thoughts) against `Carbon MEDIUM` (`10,337` thoughts/call) rules out "zero thinking" as the driver of Carbon's outlier Gemini stats (see §2).
- **Note on Gemini reproducibility & earlier dropped calls:** In an earlier exploratory Gemini run under omitted (unbounded default) `thinkingConfig`, two round-3 calls (`Neon r1` and `Carbon r1`, after `Neon r1` round 2 hit `18,198` thoughts tokens) timed out at 180s and were cancelled and discarded. All 6 final Gemini 4 pools (`Hydrogen r1/r2`, `Neon r1/r2`, `Carbon r1/r2`) were regenerated from scratch (`--fresh --thinking-level low`) with **0 retries, 0 timeouts, and 0 dropped calls**, logging `thinking_level`, `thoughts_tokens`, `retries`, and `timeouts` per call.
- **Note on unmatched reasoning budgets:** Within OpenAI the smallest model reasoned most (`Luna ~2.3k`, `Terra ~1.8k`, `Sol ~1.3k` reasoning tokens/call); within Claude default effort differs (`Sonnet high` vs. `Haiku/Opus medium`); within Gemini at `LOW`, Hydrogen (`1.4k`) and Neon (`1.8k`) reasoned while Carbon emitted `0` thoughts. Tier comparisons below therefore reflect unmatched reasoning budgets rather than controlled compute scaling.

---

## 1. Finding A — Same Number of Real Factors Across All Three Labs, More Concentrated on PC1 (Matched-`k` & Noise-Trimmed PR)

Every pool across all three labs discovers roughly **the same number of eigenvalues above the empirical 95% column-shuffle noise edge** (`~5–6` modes at matched `k=38` held-out; `8–10` modes at full IS). Frontier models concentrate substantially more variance onto PC1 (`24–36%` across all three labs vs. `19.9 ± 2.1%` for Random DSL). Comparing every pool at **matched `k=38` held-out (`q = 0.080`, 50 draws × 60 shuffles)** and **matched `k=20` post-cutoff (`q = 0.247`)**:

| Pool | $P$ | IS `q` | IS Modes > Emp95 | IS Top-1 Var | HO Matched `k=38` PR (`q=0.080`) | HO Matched `k=38` **Trimmed PR** | HO `k=38` Modes > Emp95 | PC Matched `k=20` PR (`q=0.247`) | PC `k=20` Trimmed PR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gaussian null** | 80 | `0.080` | 0 | 2.1% | — | — | — | — | — |
| **Random DSL (5-seed mean ± sd)** | 80 | `0.080` | `8.2 ± 1.1` | `19.9 ± 2.1%` | **11.25 ± 1.40** | **4.13 ± 0.32** | `5.3 ± 0.2` | **6.55 ± 0.47** | `1.77 ± 0.09` |
| **WorldQuant Alpha101** | 44 | `0.044` | `5` | **40.8%** | **5.70** | **2.82** | `4.6` | **5.14** | `2.12` |
| **Claude Haiku 5.5 (`n=3`)** | 80 | `0.080` | `8.7 ± 0.6` | `34.5 ± 3.0%` | **6.85 ± 0.54** | **3.42 ± 0.22** | `5.5 ± 0.1` | **4.10 ± 0.21** | `1.48 ± 0.13` |
| **Claude Sonnet 5.5 (`n=2`)** | 80 | `0.080` | `8.0 ± 1.4` | `36.3 ± 3.6%` | **5.95 ± 0.66** | **3.08 ± 0.35** | `5.0 ± 0.2` | **3.97 ± 0.16** | `1.49 ± 0.02` |
| **Claude Opus 5.5 (`n=1`)** | 80 | `0.080` | `9` | `29.9%` | **7.73** | **3.90** | `5.7` | **4.54** | `1.58` |
| **Gemini 4 Hydrogen (`n=2`, LOW)** | 80 | `0.080` | `9.5 ± 0.7` | `31.1 ± 1.9%` | **7.24 ± 0.15** | **3.89 ± 0.09** | `5.7 ± 0.0` | **4.61 ± 0.09** | `1.65 ± 0.11` |
| **Gemini 4 Neon (`n=2`, LOW)** | 80 | `0.080` | `9.0 ± 1.4` | `32.3 ± 5.8%` | **6.87 ± 1.26** | **3.78 ± 0.42** | `5.6 ± 0.2` | **4.00 ± 0.63** | `1.58 ± 0.21` |
| **Gemini 4 Carbon (`n=2`, LOW)** | 80 | `0.080` | `8.5 ± 0.7` | `30.4 ± 4.7%` | **7.91 ± 1.39** | **3.47 ± 0.09** | `5.0 ± 0.0` | **5.13 ± 1.21** | `1.89 ± 0.21` |
| **OpenAI GPT-6 Luna (`n=2`)** | 80 | `0.080` | `9.5 ± 0.7` | `30.9 ± 1.2%` | **7.18 ± 0.39** | **3.61 ± 0.11** | `5.7 ± 0.3` | **4.14 ± 0.06** | `1.50 ± 0.05` |
| **OpenAI GPT-6.1 Terra (`n=2`)** | 80 | `0.080` | `9.0 ± 0.0` | `28.5 ± 3.0%` | **8.16 ± 0.45** | **3.57 ± 0.25** | `5.2 ± 0.2` | **5.22 ± 0.62** | `1.70 ± 0.22` |
| **OpenAI GPT-6.2 Sol (`n=1`)** | 80 | `0.080` | `8` | `23.6%` | **10.76** | **3.52** | `4.8` | **7.79** | `1.69` |
| **Haiku + Ortho (`n=3`)** | 38–43 | `0.038–0.043` | `8.0 ± 0.0` | **`8.3 ± 1.0%`** | **`18.18 ± 1.16`** | **`4.81 ± 0.41`** | `5.7 ± 0.8` | **`8.29 ± 0.56`** | `1.54 ± 0.21` |
| **Random + Ortho (5-seed mean ± sd)** | 80 | `0.080` | `10.2 ± 0.4` | `5.2 ± 0.3%` | **26.71 ± 0.54** | **4.67 ± 0.26** | `5.0 ± 0.2` | **11.42 ± 0.44** | `1.47 ± 0.08` |

- **No tier trend detected:** Every naïve model across all three labs sits below Random DSL (`4.13 ± 0.32`) on matched-`k=38` held-out trimmed PR (`3.08–3.90` Claude, `3.47–3.89` Gemini, `3.52–3.61` OpenAI). No upward tier trend in real-factor breadth was detected — with the explicit caveat that two top tiers (`Opus`, `Sol`) are `n = 1` (`Carbon` is `n = 2`) and reasoning budgets were not matched across tiers. (The `Carbon MEDIUM` ablation below rules out `0` thinking tokens as the cause of Carbon's lower trimmed PR: `3.51 ± 0.17` at `~10.3k` thoughts/call vs. `3.47 ± 0.09` at `0` thoughts.) Notice `OpenAI Sol`'s higher *raw* PR (`10.76`) still yields `3.52` *trimmed* PR (`4.8` modes) — extra variance went into noise modes.
- **Edge-sensitivity caveat:** Trimmed PR is discontinuous right at the shuffle noise edge — for `harness_ortho_r1` (`P = k = 38`, single draw), the 6th eigenvalue (`1.649`) sits right on the edge (`~1.64–1.68`), so a slightly lower edge lifts `r1` from `4.41` to `~5.1`; the 3-run mean (`4.81 ± 0.41`) absorbs this boundary noise.
- **Not Alpha101 copy-pasting:** Only **`1` exact expression match** across all **1,360** naïve AI signals (`1` in `Gemini Neon r2`, `0` across all other 16 naïve pools; `0–5` per pool with `|r| > 0.90`).

---

## 2. Finding B — Switching Labs Does NOT De-Crowd You (And Survives Removing Factor Hints)

Aligning each formula to its in-sample profitable direction (`sign(mean(gross_is))`, measured strictly on held-out and post-cutoff) separates **pre-data prior crowding** from **backtest-induced crowding**:

| Comparison | Held-out Raw Book `r` | Held-out **IS-Aligned** Book `r` | Post-Cutoff Raw / **IS-Aligned** `r` | Held-out PC1 `r` / Top-5 Subspace |
| :--- | :---: | :---: | :---: | :---: |
| **Within Random DSL (5 seeds, 10 pairs)** | `-0.012 ± 0.194` | **`+0.874 ± 0.023`** | `—` / **`+0.896 ± 0.028`** | — |
| **Within Random + Ortho (5 seeds)** | `-0.018 ± 0.154` | **`+0.351 ± 0.065`** | `—` / **`+0.316 ± 0.153`** | — |
| **Within Claude Haiku (3) / Sonnet (2)** | **`+0.78` / `+0.82`** | **`+0.85` / `+0.93`** | `—` / **`+0.90` / `+0.93`** | — |
| **Within Gemini Hydrogen (2) / Neon (2) / Carbon (2)** | **`+0.90 / +0.84 / +0.87`** | **`+0.91 / +0.94 / +0.60`** | **`+0.92 / +0.84 / +0.90`** / `+0.94 / +0.96 / +0.69` | — |
| **Within OpenAI Luna (2) / Terra (2)** | **`+0.96` / `+0.95`** | **`+0.94` / `+0.90`** | **`+0.98 / +0.96`** / **`+0.96 / +0.92`** | — |
| **Within Haiku + Ortho (3 runs)** | `+0.151 ± 0.277` | **`+0.640 ± 0.058`** | `+0.09` / **`+0.544 ± 0.076`** | — |
| **Cross-Lab: Claude Opus vs. Gemini Hyd / Neon / Carbon** | **`+0.86 / +0.93 / +0.78`** | `+0.91 / +0.95 / +0.53` | **`+0.86 / +0.91 / +0.85`** / `+0.94 / +0.94 / +0.41` | **`0.93–0.98`** / **`76–87%`** |
| **Cross-Lab: Claude Opus vs. OpenAI Luna / Terra / Sol** | **`+0.51 / +0.79 / +0.67`** | `+0.87 / +0.76 / +0.62` | `+0.59 / +0.77 / +0.63` / `+0.89 / +0.78 / +0.58` | **`0.95–0.99`** / **`79–87%`** |
| **Cross-Lab: Claude Haiku vs. Gemini Hyd / OpenAI Luna** | **`+0.78 / +0.80`** | `+0.90 / +0.90` | **`+0.82 / +0.88`** / `+0.94 / +0.92` | **`0.98–0.99`** / `69–72%` |
| **Cross-Lab: Gemini vs. OpenAI (Hyd–Luna / Neon–Terra / Carb–Sol)** | **`+0.73 / +0.85 / +0.61`** | `+0.88 / +0.81 / +0.39` | **`+0.85 / +0.86 / +0.61`** / `+0.94 / +0.84 / +0.42` | **`0.95–0.96`** / **`70–88%`** |
| **Haiku + Ortho `r1` vs. Claude Opus / Gemini Carbon / OpenAI Sol** | `+0.28 / +0.15 / +0.35` | **`+0.63 / +0.33 / +0.35`** | `+0.53 / +0.45 / +0.63` / `+0.64 / +0.20 / +0.41` | `0.45–0.56` / `44–55%` |

- **Shared textbook prior (now saved in `results.json` under `textbook_benchmarks` & `textbook_loadings`):** Every naïve model across all three labs loads positively onto **60-day momentum** (`r = +0.61–0.65` Claude, `+0.51–0.75` Gemini, `+0.71–0.84` OpenAI) and **low-volatility** (`+0.23–0.75`), and negatively onto **20-day reversal** (`-0.13` to `-0.83`). Both `mom_60d` (`IS -0.25`, `HO -0.86`, `PC -3.09`) and `low_vol_20d` (`IS -0.78`, `HO -0.95`, `PC +0.91`) **lost money in-sample as well as held-out** (`rev_5d` `IS +0.20 / HO +0.27`, `rev_20d` `IS +0.06 / HO +0.26`).
- **Prompt-conditioning caveat & 3-lab minimal-prompt ablation (`ablation_minimal_*` in `results.json`):** Because `NAIVE_SYSTEM` lists factor mechanisms (*momentum, reversal, volatility, liquidity…*) and fixes a `family` enum — whereas Random DSL sees neither — factor convergence in the main table is conditional on that prompt. To test whether the prompt caused the convergence, we ran a **minimal-prompt ablation** (`--mode minimal`: `DSL_SPEC` only, **zero mention of any factor mechanism**, `family` field removed from the schema) on one fast model per lab (`Haiku`, `Hydrogen`, `Luna`, `P=80` each):

| Minimal-Prompt Ablation Pool | IS PC1 Var | HO `k=38` Trimmed PR | Raw `r` vs. Original Pool (HO / PC) | Raw HO Loadings (`mom_60d` / `low_vol_20d` / `rev_20d`) |
| :--- | :---: | :---: | :---: | :---: |
| **`ablation_minimal_haiku_r1`** | **37.7%** *(up from 34.5%)* | `3.34` | **`+0.76`** / **`+0.83`** (`0.95` PC1) | `+0.57` / `+0.60` / `-0.69` |
| **`ablation_minimal_hydrogen_r1`** | **34.8%** *(up from 31.1%)* | `3.78` | **`+0.66`** / **`+0.71`** (`0.94` PC1) | `+0.68` / `+0.34` / `-0.73` |
| **`ablation_minimal_luna_r1`** | **31.8%** *(up from 30.9%)* | `4.02` | **`+0.82`** / **`+0.89`** (`0.94` PC1) | `+0.57` / `+0.42` / `-0.84` |

  - **Cross-lab raw correlation among the three minimal-prompt pools:** `Min-Haiku vs. Min-Luna = +0.81` (`+0.85` PC, `0.99` PC1), `Min-Haiku vs. Min-Hydrogen = +0.51` (`+0.60` PC, `0.98` PC1), `Min-Hydrogen vs. Min-Luna = +0.54` (`+0.59` PC, `0.98` PC1). Removing factor hints actually **increased** PC1 concentration (`31.8–37.7%`) and preserved the exact same momentum/low-vol textbook prior across all three labs.
- **Within-model reasoning ablation (`Carbon MEDIUM` vs. `Carbon LOW`, saved in `results.json` under `carbon_reasoning_ablation`):** Does turning on ~10,300 thinking tokens/call change crowding, breadth, or direction skill inside the exact same model? **No:**

| Carbon Setting (`n=2` each) | Mean Thoughts/Call | IS PC1 Var | HO `k=38` PR (Trimmed) | HO Dir Hit (`n=160`) / IC | HO Raw Loadings (`mom_60d` / `low_vol_20d` / `rev_20d`) | Headline HO Gross / Net SR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Carbon LOW` (main)** | `0` | `30.4 ± 4.7%` | `7.91` (`3.47 ± 0.09`) | `46.9%` / `+0.0010` | `+0.51..+0.75` / `+0.23..+0.37` / `-0.13..-0.40` | `+0.31 ± 0.14` / `-1.60 ± 0.34` |
| **`Carbon MEDIUM` (ablation)** | **`10,337`** | `28.4 ± 0.9%` | `7.94` (`3.51 ± 0.17`) | `48.1%` / `+0.0001` | `+0.53..+0.54` / `+0.42..+0.48` / `-0.17` | `+0.45 ± 0.20` / `-1.20 ± 1.09` |

  - **Cross-setting `Carbon MEDIUM` vs. `Carbon LOW` (4 pairs):** Held-out **raw book `r = +0.84` to `+0.91`** (`+0.86` to `+0.93` post-cutoff), IS-aligned `r = +0.53` to `+0.75`, PC1 `r = 0.83–0.99`, top-5 subspace `78–89%`; `Carbon MEDIUM r1` vs. `Claude Opus` hits `+0.81` raw (`+0.76` aligned) and vs. `OpenAI Sol` hits `+0.68` raw (`+0.57` aligned). **Bottom line: within the same model, adding ~10k reasoning tokens/call did not reduce crowding, widen real-factor breadth, or improve direction skill.**
- **Backtest-driven crowding & decorrelating noise:** Once IS-oriented, five Random DSL seeds jump from `-0.01` raw to `+0.874 ± 0.023` held-out (`+0.896` PC). `random_ortho`'s low aligned crowding (`0.35 ± 0.07`) comes with erratic gross returns (`0.33%/yr`, SR `+0.58 ± 0.56`) and `-5.62 ± 1.00` net SR; decorrelating noise doesn't count.

---

## 3. Finding C — Direction Skill: No Detectable Skill Over Random Formulas Across Any Lab

Share of formulas with positive gross mean in the model's intended sign (Wilson 95% CI, Fisher exact p-value vs. pooled Random DSL `n = 400`, and mean signed daily rank IC):

| Pool | IS Hit Rate | IS `p` vs. Random | Held-out Hit Rate | HO `p` vs. Random | HO Mean Signed IC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **WorldQuant Alpha101 (`n=44`)** | **70.5%** | `0.025` | **86.4%** `[73.3–93.6%]` | `<0.0001` | `+0.0035` |
| **Pooled Random DSL (`n=400`, 5 seeds)** | **52.2%** | ref | **52.5%** `[47.6–57.4%]` | ref | `+0.0002` |
| **Pooled Random + Ortho (`n=400`)** | 54.8% | `0.52` | 49.8% `[44.9–54.6%]` | `0.48` | `-0.0003` |
| **Claude Haiku (`n=240`) / Sonnet (`n=160`) / Opus (`n=80`)** | `52.5% / 44.4% / 37.5%` | `1.00 / 0.11 / 0.020` | `45.4% / 43.1% / 52.5%` | `0.087 / 0.050 / 1.00` | `-0.0009 / -0.0006 / -0.0007` |
| **Gemini Hyd (`n=160`) / Neon (`n=160`) / Carbon (`n=160`)** | `49.4% / 45.0% / 48.1%` | `0.57 / 0.13 / 0.40` | `37.5% / 43.8% / 46.9%` | `0.0015 / 0.075 / 0.26` | `-0.0005 / -0.0011 / +0.0010` |
| **OpenAI Luna (`n=160`) / Terra (`n=160`) / Sol (`n=80`)** | `41.2% / 48.8% / 43.8%` | `0.020 / 0.46 / 0.18` | **`24.4% / 35.6% / 32.5%`** | `<0.0001 / 0.0004 / 0.0014` | `-0.0028 / -0.0007 / -0.0009` |
| **Minimal Ablation: Haiku / Hyd / Luna (`n=80` each)** | `38.8% / 55.0% / 38.8%` | `0.037 / 0.71 / 0.037` | `41.2% / 51.2% / 28.7%` | `0.086 / 0.90 / 0.0001` | `-0.0015 / -0.0002 / -0.0027` |
| **Pooled Haiku + Ortho (`n=120`, 3 runs)** | **47.5%** | `0.41` | **47.5%** `[38.8–56.4%]` | `0.35` | `-0.0004` |

- **Interpretation & correlated-test caveat:** Across all three labs (and the minimal-prompt ablation), intended formula directions add **no positive skill over random formulas** (`≤ 52.5%` held-out everywhere vs. `52.5%` Random DSL and `86.4%` published Alpha101). Do **not** read OpenAI's `24–36%` held-out hit rate, Gemini Hydrogen's `37.5%` held-out hit rate, or Opus's `37.5%` IS hit rate (one of ~20 Fisher tests) as independent anti-skill: binomial/Fisher p-values treat formulas as independent draws, whereas correlated books tilted onto `mom_60d` (`IS -0.25 / HO -0.86`) and `low_vol_20d` (`IS -0.78 / HO -0.95`) flip negative together when those factors lose.

---

## 4. Finding D — The `|r| < 0.35` Filter Drives Breadth (`n = 3`), at a Cost in Return per Trade

- **What actually drives breadth:** The modest real-factor breadth gain comes from the **`|r| < 0.35` orthogonalization filter itself — putting an LLM inside the loop adds nothing on real-factor breadth over random formulas through the same filter.** On held-out matched `k=38` trimmed PR, `Haiku + Ortho` (`4.81 ± 0.41`) beats naïve Haiku (`3.42 ± 0.22`, Welch `p = 0.013`), sits marginally above Random DSL (`4.13 ± 0.32`, Welch `p = 0.079`), and matches `Random + Ortho` (`4.67 ± 0.26`, Welch `p = 0.63`). Meanwhile Haiku hits a stubborn semantic gravity well (`8.6 ± 0.6%` acceptance across `38/468`, `39/458`, `43/463` vs. `26.3%` for blind `Random + Ortho`). Most of the raw PR jump (`7.7 → 18.2 ± 1.2`) reflects variance spread across noise modes.
- **Portfolio alpha, cost drag, and vol across all pools (pre-declared headline: Equal-Weight Smoothed `α = 0.2`, IS-sign-aligned; multi-run mean ± sd):**

| Pool | **Headline HO Gross / Net SR** | **HO Gross Ret / Cost Drag / Vol (`%/yr`)** | Best IS Gross DSR |
| :--- | :---: | :---: | :---: |
| **Alpha101 (`n=1`)** | `+1.03` / `-1.76` | `2.04%` / `5.51%` / `1.97%` | `0.52` |
| **Random DSL (`n=5`)** | `+1.05 ± 0.12` / `-0.84 ± 0.46` | `1.86%` / `3.22%` / `1.75%` | `0.48 ± 0.11` |
| **Claude Haiku (`n=3`) / Sonnet (`n=2`) / Opus (`n=1`)** | `+0.87 / +0.77 / +0.78` \| `-1.01 / -0.59 / -0.26` | `1.17–1.34%` / `1.78–2.33%` / `1.29–1.71%` | `0.49 / 0.19 / 0.20` |
| **Gemini Hyd (`n=2`) / Neon (`n=2`) / Carbon (`n=2`)** | `+1.13 / +1.01 / +0.31` \| `-0.28 / -0.25 / -1.60` | `1.71 / 1.58 / 0.34%` \| `2.11 / 1.98 / 2.12%` \| `1.50 / 1.57 / 1.14%` | `0.41 / 0.20 / 0.21` |
| **OpenAI Luna (`n=2`) / Terra (`n=2`) / Sol (`n=1`)** | `+0.85 / +0.54 / +0.24` \| `-0.42 / -1.47 / -2.62` | `1.40 / 0.70 / 0.24%` \| `1.94 / 2.42 / 2.91%` \| `1.58 / 1.25 / 1.02%` | `0.49 / 0.26 / 0.25` |
| **Minimal Ablation (`Haiku / Hyd / Luna`, `n=1` each)** | `+1.02 / +1.19 / +0.63` \| `-2.85 / -1.34 / -3.23` | `0.98 / 1.36 / 0.57%` \| `3.71 / 2.88 / 3.46%` \| `0.96 / 1.14 / 0.90%` | `0.37 / 0.36 / 0.40` |
| **Haiku + Ortho (`n=3`)** | **`+0.84 ± 0.11` / `-1.98 ± 0.34`** | **`0.72%` / `2.40%` / `0.86%`** | `0.22 ± 0.11` |
| **Random + Ortho (`n=5`)** | `+0.58 ± 0.56` / `-5.62 ± 1.00` | `0.33%` / `3.49%` / `0.57%` | `0.32 ± 0.11` |

- **Orthogonality buys dispersion at a cost in return per trade:** `Haiku + Ortho` pays virtually the same cost drag as naïve Haiku (`2.40%/yr` vs. `2.33%/yr`), while its lower-volatility diversified book (`0.86%` vol vs. `1.29–1.71%`) earns less gross return per unit traded (`0.72%/yr` vs. `1.17–1.34%/yr`) — leaving net Sharpe (`-1.98`) worse than every non-ortho Claude pool. The same pattern repeats across both uniform-LOW `Gemini Carbon` runs (`0.34 ± 0.08%` gross / `2.12 ± 0.11%` drag / `1.14%` vol → `-1.60 ± 0.34` net SR) and `OpenAI Sol` (`0.24%` gross / `2.91%` drag / `1.02%` vol → `-2.62` net SR). Across all **34 pools**, **not a single pool clears 5 bps/side net**, and held-out alpha differences across active pools are not statistically significant.

---

## 5. Explicit Caveats & Disclosures
1. **Reasoning settings & tier sample sizes:** See Section 0. Claude 5.5 uses adaptive thinking by default (cannot be disabled on Opus 5.5; default effort `Haiku=medium`, `Sonnet=high`, `Opus=medium`); OpenAI uses default reasoning (`Luna ~2.3k`, `Terra ~1.8k`, `Sol ~1.3k` reasoning tokens/call); all 6 main Gemini 4 pools ran uniformly with `--thinking-level low` (0 retries, 0 timeouts), where Hydrogen (`1.4k`) and Neon (`1.8k`) reasoned while Carbon emitted `0` thoughts — and the controlled `Carbon MEDIUM` ablation (`n=2`, `10,337` thoughts/call) showed near-identical crowding, breadth, direction skill, and Sharpe. Top tiers `Opus` and `Sol` are `n = 1` (`Carbon` is `n = 2`), and reasoning budgets were not matched across tiers.
2. **Survivorship & inclusion look-ahead:** Fixed current S&P 500 large-cap universe (`210` stocks); correlation and spectral structure are robust, while absolute Sharpe claims carry constituent look-ahead bias.
3. **VWAP proxy:** `vwap = (high + low + close) / 3` rather than true intraday VWAP, affecting Alpha101 fidelity.
4. **Short post-cutoff window:** `T = 81` days (`2026-08-01 → 2026-11-24`, ~31–120+ days past stated cutoffs); matched `k = 20` (`q = 0.247`) makes spectra comparable across pools, while 81-day Sharpe remains noisy.
5. **Bootstrap finite-sample shift:** Circular block-bootstrap with replacement duplicates ~37% of days, shifting bootstrap PR slightly below the full-sample point estimate on high-rank pools.

---

## 6. What Changed vs. the Previous Version
1. **Added controlled `Carbon MEDIUM` vs. `Carbon LOW` reasoning ablation (`n=2` each, now 36 total pools):** Generated `naive_gemini_carbon_medium_r1/r2` (`thoughts_tokens > 0` on all 9 calls, mean `10,337` thoughts/call; `r1` logged 1 empty round-1 batch and 1 timeout/retry on round 3, `r2` had 0 retries/timeouts) without touching the `LOW` pools. Applied the pre-declared rule (keep `LOW` as Carbon's uniform-Gemini main row since `MEDIUM` averaged ~6–7× Hydrogen/Neon's thinking tokens; report `MEDIUM` as the reasoning ablation). Confirmed adding ~10k reasoning tokens/call within the same model left raw book crowding (`+0.84–0.91` `MEDIUM` vs. `LOW`), trimmed PR (`3.51` vs. `3.47`), direction skill (`48.1%` vs. `46.9%`), and low headline Sharpe (`+0.45` vs. `+0.31`) virtually unchanged.
2. **Verified raw `gemini-4-carbon` `usageMetadata` at `LOW` & replaced homepage citations with exact model/model-card URLs:** Direct inspection confirmed `LOW` emits `0` thinking tokens; exact official pages cited for every model across Anthropic, DeepMind, and OpenAI.
3. **Prior round additions retained:** Corrected Claude 5.5 adaptive thinking disclosure (§0), tightened post-cutoff spacing (`~31–120+ days`), uniform `LOW` Gemini 4 pools, 3-lab minimal-prompt ablation (`ablation_minimal_*`), textbook factor benchmarks/loadings in `rmt/experiment.py` -> `data/results.json`, and **`13/13`** passing unit tests.
