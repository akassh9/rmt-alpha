# Part II: Where does the shared prior come from?

*Run 2026-11-29 on one Colab A100 (40 GB), about 30 Colab compute units. Part I's results are in [NOTES.md](NOTES.md).*

Part I found that frontier models from Anthropic, Google and OpenAI place the same bets before seeing any data: long 60-day momentum, long low volatility, short 20-day reversal. Part II asks where that comes from, using open-weight models you can look inside.

## Headline

**The textbook direction comes from pretraining, not post-training.**
- Base models (Gemma-4-12B and Llama-3.1-8B) already lean long momentum and short reversal.
- Flipping the signs of the prompt's example formulas doesn't move them.
- Llama's instruct version leans the same way as its base.

**Post-training adds something else: collapse.** In chat mode, instruct models produce the same book run after run and repeat formulas a lot, but not necessarily the textbook book.

**The prior behaves like a default the model falls back to.** Push Qwen's activations along the momentum direction or a random direction of the same size, or tell it *not* to propose momentum, and its book moves *toward* the textbook prior.

## Experiment 1: base vs instruct

**Setup:**
- Prompt: the same 4-example completion prompt for base and instruct, with no chat template, so the only difference is the weights. Instruct models also ran in chat mode.
- Seeds: 8 per arm, 100 unique valid formulas per pool. Each pool was backtested on Part I's exact 210-stock panel and trimmed to 80 by Part I's acceptance rule.
- Loadings: correlation of the pool's equal-weight raw book with the textbook factors on held-out data (2025–26).
- Seed agreement: mean raw book correlation over the 28 seed pairs within an arm.

| Arm (8 seeds) | Mom 60d | Low-vol 20d | Rev 20d | Seed agreement | Breadth (trimmed PR, k=38) | Duplicates / sample |
|---|---|---|---|---|---|---|
| Gemma-4-12B base | +0.44 ± 0.07 | +0.11 ± 0.18 | −0.65 ± 0.09 | +0.76 ± 0.10 | 3.86 ± 0.23 | 0.00 |
| Gemma-4-12B instruct, completion | collapsed (see below) | | | | | |
| Gemma-4-12B instruct, chat | +0.09 ± 0.04 | +0.02 ± 0.05 | −0.24 ± 0.06 | **+0.95 ± 0.01** | 3.84 ± 0.22 | 0.35 |
| Llama-3.1-8B base | +0.39 ± 0.14 | −0.20 ± 0.29 | −0.41 ± 0.24 | +0.55 ± 0.18 | 3.95 ± 0.35 | 0.00 |
| Llama-3.1-8B instruct, completion | +0.49 ± 0.16 | +0.04 ± 0.26 | −0.56 ± 0.27 | +0.49 ± 0.21 | 3.87 ± 0.31 | 0.00 |
| Llama-3.1-8B instruct, chat | +0.19 ± 0.29 | −0.14 ± 0.44 | −0.25 ± 0.36 | +0.32 ± 0.23 | 4.39 ± 0.50 | 0.00 |
| Qwen3-8B base | +0.22 ± 0.14 | +0.03 ± 0.33 | −0.33 ± 0.24 | +0.15 ± 0.21 | 4.13 ± 0.30 | 0.00 |
| Qwen3-8B instruct, completion | +0.29 ± 0.14 | +0.07 ± 0.14 | −0.32 ± 0.27 | +0.19 ± 0.22 | 4.76 ± 0.46 | 0.11 |
| Qwen3-8B instruct, chat | +0.04 ± 0.12 | −0.05 ± 0.07 | −0.11 ± 0.20 | +0.69 ± 0.08 | 4.95 ± 0.33 | 0.47 |

References:
- Part I frontier models agree with themselves at +0.78 to +0.96 raw; Random DSL scores −0.01 ± 0.19.
- The prompt's own example formulas lean momentum +0.23, reversal −0.25.

Base vs instruct on the same completion prompt (raw book correlation across all 64 seed pairs):
- **Llama:** +0.50 ± 0.17, the same as Llama base's own seed agreement (+0.55). Post-training didn't change where Llama's book points.
- **Qwen:** +0.14 ± 0.22, the same as Qwen base's seed agreement (+0.15). Qwen at 8B has little consistent direction either way.

**Gemma-instruct collapses in raw completion mode.** Over 640 samples per seed it produced only 10–13 unique valid formulas (5 after the backtest filter); 220 samples were copies of the prompt's examples and about 100 were duplicates. Raising the sampling budget beyond 25 rounds added nothing. So Gemma's base-vs-instruct comparison is only possible through chat mode, which uses a different prompt.

### Imitation control: flipped examples

The worry is that base models copy the prompt's momentum example. So the base models were rerun with the two return-based examples sign-flipped. The flipped examples lean momentum −0.20, reversal +0.27. 4 seeds each.

| Base model | Original examples: mom / rev20 | Flipped examples: mom / rev20 | Book correlation, orig vs flip |
|---|---|---|---|
| Gemma-4-12B | +0.44 / −0.65 | +0.49 / −0.69 | +0.80 ± 0.08 (seed agreement +0.76) |
| Llama-3.1-8B | +0.39 / −0.41 | +0.45 / −0.53 | +0.56 ± 0.15 (seed agreement +0.55) |
| Qwen3-8B | +0.22 / −0.33 | +0.29 / −0.37 | +0.19 ± 0.26 (seed agreement +0.15) |

**Flipping the examples changes nothing.** The book under flipped examples matches the book under the original ones as closely as two seeds of the same arm match each other. On 5-day reversal, base models lean *against* the original examples (Gemma −0.68 vs the examples' +0.31). The direction is the models' own.

## Experiment 2: probes and steering (Qwen3-8B, Llama-3.1-8B-Instruct)

### Probes

Last-token activations were taken at every layer for the 2,374 unique Part I formulas. A 5-fold ridge regression predicts each formula's in-sample momentum loading and PC1 loading from those activations.

| Model | Peak layer (searched 35–80% depth) | R² momentum | R² PC1 | R² at layer 0 / 3 |
|---|---|---|---|---|
| Qwen3-8B | 27 / 36 | 0.35 | 0.38 | 0.17 / 0.33 |
| Llama-3.1-8B-Instruct | 24 / 32 | 0.38 | 0.37 | 0.18 / 0.35 |

**Most of what the probes find is surface wording.** Both models encode a formula's factor exposure moderately well, but R² reaches about 0.33 by layer 3 and gains only about 0.05 after that.

### Steering

- **Direction:** difference in means at the peak layer (top 20% minus bottom 20% by momentum loading).
- **How it's applied:** added during generation as h ← h − α·v, with the chat prompt. Positive α means "away from momentum" by construction.
- **Controls:** a random vector orthogonal to v with the same norm, and a negative prompt ("Do NOT propose momentum, trend-following, or low-volatility signals").
- **Seeds:** 4 per condition (303, 404, 505, 606).
- **Steering strength:** α = 1 moves activations by about 12–15% of their norm. Syntax starts to break at α = 3 (valid rate 15% for Llama, 66% for Qwen). At α ≥ 5 the momentum-vector pools fall below 38 signals; they are logged in `skipped_pools` and kept out of the breadth comparison. (Qwen's random-vector pool at α = 5 still reached 80 signals, at a 40% valid rate.)

| Qwen3-8B (4 seeds) | Mom 60d | Rev 20d | Breadth | Duplicates / sample |
|---|---|---|---|---|
| Unsteered (α = 0) | −0.02 ± 0.09 | −0.03 ± 0.20 | 4.95 ± 0.44 | 0.47 |
| Momentum vector, α = −1.5 | **−0.33 ± 0.18** | **+0.52 ± 0.23** | 3.05 ± 0.39 | 0.69 |
| Momentum vector, α = +1 | **+0.29 ± 0.04** | **−0.54 ± 0.03** | 3.60 ± 0.28 | 0.37 |
| Momentum vector, α = +2 | +0.31 ± 0.01 | −0.51 ± 0.08 | 3.25 ± 0.63 | 0.19 |
| Random vector, α = +2 | +0.35 ± 0.03 | −0.57 ± 0.04 | 4.58 ± 0.59 | 0.18 |
| Negative prompt (α = 0) | **+0.33 ± 0.12** | **−0.62 ± 0.11** | 4.72 ± 0.30 | 0.48 |

Reading the Qwen results:
- **The textbook book is where perturbations land.** Unsteered, Qwen's chat book is neutral. A push along +v, a random push, or the negative prompt all move it to the same place: long momentum, short reversal.
- **Only −v moves it the other way.** Adding the "high-momentum" direction produced *reversal* books. So the probe direction doesn't map onto "write momentum formulas" with the sign you'd expect.
- **The momentum vector is specific on breadth.** Steering along v in either direction cuts breadth from 4.95 to about 3.0–3.6. The random vector of the same norm keeps it at 4.58. So the direction carries a "concentrate on one factor" component that a random direction doesn't.
- **Negative prompting backfires.** Telling Qwen not to propose momentum produced the strongest momentum tilt of any unsteered condition (+0.33 vs −0.02, 4 seeds). This matches the prompt-writing guidance that a prohibition can anchor a model toward the failure it names.

**Llama-3.1-8B-Instruct shows no measurable steering effect.** Its seeds vary by ±0.2–0.4 in every condition, and only about 30% of its chat outputs pass the syntax check. One weak echo of the Qwen result: under the negative prompt, Llama's low-vol loading turned positive (+0.33 ± 0.16 vs −0.12 ± 0.43), despite the prompt saying "avoid buying low-volatility stocks."

## Not included

**Inkling-2-Mini (Thinking Machines).**
- transformers 5.22 doesn't recognise its architecture. It loads under 5.24.1, but every arm then ran out of memory on the 40 GB A100: loading filled about 38 GB, which is consistent with its NVFP4/MXFP8 weights being expanded on Ampere.
- It needs a Blackwell G4 or an 80 GB A100. Both were unavailable (G4 and A100 high-mem returned 503 when Neon tried them).
- Failure records are in `data/part2/exp1/FAILED_inkling2_mini*.txt`.

## Caveats

1. **These are 8–12B open models.** Their pre-data prior is weaker and noisier than the frontier models' in Part I. Seed agreement is 0.15–0.76 here vs 0.78–0.96 in Part I, and raw correlation with Part I's flagship pools is −0.38 to +0.56. The direction is the same; the strength isn't.
2. **Chat and completion are different prompts.** The clean base-vs-instruct test is completion mode only. Chat-mode effects mix post-training with the chat format.
3. **Selection.** Only formulas that pass the syntax check count. That's about 30% of Llama's chat outputs and 85–98% for most other arms. The same rule applies to every arm, but a low pass rate means a more selected pool.
4. **Steering signs are hard to interpret.** The direction comes from activations while reading formulas and is applied while writing them. The breadth effect is direction-specific; the loading effect at +α is not (the random vector matches it).
5. **Seeds.** Experiment 1 has 8 seeds per arm; the flip control and steering have 4 per condition. Error bars are ±1 sd across seeds.
6. **How copying was checked.** Each pool's mean maximum |r| to the four example formulas is reported (`fewshot_similarity_is`). Part I pools, which never saw the examples, already score about 0.5, so values near 0.5 mean no copying beyond chance.

## How the data was produced, and fixes made along the way

- **Code:** `interp/gpu_exp1.py` (generation) and `interp/gpu_exp2_steer.py` (probes, steering, `--seed-sweep`) on the VM; `interp/analyze.py [--only=exp1|exp2]` locally. Commands are under "Reproducing" below.
- **Results:** `data/part2/results_exp1.json` and `data/part2/results_exp2.json`.
- **Raw outputs:** pools in `data/part2/exp1/` and `data/part2/exp2/`; steering vectors in `data/part2/exp2/vmom_*.npy` and `vrand_*.npy`; VM logs in `data/part2/vm_logs/`.

Fixed before any reported data was generated (found by the smoke test):
- The output cleaner stripped a leading `-` (flipping `-rank(x)` to `rank(x)`) and ate leading decimals (`0.6667*a` became `6667*a`).
- The validator didn't check how many arguments a function takes.

Fixed during the run:
- Gemma 4 instruct glues a `thought` marker onto its answers. That rejected valid chat formulas, so those pools were regenerated after the fix; the pre-fix pools were kept on the VM and not used.
- A model that fails to load no longer blocks the rest of the queue.

Security: the Hugging Face token was loaded into the VM's environment from an uploaded file that was deleted immediately. The downloaded logs and pools were scanned for it, with no matches. The VM was stopped with 0 active assignments.

## Reproducing

**Analysis (local, no GPU).** Needs Part I's market cache (`python -m rmt.data`):
```bash
.venv/bin/python -m interp.analyze --only=exp1   # -> data/part2/results_exp1.json
.venv/bin/python -m interp.analyze --only=exp2   # -> data/part2/results_exp2.json
.venv/bin/python -m unittest tests.test_interp
```

**Generation (one 40 GB A100; PyTorch and transformers as preinstalled on Colab, transformers 5.22).** Upload `interp/` and `data/part2/part1_probe_dataset.json` to the VM's working directory and set `HF_TOKEN` in the environment (Llama and Gemma are gated). The runs used:
```bash
# Experiment 1: 8 seeds per arm (r1..r8)
python -m interp.gpu_exp1 --models qwen3_8b_base qwen3_8b_inst llama31_8b_base llama31_8b_inst gemma4_12b_base \
    --seeds 101 202 303 404 505 606 707 808 --target 100 --out-dir out_exp1
python -m interp.gpu_exp1 --models gemma4_12b_inst --modes chat \
    --seeds 101 202 303 404 505 606 707 808 --target 100 --out-dir out_exp1
python -m interp.gpu_exp1 --models gemma4_12b_inst --seeds 101 202 --target 100 --max-rounds 40 --out-dir out_exp1
# Imitation control
python -m interp.gpu_exp1 --models qwen3_8b_base llama31_8b_base gemma4_12b_base --modes completion_flip \
    --seeds 101 202 303 404 --target 100 --out-dir out_exp1
# Experiment 2: probes + steering at seed 303, then three more seeds reusing the saved vectors
python -m interp.gpu_exp2_steer --probe-data part1_probe_dataset.json --target 100 --out-dir out_exp2
python -m interp.gpu_exp2_steer --models qwen3_8b llama31_8b --seed-sweep 404 505 606 --target 100 --out-dir out_exp2
```
Then copy `out_exp1/` and `out_exp2/` to `data/part2/exp1/` and `data/part2/exp2/`. Sampling on GPU isn't bit-for-bit deterministic, so a rerun gives new pools with the same statistics, not identical files.
