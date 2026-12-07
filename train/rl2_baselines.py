"""Matched-budget baselines for pilot 2, using the same information as the RL reward (2021-23 only).

Each pilot-2 run backtested 30 x 64 = 1,920 completions on 2021-23. Without any training:
  untrained_top80_train  1,920 completions from the untrained model with the training sampler settings
                         (temperature 1.0, top_p 1.0; unseeded 16-sample requests), scored on 2021-23,
                         sorted by 2021-23 Sharpe, greedily kept if |r| < 0.995 (2021-23 returns) to
                         an already-kept formula, up to 80. Three independent draws (k = 1, 2, 3).
  random_top80_train     the same with Part I's Random DSL grammar (rmt.random_dsl.sample_expression),
                         rng seeds 1, 2, 3.
Pools are written in data/exp1's JSON format to data/part3/pools2/<arm>/, so train/rl2_analyze.py
scores them like every other pool. Raw untrained samples are cached for resumability.

  ~/.local/bin/uv run --project ~/tinker-first-session --with scipy --with yfinance python train/rl2_baselines.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import tinker
from tinker_cookbook.tokenizer_utils import get_tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))
from interp.prompts import FEWSHOT_COMPLETION_PROMPT, canonical_hash, normalize_expr  # noqa: E402
from rl_pilot import FEWSHOT_HASHES, FREE_MODEL, HF_REPO  # noqa: E402
from scorer2 import TrainScorer  # noqa: E402
from rmt.random_dsl import sample_expression  # noqa: E402

BUDGET = 30 * 64
OUT = ROOT / "data/part3/pools2"


def select_top80(exprs, ts):
    seen, scored = set(), []
    for e in exprs:
        h = canonical_hash(e)
        if h in seen or h in FEWSHOT_HASHES:
            continue
        seen.add(h)
        r = ts.series(e)
        if r["status"] == "ok":
            scored.append((r["sharpe"], e, r["g"]))
    scored.sort(key=lambda t: -t[0])
    kept, Z = [], []
    for sh, e, g in scored:
        z = (g - g.mean()) / g.std()
        if Z and np.max(np.abs(np.column_stack(Z).T @ z) / len(z)) >= 0.995:
            continue
        Z.append(z)
        kept.append((sh, e))
        if len(kept) >= 80:
            break
    return kept, len(scored)


def write_pool(arm, name, kept, total, extra):
    d = OUT / arm
    d.mkdir(parents=True, exist_ok=True)
    pool = {"pool": name, "family": arm, "mode": "completion", "total_trials": total, **extra,
            "accepted": [{"id": f"{name}_{i + 1:03d}", "name": f"sig_{i + 1:03d}", "family": arm, "hypothesis": "",
                          "expression": e, "train_sharpe_2021_23": round(sh, 4)} for i, (sh, e) in enumerate(kept)]}
    (d / f"{name}.json").write_text(json.dumps(pool, indent=2) + "\n")
    print(f"[{name}] {len(kept)} kept; best 2021-23 Sharpe {kept[0][0]:.2f}, 80th {kept[-1][0]:.2f}", flush=True)


def main():
    ts = TrainScorer()
    tok = get_tokenizer(HF_REPO)
    prompt = tinker.ModelInput.from_ints(tok.encode(FEWSHOT_COMPLETION_PROMPT))
    sp = tinker.SamplingParams(max_tokens=72, temperature=1.0, top_p=1.0, stop=["\n"])
    with tinker.ServiceClient(display_name="rmt-rl2-baselines") as svc:
        sc = svc.create_sampling_client(base_model=FREE_MODEL).result()
        for k in (1, 2, 3):
            cache = OUT / f"untrained_samples_k{k}.json"
            if cache.exists():
                exprs = json.loads(cache.read_text())
            else:
                futs = [sc.sample(prompt=prompt, num_samples=16, sampling_params=sp) for _ in range(BUDGET // 16)]
                exprs = [normalize_expr(tok.decode(s.tokens)) for f in futs for s in f.result().sequences if s.stop_reason == "stop"]
                OUT.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps(exprs) + "\n")
            kept, n_valid = select_top80(exprs, ts)
            write_pool("untrained_top80_train", f"untrained_top80_train_k{k}", kept, BUDGET, {"n_valid_distinct": n_valid})
    for k in (1, 2, 3):
        rng = np.random.default_rng(k)
        exprs = [sample_expression(rng) for _ in range(BUDGET)]
        kept, n_valid = select_top80(exprs, ts)
        write_pool("random_top80_train", f"random_top80_train_k{k}", kept, BUDGET, {"n_valid_distinct": n_valid})


if __name__ == "__main__":
    main()
