"""Pick each pilot-2 run's checkpoint on the 2024 validation year (fixed rule, decided before looking).

For the base model (step 0) and every saved sampler checkpoint of a run:
  sample 64 completions at the evaluation settings (temperature 0.85, top_p 0.95, one request per
  sample, seeds 8_000_000 + i, the same seeds for every checkpoint), keep valid, non-copy, distinct
  strings, score them on 2024 only (scorer2.ValScorer: panel cut at 2024-12-31), and drop formulas
  whose 2024 returns correlate |r| >= 0.995 with one already kept.
Rule: choose the checkpoint with the highest 2024 Sharpe of the equal-weight pool of its distinct
formulas, among checkpoints with at least 16 distinct formulas (so a collapsed model can't win on one
lucky formula); ties go to the earlier step. Step 0 (untrained) is a candidate too.
2025-26 and post-cutoff are never loaded.

  ~/.local/bin/uv run --project ~/tinker-first-session --with scipy --with yfinance \
      python train/rl2_select.py --runs pilot2_s1 pilot2_s2 pilot2_s3
Writes data/part3/<run>/selection.json (and data/part3/val_base.json for step 0).
"""
import argparse
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tinker
from tinker_cookbook.tokenizer_utils import get_tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))
from interp.prompts import FEWSHOT_COMPLETION_PROMPT, canonical_hash, normalize_expr  # noqa: E402
from rl_pilot import FEWSHOT_HASHES, FREE_MODEL, HF_REPO, read_jsonl  # noqa: E402
from scorer2 import ValScorer  # noqa: E402

N = 64
MIN_DISTINCT = 16


def sharpe(x):
    sd = float(np.std(x, ddof=1))
    return float(np.mean(x) / sd * math.sqrt(252)) if sd > 1e-12 else 0.0


def sample(sc, tok, prompt):
    futs = [sc.sample(prompt=prompt, num_samples=1, sampling_params=tinker.SamplingParams(
        max_tokens=72, temperature=0.85, top_p=0.95, stop=["\n"], seed=8_000_000 + i)) for i in range(N)]
    return [normalize_expr(tok.decode(f.result().sequences[0].tokens)) for f in futs]


def val_metrics(exprs, vs):
    seen, kept, series = set(), [], []
    for e in exprs:
        h = canonical_hash(e)
        if h in seen or h in FEWSHOT_HASHES:
            continue
        seen.add(h)
        r = vs.series(e)
        if r["status"] != "ok":
            continue
        z = (r["g"] - r["g"].mean()) / r["g"].std()
        if series and np.max(np.abs(np.column_stack(series).T @ z) / len(z)) >= 0.995:
            continue
        series.append(z)
        kept.append((e, r["g"]))
    if not kept:
        return {"n_distinct": 0}
    G = np.column_stack([g for _, g in kept])
    return {"n_distinct": len(kept), "val_hit_rate": round(float(np.mean(G.mean(0) > 0)), 4),
            "val_median_sharpe": round(float(np.median([sharpe(G[:, j]) for j in range(G.shape[1])])), 3),
            "val_pool_sharpe": round(sharpe(G.mean(1)), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args()
    vs = ValScorer()
    tok = get_tokenizer(HF_REPO)
    prompt = tinker.ModelInput.from_ints(tok.encode(FEWSHOT_COMPLETION_PROMPT))
    base_path = ROOT / "data/part3/val_base.json"

    with tinker.ServiceClient(display_name="rmt-rl2-select") as svc:
        if base_path.exists():
            base = json.loads(base_path.read_text())
        else:
            exprs = sample(svc.create_sampling_client(base_model=FREE_MODEL).result(), tok, prompt)
            base = {"step": 0, "path": FREE_MODEL, **val_metrics(exprs, vs), "samples": exprs}
            base_path.write_text(json.dumps(base, indent=2) + "\n")
        print("[base]", {k: v for k, v in base.items() if k != "samples"}, flush=True)

        def one(ck):
            exprs = sample(svc.create_sampling_client(model_path=ck["path"]).result(), tok, prompt)
            return {"step": ck["step"], "path": ck["path"], **val_metrics(exprs, vs), "samples": exprs}

        for run in args.runs:
            cks = [c for c in read_jsonl(ROOT / "data/part3" / run / "checkpoints.jsonl") if c["kind"] == "sampler"]
            with ThreadPoolExecutor(max_workers=3) as ex:
                rows = [{k: v for k, v in base.items()}] + list(ex.map(one, cks))
            eligible = [r for r in rows if r.get("n_distinct", 0) >= MIN_DISTINCT]
            best = max(eligible, key=lambda r: (r["val_pool_sharpe"], -r["step"])) if eligible else None
            sel = {"rule": f"max 2024 equal-weight pool Sharpe among checkpoints with >= {MIN_DISTINCT} distinct formulas of {N}; ties -> earlier",
                   "selected_step": best["step"] if best else None, "selected_path": best["path"] if best else None,
                   "candidates": rows}
            (ROOT / "data/part3" / run / "selection.json").write_text(json.dumps(sel, indent=2) + "\n")
            for r in rows:
                print(f"[{run}] step {r['step']:2d}: distinct {r.get('n_distinct')} 2024 pool Sharpe {r.get('val_pool_sharpe')} "
                      f"hit {r.get('val_hit_rate')} median {r.get('val_median_sharpe')}", flush=True)
            print(f"[{run}] SELECTED step {sel['selected_step']}", flush=True)


if __name__ == "__main__":
    main()
