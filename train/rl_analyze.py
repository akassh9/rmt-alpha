"""Score RL-pilot pools exactly like interp/analyze.py and compare with untrained Inkling and Random DSL.

Each pool goes through Part I's acceptance rule (interp.analyze._dedup_and_trim: >= 250 active IS
days, non-degenerate, |r_IS| < 0.995 to an already-kept formula, P <= 80), then rmt.experiment._eval_pool.

Per arm (a set of seed pools) it reports:
  hit rate      share of formulas whose mean daily gross return is > 0 in the direction written
                (pooled over seeds), in-sample 2021-24 and held-out 2025-26 (and post-cutoff)
  median Sharpe median single-formula gross Sharpe, IS and held-out
  book Sharpe   gross Sharpe of the equal-weight average of the pool's formulas (trading the whole pool)
  loadings      held-out correlation of the pool's raw equal-weight z-scored book with the textbook factors
  seed agree    mean held-out raw-book correlation over seed pairs
  breadth       matched-k=38 noise-trimmed participation ratio, held-out
  fewshot sim   mean over formulas of max |r_IS| to the prompt's 4 examples

  ~/.local/bin/uv run --project ~/tinker-first-session --with scipy --with yfinance python train/rl_analyze.py
Writes data/part3/results.json
"""
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RMT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RMT_ROOT))
sys.path.insert(0, str(ROOT))

from interp.analyze import _dedup_and_trim  # noqa: E402
from interp.prompts import FEWSHOT_EXAMPLES  # noqa: E402
from rmt.data import load_market  # noqa: E402
from rmt.experiment import _book_series, _eval_pool, _eval_textbook_benchmarks, _textbook_loadings  # noqa: E402
from rmt.spectral import matched_k_spectrum  # noqa: E402

DATA = ROOT / "data"


def sharpe(x):
    sd = float(np.std(x, ddof=1))
    return float(np.mean(x) / sd * math.sqrt(252)) if sd > 1e-12 else 0.0


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def pool_stats(name, spec, market, bench, fs_eval, trim=True):
    kept = _dedup_and_trim(spec, market, max_signals=80) if trim else spec
    ev = _eval_pool(kept, market)
    n = ev["gross_is"].shape[1]
    out = {"pool": name, "n_generated": len(spec), "n_kept": n}
    for win, k in (("is", "gross_is"), ("held_out", "gross_ho"), ("post_cutoff", "gross_pc")):
        m = ev[k]
        out[f"hits_{win}"] = int(np.sum(m.mean(0) > 0))
        out[f"median_sharpe_{win}"] = round(float(np.median([sharpe(m[:, j]) for j in range(n)])), 3)
        out[f"book_sharpe_{win}"] = round(sharpe(m.mean(1)), 3)
    out["loadings_ho_raw"] = _textbook_loadings(ev, bench)["held_out"]["raw"]
    out["loadings_is_raw"] = _textbook_loadings(ev, bench)["is"]["raw"]
    out["trimmed_pr_k38_ho"] = (round(float(matched_k_spectrum(ev["gross_ho"], k=38, reps=50, shuffle_reps=60, seed=42)["n_eff_pr_trimmed"]["mean"]), 3)
                                if n >= 38 else None)
    A, B = ev["gross_is"], fs_eval["gross_is"]
    za = (A - A.mean(0)) / np.maximum(A.std(0), 1e-12)
    zb = (B - B.mean(0)) / np.maximum(B.std(0), 1e-12)
    out["fewshot_mean_max_abs_r"] = round(float(np.max(np.abs(za.T @ zb) / len(za), axis=1).mean()), 3)
    book = {"is": _book_series(ev["gross_is"]), "held_out": _book_series(ev["gross_ho"])}
    exprs = [s["expression"] for s in ev["signals"]]
    top = sorted(ev["signals"], key=lambda s: -s["is"]["sharpe_gross"])[:5]
    out["top_is"] = [{"expr": s["expression"], "is_sharpe": round(s["is"]["sharpe_gross"], 2),
                      "ho_sharpe": round(s["held_out"]["sharpe_gross"], 2)} for s in top]
    return out, book, exprs


def arm_stats(label, pools, market, bench, fs_eval, trim=True):
    rows, books, exprs = [], [], []
    for name, spec in pools:
        r, b, e = pool_stats(name, spec, market, bench, fs_eval, trim=trim)
        rows.append(r)
        books.append(b)
        exprs.append(e)
    N = sum(r["n_kept"] for r in rows)
    agg = {"arm": label, "n_pools": len(rows), "n_formulas": N}
    for win in ("is", "held_out", "post_cutoff"):
        h = sum(r[f"hits_{win}"] for r in rows)
        agg[f"hit_rate_{win}"] = round(h / N, 4)
        agg[f"hits_{win}"] = h
        for key in ("median_sharpe", "book_sharpe"):
            v = [r[f"{key}_{win}"] for r in rows]
            agg[f"{key}_{win}"] = [round(float(np.mean(v)), 3), round(float(np.std(v)), 3)]
    for f in ("rev_5d", "rev_20d", "mom_60d", "low_vol_20d"):
        v = [r["loadings_ho_raw"][f] for r in rows]
        agg[f"load_ho_{f}"] = [round(float(np.mean(v)), 3), round(float(np.std(v)), 3)]
    pr = [r["trimmed_pr_k38_ho"] for r in rows if r["trimmed_pr_k38_ho"] is not None]
    agg["trimmed_pr_k38_ho"] = [round(float(np.mean(pr)), 3), round(float(np.std(pr)), 3), len(pr)] if pr else None
    pairs = [corr(books[i]["held_out"], books[j]["held_out"]) for i, j in itertools.combinations(range(len(books)), 2)]
    agg["seed_agreement_ho"] = [round(float(np.mean(pairs)), 3), round(float(np.std(pairs)), 3), len(pairs)] if pairs else None
    allx = [x for e in exprs for x in e]
    agg["share_formulas_shared_across_seeds"] = round(1 - len(set(allx)) / max(1, len(allx)), 3)
    agg["fewshot_mean_max_abs_r"] = round(float(np.mean([r["fewshot_mean_max_abs_r"] for r in rows])), 3)
    agg["n_kept_per_pool"] = [r["n_kept"] for r in rows]
    agg["n_generated_per_pool"] = [r["n_generated"] for r in rows]
    return agg, rows, books


def load_pool(path):
    raw = json.loads(Path(path).read_text())
    return raw["pool"], raw["accepted"]


def main():
    market = load_market()
    bench, bench_summary = _eval_textbook_benchmarks(market)
    fs_eval = _eval_pool([{"id": n, "name": n, "family": "fewshot", "hypothesis": "", "expression": e}
                          for n, e in FEWSHOT_EXAMPLES], market)

    arms = {
        "untrained_r1-8": sorted(DATA.glob("part2/exp1/inkling2_mini_completion_r*.json")),
        "untrained_r1-4": [DATA / f"part2/exp1/inkling2_mini_completion_r{i}.json" for i in range(1, 5)],
    }
    for d in sorted((DATA / "part3/pools").glob("*")):
        files = sorted(d.glob("*.json"))
        if files:
            arms[d.name] = files

    results = {"textbook_benchmarks": {k: {w: v[w]["sharpe_gross"] for w in ("is", "held_out", "post_cutoff")}
                                       for k, v in bench_summary.items()},
               "arms": {}, "pools": {}, "cross_arm_book_corr_ho": {}}
    books_by_arm = {}
    for label, files in arms.items():
        agg, rows, books = arm_stats(label, [load_pool(f) for f in files], market, bench, fs_eval)
        results["arms"][label] = agg
        results["pools"][label] = rows
        books_by_arm[label] = books
        print(json.dumps({k: v for k, v in agg.items()}), flush=True)

    # Random DSL (Part I reference), already accepted by Part I's rule; first 80 of each, same as Part I
    rd = [(f"random_dsl_s{i}", json.loads((RMT_ROOT / f"data/pools/random_dsl_s{i}.json").read_text())["accepted"][:80])
          for i in range(1, 6)]
    agg, rows, books = arm_stats("random_dsl", rd, market, bench, fs_eval, trim=True)
    results["arms"]["random_dsl"] = agg
    results["pools"]["random_dsl"] = rows
    books_by_arm["random_dsl"] = books
    print(json.dumps(agg), flush=True)

    base = books_by_arm["untrained_r1-8"]
    for label, books in books_by_arm.items():
        if label.startswith("untrained"):
            continue
        c = [corr(a["held_out"], b["held_out"]) for a in books for b in base]
        results["cross_arm_book_corr_ho"][f"{label}__vs__untrained"] = [round(float(np.mean(c)), 3), round(float(np.std(c)), 3), len(c)]
    rl = [k for k in books_by_arm if k.startswith("pilot")]
    for a, b in itertools.combinations(rl, 2):
        c = [corr(x["held_out"], y["held_out"]) for x in books_by_arm[a] for y in books_by_arm[b]]
        results["cross_arm_book_corr_ho"][f"{a}__vs__{b}"] = [round(float(np.mean(c)), 3), round(float(np.std(c)), 3), len(c)]

    out = DATA / "part3/results.json"
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
