"""Score pilot-2 pools and baselines like interp/analyze.py, with the in-sample period split into the
reward window (2021-23) and the validation year (2024), and compare across independent runs.

Every pool goes through Part I's acceptance rule (interp.analyze._dedup_and_trim, P <= 80), then
rmt.experiment._eval_pool. Windows: train 2021-23, val 2024, held-out 2025-26, post-cutoff Aug 2026+.

  ~/.local/bin/uv run --project ~/tinker-first-session --with scipy --with yfinance python train/rl2_analyze.py
Writes data/part3/results2.json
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
WINDOWS = ("train", "val", "held_out", "post_cutoff")


def sharpe(x):
    sd = float(np.std(x, ddof=1))
    return float(np.mean(x) / sd * math.sqrt(252)) if sd > 1e-12 else 0.0


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def mstd(v):
    return [round(float(np.mean(v)), 3), round(float(np.std(v)), 3), len(v)] if len(v) else None


def pool_stats(name, spec, market, bench, fs_eval, split):
    kept = _dedup_and_trim(spec, market, max_signals=80)
    ev = _eval_pool(kept, market)
    n = ev["gross_is"].shape[1]
    mats = {"train": ev["gross_is"][split], "val": ev["gross_is"][~split], "held_out": ev["gross_ho"], "post_cutoff": ev["gross_pc"]}
    out = {"pool": name, "n_generated": len(spec), "n_kept": n}
    for w, m in mats.items():
        out[f"hits_{w}"] = int(np.sum(m.mean(0) > 0))
        out[f"median_sharpe_{w}"] = round(float(np.median([sharpe(m[:, j]) for j in range(n)])), 3)
        out[f"pool_sharpe_{w}"] = round(sharpe(m.mean(1)), 3)
    out["loadings_ho_raw"] = _textbook_loadings(ev, bench)["held_out"]["raw"]
    out["trimmed_pr_k38_ho"] = (round(float(matched_k_spectrum(ev["gross_ho"], k=38, reps=50, shuffle_reps=60, seed=42)["n_eff_pr_trimmed"]["mean"]), 3)
                                if n >= 38 else None)
    A, B = ev["gross_is"], fs_eval["gross_is"]
    za = (A - A.mean(0)) / np.maximum(A.std(0), 1e-12)
    zb = (B - B.mean(0)) / np.maximum(B.std(0), 1e-12)
    out["fewshot_mean_max_abs_r"] = round(float(np.max(np.abs(za.T @ zb) / len(za), axis=1).mean()), 3)
    top = sorted(ev["signals"], key=lambda s: -sharpe(mats["train"][:, ev["signals"].index(s)]))[:5]
    out["top_train"] = [{"expr": s["expression"], "train": round(sharpe(mats["train"][:, ev["signals"].index(s)]), 2),
                         "val": round(sharpe(mats["val"][:, ev["signals"].index(s)]), 2),
                         "held_out": round(s["held_out"]["sharpe_gross"], 2)} for s in top]
    return out, _book_series(ev["gross_ho"]), [s["expression"] for s in ev["signals"]]


def arm_stats(label, pools, market, bench, fs_eval, split):
    rows, books, exprs = [], [], []
    for name, spec in pools:
        r, b, e = pool_stats(name, spec, market, bench, fs_eval, split)
        rows.append(r)
        books.append(b)
        exprs.append(e)
    N = sum(r["n_kept"] for r in rows)
    agg = {"arm": label, "n_pools": len(rows), "n_formulas": N, "n_kept_per_pool": [r["n_kept"] for r in rows]}
    for w in WINDOWS:
        agg[f"hit_rate_{w}"] = round(sum(r[f"hits_{w}"] for r in rows) / N, 4)
        agg[f"median_sharpe_{w}"] = mstd([r[f"median_sharpe_{w}"] for r in rows])
        agg[f"pool_sharpe_{w}"] = mstd([r[f"pool_sharpe_{w}"] for r in rows])
    for f in ("rev_5d", "rev_20d", "mom_60d", "low_vol_20d"):
        agg[f"load_ho_{f}"] = mstd([r["loadings_ho_raw"][f] for r in rows])
    agg["trimmed_pr_k38_ho"] = mstd([r["trimmed_pr_k38_ho"] for r in rows if r["trimmed_pr_k38_ho"] is not None])
    agg["seed_agreement_ho"] = mstd([corr(books[i], books[j]) for i, j in itertools.combinations(range(len(books)), 2)])
    agg["fewshot_mean_max_abs_r"] = round(float(np.mean([r["fewshot_mean_max_abs_r"] for r in rows])), 3)
    allx = [x for e in exprs for x in e]
    agg["share_formulas_shared_across_pools"] = round(1 - len(set(allx)) / max(1, len(allx)), 3)
    return agg, rows, books


def load(path):
    raw = json.loads(Path(path).read_text())
    return raw["pool"], raw["accepted"]


def main():
    market = load_market()
    dates = market["dates"]
    split = dates[market["is_mask"]] <= np.datetime64("2023-12-31") if np.issubdtype(dates.dtype, np.datetime64) \
        else dates[market["is_mask"]] <= "2023-12-31"
    bench, bench_summary = _eval_textbook_benchmarks(market)
    fs_eval = _eval_pool([{"id": n, "name": n, "family": "fewshot", "hypothesis": "", "expression": e}
                          for n, e in FEWSHOT_EXAMPLES], market)

    arms = {"untrained": sorted(DATA.glob("part2/exp1/inkling2_mini_completion_r*.json"))}
    runs = sorted(p.name for p in (DATA / "part3").glob("pilot2_s*") if p.is_dir())
    selected = {}
    for run in runs:
        sel = DATA / "part3" / run / "selection.json"
        if sel.exists():
            st = json.loads(sel.read_text())["selected_step"]
            selected[run] = st
            if st:
                arms[f"{run}_selected"] = sorted((DATA / f"part3/pools/{run}_s{st:03d}").glob("*.json"))
        last = DATA / f"part3/pools/{run}_s030"
        if last.exists() and selected.get(run) != 30:
            arms[f"{run}_s030"] = sorted(last.glob("*.json"))
    arms["untrained_top80_train"] = sorted((DATA / "part3/pools2/untrained_top80_train").glob("*.json"))
    arms["random_top80_train"] = sorted((DATA / "part3/pools2/random_top80_train").glob("*.json"))
    arms["pilot1_A_s030"] = sorted((DATA / "part3/pools/pilot_a_s030").glob("*.json"))
    arms = {k: v for k, v in arms.items() if v}

    res = {"windows": {"train": "2021-01-01..2023-12-31", "val": "2024", "held_out": "2025-01-01..", "post_cutoff": "2026-08-01.."},
           "selected_steps": selected, "arms": {}, "pools": {}, "cross": {}}
    books = {}
    for label, files in arms.items():
        agg, rows, b = arm_stats(label, [load(f) for f in files], market, bench, fs_eval, split)
        res["arms"][label], res["pools"][label], books[label] = agg, rows, b
        print(json.dumps({k: agg[k] for k in ("arm", "n_formulas", "hit_rate_train", "hit_rate_val", "hit_rate_held_out",
                                              "pool_sharpe_train", "pool_sharpe_val", "pool_sharpe_held_out", "seed_agreement_ho",
                                              "trimmed_pr_k38_ho")}), flush=True)
    rd = [(f"random_dsl_s{i}", json.loads((RMT_ROOT / f"data/pools/random_dsl_s{i}.json").read_text())["accepted"][:80]) for i in range(1, 6)]
    agg, rows, b = arm_stats("random_dsl", rd, market, bench, fs_eval, split)
    res["arms"]["random_dsl"], res["pools"]["random_dsl"], books["random_dsl"] = agg, rows, b

    # Do independently trained runs land on the same book? (held-out raw book correlation)
    sel_arms = [k for k in books if k.endswith("_selected")]
    for a, c in itertools.combinations(sel_arms, 2):
        res["cross"][f"{a}__vs__{c}"] = mstd([corr(x, y) for x in books[a] for y in books[c]])
    res["cross"]["pilot2_selected_across_runs"] = mstd([corr(x, y) for a, c in itertools.combinations(sel_arms, 2)
                                                        for x in books[a] for y in books[c]])
    res["cross"]["pilot2_selected_within_runs"] = mstd([corr(x, y) for a in sel_arms for x, y in itertools.combinations(books[a], 2)])
    for ref in ("untrained", "pilot1_A_s030", "untrained_top80_train", "random_top80_train"):
        if ref in books:
            for a in sel_arms:
                res["cross"][f"{a}__vs__{ref}"] = mstd([corr(x, y) for x in books[a] for y in books[ref]])
    if "untrained_top80_train" in books:
        res["cross"]["untrained_top80_train_across_draws"] = res["arms"]["untrained_top80_train"]["seed_agreement_ho"]

    # Pooled pilot-2 arm (all selected runs together)
    if sel_arms:
        allfiles = [f for a in sel_arms for f in arms[a]]
        agg, _, _ = arm_stats("pilot2_selected_all", [load(f) for f in allfiles], market, bench, fs_eval, split)
        res["arms"]["pilot2_selected_all"] = agg
    res["textbook_benchmarks"] = {k: {w: v[w]["sharpe_gross"] for w in ("is", "held_out", "post_cutoff")} for k, v in bench_summary.items()}
    out = DATA / "part3/results2.json"
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res["cross"], indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
