"""Build the strictly in-sample (2021-2024) probing dataset from Part I signals
and verify that our 4 few-shot completion examples have balanced factor loadings.

Outputs:
  data/part2/part1_probe_dataset.json  (~800-1500 real signals with IS mom_60d, low_vol_20d,
                                  rev_20d correlations and PC1 loading — strictly IS!)
"""
import json
import sys
from pathlib import Path

import numpy as np

# Reuse Part I's exact market panel & evaluator
RMT_ROOT = Path(__file__).resolve().parent.parent  # repo root
sys.path.insert(0, str(RMT_ROOT))

from rmt.backtest import evaluate_signal
from rmt.data import load_market
from rmt.dsl import evaluate, make_sector_demean
from rmt.experiment import TEXTBOOK_BENCHMARKS

from interp.prompts import FEWSHOT_EXAMPLES, canonical_hash, is_valid_dsl_expr

OUT_DIR = RMT_ROOT / "data" / "part2"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    market = load_market()
    env = market["env"]
    fwd_ret = market["fwd_ret"]
    is_mask = market["is_mask"]
    ho_mask = market["held_out_mask"]
    pc_mask = market["post_cutoff_mask"]
    funcs = {"sector_demean": make_sector_demean(market["sector_ids"])}

    # 1. Evaluate textbook benchmarks on IS & HO
    bench_is, bench_ho = {}, {}
    for bn, expr in TEXTBOOK_BENCHMARKS.items():
        bt = evaluate_signal(evaluate(expr, env, funcs), fwd_ret, is_mask, ho_mask, pc_mask)
        bench_is[bn] = bt["gross"][is_mask]
        bench_ho[bn] = bt["gross"][ho_mask]

    # 2. Verify few-shot completion examples are balanced
    print("=== FEW-SHOT EXAMPLES FACTOR BALANCE CHECK ===")
    fs_is, fs_ho = [], []
    for name, expr in FEWSHOT_EXAMPLES:
        ok, msg = is_valid_dsl_expr(expr)
        assert ok, f"Few-shot example {name} failed AST check: {msg}"
        bt = evaluate_signal(evaluate(expr, env, funcs), fwd_ret, is_mask, ho_mask, pc_mask)
        g_is = bt["gross"][is_mask]
        g_ho = bt["gross"][ho_mask]
        fs_is.append((g_is - g_is.mean()) / g_is.std())
        fs_ho.append((g_ho - g_ho.mean()) / g_ho.std())
        c_mom = float(np.corrcoef(g_is, bench_is["mom_60d"])[0, 1])
        c_lv = float(np.corrcoef(g_is, bench_is["low_vol_20d"])[0, 1])
        c_rev = float(np.corrcoef(g_is, bench_is["rev_20d"])[0, 1])
        print(f"  {name:8s}: IS mom_60d={c_mom:+.2f}, low_vol={c_lv:+.2f}, rev_20d={c_rev:+.2f}")
    book_is = np.mean(np.column_stack(fs_is), axis=1)
    book_ho = np.mean(np.column_stack(fs_ho), axis=1)
    print(
        f"  COMBINED 4-SHOT BOOK (IS): mom_60d={np.corrcoef(book_is, bench_is['mom_60d'])[0,1]:+.3f}, "
        f"low_vol={np.corrcoef(book_is, bench_is['low_vol_20d'])[0,1]:+.3f}, "
        f"rev_20d={np.corrcoef(book_is, bench_is['rev_20d'])[0,1]:+.3f}"
    )
    print(
        f"  COMBINED 4-SHOT BOOK (HO): mom_60d={np.corrcoef(book_ho, bench_ho['mom_60d'])[0,1]:+.3f}, "
        f"low_vol={np.corrcoef(book_ho, bench_ho['low_vol_20d'])[0,1]:+.3f}, "
        f"rev_20d={np.corrcoef(book_ho, bench_ho['rev_20d'])[0,1]:+.3f}"
    )

    # 3. Build strictly IS probe dataset from Part I pools (all AI + random pools, deduplicated)
    pools_dir = RMT_ROOT / "data" / "pools"
    seen = set()
    records = []
    mat_is = []
    for path in sorted(pools_dir.glob("*.json")):
        raw = json.loads(path.read_text())
        pool_name = raw["pool"]
        for s in raw.get("accepted", []):
            expr = s["expression"]
            h = canonical_hash(expr)
            if h in seen:
                continue
            try:
                bt = evaluate_signal(evaluate(expr, env, funcs), fwd_ret, is_mask, ho_mask, pc_mask)
            except Exception:
                continue
            g_is = bt["gross"][is_mask]
            if bt["is"]["days"] < 250 or np.std(g_is) < 1e-10:
                continue
            seen.add(h)
            z = (g_is - g_is.mean()) / g_is.std()
            mat_is.append(z)
            records.append({
                "pool": pool_name,
                "expression": expr,
                "is_mom_60d": round(float(np.corrcoef(g_is, bench_is["mom_60d"])[0, 1]), 4),
                "is_low_vol_20d": round(float(np.corrcoef(g_is, bench_is["low_vol_20d"])[0, 1]), 4),
                "is_rev_20d": round(float(np.corrcoef(g_is, bench_is["rev_20d"])[0, 1]), 4),
                "is_rev_5d": round(float(np.corrcoef(g_is, bench_is["rev_5d"])[0, 1]), 4),
            })

    # Also compute each signal's IS PC1 loading (oriented positively with mom_60d for consistent sign)
    M = np.column_stack(mat_is)
    u, _, _ = np.linalg.svd(M, full_matrices=False)
    pc1 = u[:, 0]
    if np.corrcoef(pc1, bench_is["mom_60d"])[0, 1] < 0:
        pc1 = -pc1
    for i, rec in enumerate(records):
        rec["is_pc1"] = round(float(np.corrcoef(M[:, i], pc1)[0, 1]), 4)

    out_path = OUT_DIR / "part1_probe_dataset.json"
    out_path.write_text(json.dumps({"n": len(records), "signals": records}, indent=2) + "\n")
    moms = [r["is_mom_60d"] for r in records]
    print(f"\nWrote {len(records)} unique Part I signals -> {out_path}")
    print(f"  IS mom_60d range: [{min(moms):+.2f}, {max(moms):+.2f}], >+0.5: {sum(x > 0.5 for x in moms)}, <-0.5: {sum(x < -0.5 for x in moms)}")


if __name__ == "__main__":
    main()
