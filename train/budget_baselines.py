"""Matched-backtest-budget baselines for the RL pilot.

Each RL run looked at 30 steps x 64 = 1,920 formulas' in-sample backtests. Two ways to spend the same
in-sample information without training:
  random_top80   Part I's Random DSL grammar (rmt.random_dsl.sample_expression), 1,920 draws per seed,
                 sorted by IS gross Sharpe, then Part I's acceptance rule down to 80 (4 seeds)
  untrained_top80  the untrained model's 800 accepted completion formulas (r1-r8), same selection (1 pool)
Selection uses in-sample only; held-out is evaluated afterwards exactly like train/rl_analyze.py.

  ~/.local/bin/uv run --project ~/tinker-first-session --with scipy --with yfinance python train/budget_baselines.py
Writes data/part3/budget_baselines.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))
from rl_analyze import RMT_ROOT, arm_stats  # noqa: E402  (sets sys.path for rmt / interp)
from rmt.data import load_market  # noqa: E402
from rmt.experiment import _eval_pool, _eval_textbook_benchmarks  # noqa: E402
from rmt.random_dsl import sample_expression  # noqa: E402
from interp.analyze import _dedup_and_trim  # noqa: E402
from interp.prompts import FEWSHOT_EXAMPLES  # noqa: E402
from scorer import ISScorer  # noqa: E402

BUDGET = 30 * 64
SEEDS = [101, 202, 303, 404]


def top_by_is(spec, scorer):
    scored = []
    for s in spec:
        r = scorer.score_one(s["expression"])
        if r["status"] == "ok":
            scored.append((r["is_sharpe_gross"], s))
    scored.sort(key=lambda t: -t[0])
    return [s for _, s in scored], [sh for sh, _ in scored]


def main():
    market = load_market()
    bench, _ = _eval_textbook_benchmarks(market)
    fs_eval = _eval_pool([{"id": n, "name": n, "family": "fewshot", "hypothesis": "", "expression": e}
                          for n, e in FEWSHOT_EXAMPLES], market)
    scorer = ISScorer()
    out = {"budget": BUDGET, "arms": {}, "best1": {}}

    pools = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        seen, spec = set(), []
        while len(spec) < BUDGET:
            e = sample_expression(rng)
            if e in seen:
                continue
            seen.add(e)
            spec.append({"id": f"rnd{seed}_{len(spec)}", "name": f"rnd_{len(spec)}", "family": "random", "hypothesis": "", "expression": e})
        ranked, sh = top_by_is(spec, scorer)
        print(f"[random seed {seed}] valid {len(ranked)}/{BUDGET}, best IS Sharpe {sh[0]:.2f}", flush=True)
        pools.append((f"random_top80_s{seed}", _dedup_and_trim(ranked, market, max_signals=80)))
        out["best1"][f"random_s{seed}"] = ranked[0]["expression"]
    agg, rows, _ = arm_stats("random_top80", pools, market, bench, fs_eval, trim=False)
    out["arms"]["random_top80"] = agg
    out["random_top80_pools"] = rows
    print(json.dumps(agg), flush=True)

    unt = []
    for f in sorted((ROOT / "data/part2/exp1").glob("inkling2_mini_completion_r*.json")):
        unt += json.loads(f.read_text())["accepted"]
    ranked, _ = top_by_is(unt, scorer)
    agg, rows, _ = arm_stats("untrained_top80", [("untrained_top80", _dedup_and_trim(ranked, market, max_signals=80))],
                             market, bench, fs_eval, trim=False)
    out["arms"]["untrained_top80"] = agg
    out["untrained_top80_pool"] = rows
    out["best1"]["untrained"] = ranked[0]["expression"]
    print(json.dumps(agg), flush=True)

    # Held-out Sharpe of each "pick the single best in-sample formula" choice
    best = [{"id": k, "name": k, "family": "best1", "hypothesis": "", "expression": e} for k, e in out["best1"].items()]
    ev = _eval_pool(best, market)
    out["best1_scores"] = [{"which": s["id"], "expr": s["expression"], "is_sharpe": round(s["is"]["sharpe_gross"], 3),
                            "ho_sharpe": round(s["held_out"]["sharpe_gross"], 3), "pc_sharpe": round(s["post_cutoff"]["sharpe_gross"], 3)}
                           for s in ev["signals"]]
    print(json.dumps(out["best1_scores"], indent=1))
    (ROOT / "data/part3/budget_baselines.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
