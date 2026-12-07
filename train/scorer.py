"""In-sample-only reward for the RL pilot.

The market panel is CUT at the last in-sample day (2024-12-31) before any formula is evaluated, so
held-out (2025-26) and post-cutoff prices never enter the reward, not even through a rolling window.
Formulas are causal, so a formula's in-sample values are identical on the cut and the full panel
(checked in `self_check`).

Reward for one formula (its sign as written: higher value = long):
  -1.5                       invalid DSL, evaluation error, < 250 active IS days, or constant book
  clip(IS gross Sharpe, -1.5, 1.5)   otherwise (so a broken formula scores like a very bad one)
Optional crowding penalty (off in the pilot by default): - lam * max(0, max|r| to other formulas in
the same batch - 0.7), on IS daily returns.

Imports `rmt` from this repo. Needs numpy, pandas, scipy (and yfinance, imported by
rmt.data at module level but never called here).
"""
import sys
from pathlib import Path

import numpy as np

RMT_ROOT = Path(__file__).resolve().parent.parent
INTERP_ROOT = Path(__file__).resolve().parent.parent
for p in (str(RMT_ROOT), str(INTERP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from rmt.backtest import evaluate_signal  # noqa: E402
from rmt.data import load_market  # noqa: E402
from rmt.dsl import evaluate, make_sector_demean  # noqa: E402

from interp.prompts import is_valid_dsl_expr  # noqa: E402

INVALID = -1.5
REWARD_CLIP = 1.5
MIN_IS_DAYS = 250


class ISScorer:
    def __init__(self):
        m = load_market()
        is_mask = m["is_mask"]
        last_is = int(np.max(np.nonzero(is_mask)[0]))
        n = last_is + 1  # rows 0..last_is: nothing after 2024-12-31 except fwd_ret on the last IS day
        self.n_rows = n
        self.env = {k: v[:n] for k, v in m["env"].items()}
        self.fwd_ret = m["fwd_ret"][:n]
        self.is_mask = is_mask[:n]
        self.empty = np.zeros(n, dtype=bool)
        self.funcs = {"sector_demean": make_sector_demean(m["sector_ids"])}
        self.dates_end = str(m["dates"][last_is])

    def score_one(self, expr: str) -> dict:
        ok, reason = is_valid_dsl_expr(expr)
        if not ok:
            return {"reward": INVALID, "status": "invalid", "reason": reason}
        try:
            with np.errstate(all="ignore"):
                sig = evaluate(expr, self.env, self.funcs)
                bt = evaluate_signal(sig, self.fwd_ret, self.is_mask, self.empty, None)
        except Exception as e:  # noqa: BLE001
            return {"reward": INVALID, "status": "eval_error", "reason": f"{type(e).__name__}: {str(e)[:80]}"}
        g = bt["gross"][self.is_mask]
        if bt["is"]["days"] < MIN_IS_DAYS or not np.isfinite(np.std(g)) or np.std(g) < 1e-10:
            return {"reward": INVALID, "status": "degenerate", "reason": f"days={bt['is']['days']}"}
        sh = float(bt["is"]["sharpe_gross"])
        return {
            "reward": float(np.clip(sh, -REWARD_CLIP, REWARD_CLIP)),
            "status": "ok",
            "is_sharpe_gross": sh,
            "is_ic": float(bt["is"]["ic_mean"]),
            "_is_series": g,
        }

    def score_batch(self, exprs: list[str], crowd_lam: float = 0.0, crowd_thresh: float = 0.7) -> list[dict]:
        cache: dict[str, dict] = {}
        out = []
        for e in exprs:
            if e not in cache:
                cache[e] = self.score_one(e)
            out.append(dict(cache[e]))
        ok_idx = [i for i, r in enumerate(out) if r["status"] == "ok"]
        if len(ok_idx) >= 2:
            Z = np.column_stack([out[i]["_is_series"] for i in ok_idx])
            Z = (Z - Z.mean(0)) / Z.std(0)
            C = np.abs(Z.T @ Z) / len(Z)
            np.fill_diagonal(C, 0.0)
            maxc = C.max(axis=1)
            for j, i in enumerate(ok_idx):
                out[i]["max_abs_corr_batch"] = float(maxc[j])
                if crowd_lam > 0:
                    out[i]["reward"] -= crowd_lam * max(0.0, float(maxc[j]) - crowd_thresh)
        for r in out:
            r.pop("_is_series", None)
        return out


def self_check(exprs: list[str]) -> None:
    """IS Sharpe on the cut panel must equal IS Sharpe on the full panel."""
    m = load_market()
    funcs = {"sector_demean": make_sector_demean(m["sector_ids"])}
    sc = ISScorer()
    for e in exprs:
        bt = evaluate_signal(evaluate(e, m["env"], funcs), m["fwd_ret"], m["is_mask"], m["held_out_mask"], m["post_cutoff_mask"])
        r = sc.score_one(e)
        print(f"full={bt['is']['sharpe_gross']:+.6f} cut={r.get('is_sharpe_gross', float('nan')):+.6f}  {e}")
        assert abs(bt["is"]["sharpe_gross"] - r["is_sharpe_gross"]) < 1e-9


if __name__ == "__main__":
    import json
    import time

    sc = ISScorer()
    print("IS panel ends", sc.dates_end, "rows", sc.n_rows)
    pool = json.loads((INTERP_ROOT / "data/part2/exp1/inkling2_mini_completion_r1.json").read_text())["accepted"]
    exprs = [p["expression"] for p in pool]
    self_check(exprs[:5])
    t0 = time.time()
    res = sc.score_batch(exprs)
    dt = time.time() - t0
    rw = np.array([r["reward"] for r in res])
    sh = np.array([r.get("is_sharpe_gross", np.nan) for r in res])
    print(f"{len(exprs)} formulas in {dt:.1f}s; reward mean {rw.mean():+.3f}; "
          f"IS sharpe pct (10,50,90) {np.nanpercentile(sh, [10, 50, 90]).round(2)}; "
          f"share IS sharpe>0 {np.nanmean(sh > 0):.2f}; status {dict(zip(*np.unique([r['status'] for r in res], return_counts=True)))}")
