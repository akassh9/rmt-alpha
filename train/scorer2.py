"""Pilot 2 scoring: a train window (2021-23) for the reward, a validation window (2024) for picking
checkpoints, and a novelty-archive reward.

Windows and leakage
  TrainScorer cuts the price panel at 2023-12-31 and also drops the last 2 trading days of 2023 from
  the reward window, because a day's forward return (open t+1 -> open t+2) on those days uses
  2024 prices. So no price from 2024 or later can reach the reward.
  ValScorer cuts the panel at 2024-12-31 and scores 2024 only (again without the last 2 days of 2024).
  2025-26 (held-out) and post-cutoff are never loaded by either.
  `self_check` confirms a formula's train-window returns are identical on the cut and the full panel.

Novelty-archive reward (see NoveltyArchive)
  novelty(f) = mean(g_f - A b) / std(g_f) * sqrt(252)
  where g_f is f's daily gross return on the train window, A holds the archive formulas' train-window
  returns, and b is the OLS fit of g_f on [1, A]. This is f's annualised Sharpe after removing whatever
  the archive already earns. A formula already in the archive, or its sign flip, scores ~0; a formula
  unrelated to the archive scores its own Sharpe. With an empty archive it is just the Sharpe.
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
MIN_DAYS = 250
TRAIN = ("2021-01-01", "2023-12-31")
VAL = ("2024-01-01", "2024-12-31")


class WindowScorer:
    min_days = MIN_DAYS

    def __init__(self, window: tuple[str, str], market: dict | None = None):
        m = market or load_market()
        dates = m["dates"]
        start, end = (np.datetime64(window[0]), np.datetime64(window[1])) if np.issubdtype(dates.dtype, np.datetime64) else window
        last = int(np.max(np.nonzero(dates <= end)[0]))
        n = last + 1
        self.n_rows = n
        self.env = {k: v[:n] for k, v in m["env"].items()}
        self.fwd_ret = m["fwd_ret"][:n]
        valid_fwd = np.sum(np.isfinite(self.fwd_ret), axis=1) >= 30
        mask = (dates[:n] >= start) & (dates[:n] <= end) & valid_fwd
        mask[n - 2:] = False  # fwd returns on the last 2 days use prices after the window
        self.mask = mask
        self.empty = np.zeros(n, dtype=bool)
        self.funcs = {"sector_demean": make_sector_demean(m["sector_ids"])}
        self.window = window
        self.first_last = (str(dates[np.nonzero(mask)[0][0]]), str(dates[np.nonzero(mask)[0][-1]]), str(dates[last]))

    def series(self, expr: str) -> dict:
        ok, reason = is_valid_dsl_expr(expr)
        if not ok:
            return {"status": "invalid", "reason": reason}
        try:
            with np.errstate(all="ignore"):
                sig = evaluate(expr, self.env, self.funcs)
                bt = evaluate_signal(sig, self.fwd_ret, self.mask, self.empty, None)
        except Exception as e:  # noqa: BLE001
            return {"status": "eval_error", "reason": f"{type(e).__name__}: {str(e)[:80]}"}
        g = bt["gross"][self.mask]
        sd = float(np.std(g))
        if bt["is"]["days"] < self.min_days or not np.isfinite(sd) or sd < 1e-10:
            return {"status": "degenerate", "reason": f"days={bt['is']['days']}"}
        return {"status": "ok", "g": g, "sharpe": float(bt["is"]["sharpe_gross"]), "ic": float(bt["is"]["ic_mean"])}


class TrainScorer(WindowScorer):
    def __init__(self, market=None):
        super().__init__(TRAIN, market)


class ValScorer(WindowScorer):
    min_days = 200  # the 2024 window has only 250 trading days

    def __init__(self, market=None):
        super().__init__(VAL, market)


def novelty_sharpe(g: np.ndarray, A: np.ndarray | None) -> float:
    sd = float(np.std(g, ddof=1))
    if A is None or A.shape[1] == 0:
        resid = g
    else:
        X = np.column_stack([np.ones(len(g)), A])
        beta, *_ = np.linalg.lstsq(X, g, rcond=None)
        resid = g - A @ beta[1:]  # keep the intercept: what the archive doesn't explain, plus alpha
    return float(np.mean(resid) / sd * np.sqrt(252)) if sd > 1e-12 else 0.0


class NoveltyArchive:
    """Running archive of earlier high-reward formulas.

    After each training step, the batch's valid formulas are considered in order of novelty; one is
    added if its novelty against the archive (including formulas added earlier in the same step) is
    >= ADD_THRESHOLD, at most ADD_PER_STEP per step. The archive holds at most CAP formulas; when full,
    the oldest is dropped (first in, first out). Membership is persisted (archive.jsonl) so a resumed
    run rebuilds the exact same archive.
    """

    ADD_THRESHOLD = 0.5
    ADD_PER_STEP = 2
    CAP = 50

    def __init__(self):
        self.exprs: list[str] = []
        self.series: list[np.ndarray] = []

    def matrix(self):
        return np.column_stack(self.series) if self.series else None

    def add(self, expr, g):
        self.exprs.append(expr)
        self.series.append(g)
        if len(self.exprs) > self.CAP:
            self.exprs.pop(0)
            self.series.pop(0)

    def update(self, candidates: list[tuple[str, np.ndarray]]) -> list[dict]:
        A0 = self.matrix()
        ranked = sorted(candidates, key=lambda c: -novelty_sharpe(c[1], A0))
        added = []
        for expr, g in ranked:
            if len(added) >= self.ADD_PER_STEP:
                break
            if expr in self.exprs:
                continue
            nv = novelty_sharpe(g, self.matrix())
            if nv >= self.ADD_THRESHOLD:
                self.add(expr, g)
                added.append({"expr": expr, "novelty": round(nv, 4)})
        return added


def score_batch(scorer: TrainScorer, archive: NoveltyArchive, exprs: list[str], share_corr: float = 0.9) -> list[dict]:
    """Reward = novelty vs the archive, with fitness sharing inside the batch: a formula whose train
    returns correlate |r| >= share_corr with n batch-mates (itself included) gets novelty / n when its
    novelty is positive, so 64 copies of one new idea share one idea's worth of reward."""
    cache: dict[str, dict] = {}
    res = []
    for e in exprs:
        if e not in cache:
            cache[e] = scorer.series(e)
        res.append(dict(cache[e]))
    A = archive.matrix()
    ok = [i for i, r in enumerate(res) if r["status"] == "ok"]
    for i in ok:
        res[i]["novelty"] = novelty_sharpe(res[i]["g"], A)
    if ok:
        Z = np.column_stack([res[i]["g"] for i in ok])
        Z = (Z - Z.mean(0)) / Z.std(0)
        C = np.abs(Z.T @ Z) / len(Z)
        n_share = (C >= share_corr).sum(axis=1)
        off = C.copy()
        np.fill_diagonal(off, 0.0)
        for j, i in enumerate(ok):
            nv = res[i]["novelty"]
            res[i]["n_share"] = int(n_share[j])
            res[i]["max_abs_corr_batch"] = float(off[j].max()) if len(ok) > 1 else 0.0
            shared = nv / n_share[j] if nv > 0 else nv
            res[i]["reward"] = float(np.clip(shared, -REWARD_CLIP, REWARD_CLIP))
    for r in res:
        if r["status"] != "ok":
            r["reward"] = INVALID
    return res


def self_check(exprs: list[str]) -> None:
    m = load_market()
    funcs = {"sector_demean": make_sector_demean(m["sector_ids"])}
    for cls in (TrainScorer, ValScorer):
        sc = cls(m)
        full_mask = np.zeros(len(m["dates"]), dtype=bool)
        full_mask[: sc.n_rows] = sc.mask
        print(f"{cls.__name__}: window days {sc.first_last[0]}..{sc.first_last[1]}, panel ends {sc.first_last[2]}, {int(sc.mask.sum())} days")
        for e in exprs:
            bt = evaluate_signal(evaluate(e, m["env"], funcs), m["fwd_ret"], full_mask, np.zeros_like(full_mask), None)
            r = sc.series(e)
            assert np.allclose(bt["gross"][full_mask], r["g"], atol=1e-12), e
            assert abs(bt["is"]["sharpe_gross"] - r["sharpe"]) < 1e-9, e
        print(f"  cut == full for {len(exprs)} formulas")


if __name__ == "__main__":
    import json

    pool = json.loads((INTERP_ROOT / "data/part2/exp1/inkling2_mini_completion_r1.json").read_text())["accepted"]
    exprs = [p["expression"] for p in pool]
    self_check(exprs[:8])
    sc = TrainScorer()
    arch = NoveltyArchive()
    f = exprs[0]
    g = sc.series(f)["g"]
    print("own sharpe", round(sc.series(f)["sharpe"], 3), "novelty empty", round(novelty_sharpe(g, None), 3))
    arch.add(f, g)
    print("novelty of same formula vs archive", round(novelty_sharpe(g, arch.matrix()), 6),
          "sign flip", round(novelty_sharpe(-g, arch.matrix()), 6))
    res = score_batch(sc, NoveltyArchive(), exprs[:20] + [exprs[0]] * 10)
    print("rewards (first 20 unique, then 10 copies of #0):", [round(r["reward"], 2) for r in res])
