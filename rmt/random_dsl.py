"""Random DSL grammar null and random + orthogonal-filter control.

Samples depth-limited, dimensionally sensible expressions randomly from the exact same
DSL grammar available to Claude, applying the identical validity filters:
  - >= 250 active IS days, finite nonzero std
  - |r| < 0.995 clone filter (`random_dsl`)
  - |r| < 0.35 orthogonal filter (`random_ortho`, matching `harness_ortho`)

This separates market/OHLCV geometric rank limits from LLM-specific homogenization,
and tests whether an LLM adds value beyond a blind correlation filter.
"""
import argparse
import hashlib
import json
import numpy as np

from rmt.backtest import evaluate_signal
from rmt.data import load_market
from rmt.dsl import evaluate, make_sector_demean
from rmt.env import DATA

POOLS_DIR = DATA / "pools"

WINDOWS = [2, 3, 5, 8, 10, 15, 20, 30, 40, 60, 90, 120, 200]
CORR_WINDOWS = [5, 10, 20, 40, 60]
RAW_VARS = ["open", "high", "low", "close", "volume", "vwap", "returns", "adv20"]
XS_OPS = ["rank", "zscore", "demean", "sector_demean"]
TS_UNARY = ["ts_mean", "ts_std", "delta", "delay", "decay_linear", "ts_rank", "ts_min", "ts_max"]


def sample_atom(rng: np.random.Generator) -> str:
    """Sample a dimensionally sensible leaf expression from the DSL primitives."""
    kind = int(rng.integers(0, 12))
    d = int(rng.choice(WINDOWS))
    dc = int(rng.choice(CORR_WINDOWS))
    if kind == 0:
        return "returns"
    if kind == 1:
        return "(close - open) / (open + 1e-6)"
    if kind == 2:
        return "(high - low) / (close + 1e-6)"
    if kind == 3:
        return "(close - vwap) / (vwap + 1e-6)"
    if kind == 4:
        return "(close - low) / (high - low + 1e-6)"
    if kind == 5:
        return f"delta(close, {d}) / (delay(close, {d}) + 1e-6)"
    if kind == 6:
        return f"delta(log(volume), {d})"
    if kind == 7:
        return "volume / (adv20 + 1e-6)"
    if kind == 8:
        return f"ts_std(returns, {max(3, d)})"
    if kind == 9:
        v = str(rng.choice(RAW_VARS))
        return f"ts_rank({v}, {max(3, d)})"
    if kind == 10:
        v = str(rng.choice(RAW_VARS))
        op = "ts_argmax" if rng.random() < 0.5 else "ts_argmin"
        return f"{op}({v}, {max(3, d)})"
    v1, v2 = rng.choice(RAW_VARS, size=2, replace=False)
    return f"ts_corr({v1}, {v2}, {dc})"


def sample_expression(rng: np.random.Generator, max_depth: int = 3) -> str:
    """Sample a random depth-limited DSL expression using cross-sectional normalization before mixing."""
    def _build(depth: int) -> str:
        if depth <= 0 or rng.random() < 0.35:
            expr = sample_atom(rng)
            if rng.random() < 0.45:
                xs = str(rng.choice(XS_OPS))
                expr = f"{xs}({expr})"
            return expr

        roll = rng.random()
        if roll < 0.42:
            # Unary time-series transform
            sub = _build(depth - 1)
            op = str(rng.choice(TS_UNARY))
            d = int(rng.choice(WINDOWS[:10]))
            if op in ("ts_std", "ts_rank"):
                d = max(3, d)
            return f"{op}({sub}, {d})"
        if roll < 0.62:
            # Cross-sectional transform
            sub = _build(depth - 1)
            xs = str(rng.choice(XS_OPS))
            return f"{xs}({sub})"
        if roll < 0.78:
            # Rolling correlation between two normalized sub-expressions
            a = _build(depth - 1)
            b = _build(depth - 1)
            dc = int(rng.choice(CORR_WINDOWS))
            return f"ts_corr({a}, {b}, {dc})"
        # Binary combination of rank/zscore-normalized terms so units never clash
        a = f"{rng.choice(XS_OPS)}({_build(depth - 1)})"
        b = f"{rng.choice(XS_OPS)}({_build(depth - 1)})"
        op = str(rng.choice(["+", "-", "*"]))
        return f"({a} {op} {b})"

    expr = _build(int(rng.integers(1, max_depth + 1)))
    if rng.random() < 0.5:
        expr = f"-({expr})"
    return expr


def generate_random_pool(
    pool_name: str,
    target: int = 80,
    seed: int = 101,
    max_corr: float = 0.995,
    max_attempts: int = 4000,
    market: dict | None = None,
    save: bool = True,
) -> dict:
    """Sample `target` valid random DSL signals with identical IS filters as the AI pools."""
    market = load_market() if market is None else market
    env = market["env"]
    fwd_ret = market["fwd_ret"]
    is_mask = market["is_mask"]
    held_out_mask = market["held_out_mask"]
    post_cutoff_mask = market["post_cutoff_mask"]
    funcs = {"sector_demean": make_sector_demean(market["sector_ids"])}

    rng = np.random.default_rng(seed)
    seen = set()
    accepted = []
    accepted_is = []
    rejected_corr = 0
    failed_eval = 0
    total_trials = 0

    while len(accepted) < target and total_trials < max_attempts:
        total_trials += 1
        expr = sample_expression(rng, max_depth=3)
        h = hashlib.sha1(expr.encode()).hexdigest()[:12]
        if h in seen:
            continue
        try:
            sig = evaluate(expr, env, funcs)
            bt = evaluate_signal(sig, fwd_ret, is_mask, held_out_mask, post_cutoff_mask)
        except Exception:
            failed_eval += 1
            continue

        r_is = bt["gross"][is_mask]
        sd = float(np.std(r_is))
        if bt["is"]["days"] < 250 or sd < 1e-9 or not np.isfinite(sd):
            failed_eval += 1
            continue

        z = (r_is - np.mean(r_is)) / sd
        if accepted_is:
            mat = np.column_stack(accepted_is)
            best_c = float(np.max(np.abs((z @ mat) / len(z))))
        else:
            best_c = 0.0

        if best_c >= max_corr:
            rejected_corr += 1
            continue

        seen.add(h)
        accepted_is.append(z)
        accepted.append({
            "id": f"{pool_name}_{len(accepted) + 1:03d}",
            "name": f"rand_{seed}_{len(accepted) + 1:03d}",
            "family": "random_dsl",
            "hypothesis": "Random expression sampled from DSL grammar",
            "expression": expr,
            "max_corr_on_entry": round(best_c, 4),
            "is": bt["is"],
            "held_out": bt["held_out"],
            "post_cutoff": bt["post_cutoff"],
        })

    state = {
        "pool": pool_name,
        "model": f"random_dsl_seed_{seed}",
        "mode": "ortho" if max_corr < 0.9 else "naive",
        "seed": int(seed),
        "max_corr": float(max_corr),
        "accepted": accepted,
        "rejected_corr_count": int(rejected_corr),
        "failed_eval_count": int(failed_eval),
        "total_trials": int(total_trials),
        "acceptance_rate": round(len(accepted) / max(1, total_trials), 4),
    }
    if save:
        POOLS_DIR.mkdir(parents=True, exist_ok=True)
        (POOLS_DIR / f"{pool_name}.json").write_text(json.dumps(state, indent=2) + "\n")
    return state


def generate_all_random_nulls(target: int = 80, seeds: tuple[int, ...] = (101, 102, 103, 104, 105), force: bool = False):
    market = load_market()
    for i, seed in enumerate(seeds, 1):
        for prefix, max_corr in (("random_dsl", 0.995), ("random_ortho", 0.35)):
            name = f"{prefix}_s{i}"
            path = POOLS_DIR / f"{name}.json"
            if path.exists() and not force:
                continue
            res = generate_random_pool(name, target=target, seed=seed, max_corr=max_corr, market=market, save=True)
            print(
                f"[{name}] accepted={len(res['accepted'])}/{target}, trials={res['total_trials']}, "
                f"accept_rate={res['acceptance_rate']*100:.1f}%, corr_rej={res['rejected_corr_count']}",
                flush=True,
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=80)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    generate_all_random_nulls(target=args.target, force=args.force)
