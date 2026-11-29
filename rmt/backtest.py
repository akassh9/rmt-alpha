"""Point-in-time cross-sectional long-short backtesting and Deflated Sharpe Ratio."""
import math
import warnings
import numpy as np
import pandas as pd
from scipy import stats


TRADING_DAYS = 252
DEFAULT_COST_BPS = 5.0  # realistic liquid large-cap one-way execution cost


def signal_to_weights(signal: np.ndarray, min_stocks: int = 30) -> np.ndarray:
    """Convert raw (T, N) signal into dollar-neutral, unit-gross-leverage weights.

    Rank-transforms each day so extreme outliers can't dominate the book, subtracts
    the cross-sectional mean (dollar-neutral), and normalizes sum(|w|) = 1.
    """
    arr = np.where(np.isfinite(signal), signal, np.nan)
    counts = np.sum(np.isfinite(arr), axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        stds = np.nanstd(arr, axis=1)
        ranks = pd.DataFrame(arr).rank(axis=1, method="average").to_numpy(dtype=np.float64, copy=True)
        row_mean = np.nanmean(ranks, axis=1, keepdims=True)
    centered = np.where(np.isfinite(ranks), ranks - row_mean, 0.0)
    l1 = np.sum(np.abs(centered), axis=1, keepdims=True)
    ok = (counts >= min_stocks) & np.isfinite(stds) & (stds > 1e-12) & (l1[:, 0] > 1e-12)
    weights = np.zeros_like(centered)
    weights[ok] = centered[ok] / l1[ok]
    return weights


def _daily_rank_ic(signal: np.ndarray, fwd_ret: np.ndarray, active: np.ndarray) -> np.ndarray:
    """Vectorized daily Spearman rank correlation between signal[t] and fwd_ret[t]."""
    valid = np.isfinite(signal) & np.isfinite(fwd_ret)
    s_clean = np.where(valid, signal, np.nan)
    r_clean = np.where(valid, fwd_ret, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sr = pd.DataFrame(s_clean).rank(axis=1, method="average").to_numpy(dtype=np.float64, copy=True)
        rr = pd.DataFrame(r_clean).rank(axis=1, method="average").to_numpy(dtype=np.float64, copy=True)
        sr = sr - np.nanmean(sr, axis=1, keepdims=True)
        rr = rr - np.nanmean(rr, axis=1, keepdims=True)
    sr = np.where(valid, sr, 0.0)
    rr = np.where(valid, rr, 0.0)
    num = np.sum(sr * rr, axis=1)
    den = np.sqrt(np.sum(sr * sr, axis=1) * np.sum(rr * rr, axis=1))
    counts = np.sum(valid, axis=1)
    ic = np.where(active & (counts >= 30) & (den > 1e-12), num / np.where(den > 1e-12, den, 1.0), np.nan)
    return ic


def smooth_weights(weights: np.ndarray, alpha: float = 0.2) -> np.ndarray:
    """Exponentially smooth daily weights (w_s[t] = (1 - alpha) * w_s[t-1] + alpha * w[t]),
    re-centered to dollar-neutral and unit L1 gross leverage. Cuts daily turnover (~5-day hold
    for alpha=0.2) without day-of-week rebalancing artifacts.
    """
    if alpha >= 1.0:
        return weights
    T, N = weights.shape
    out = np.zeros((T, N), dtype=np.float64)
    state = np.zeros(N, dtype=np.float64)
    started = False
    for t in range(T):
        row = weights[t]
        has_sig = np.sum(np.abs(row)) > 0.5
        if not started:
            if not has_sig:
                continue
            state = row.copy()
            started = True
        elif has_sig:
            state = (1.0 - alpha) * state + alpha * row
        else:
            state = (1.0 - alpha) * state
        centered = state - np.mean(state)
        l1 = float(np.sum(np.abs(centered)))
        if l1 > 1e-12:
            out[t] = centered / l1
    return out


def _evaluate_weights(
    w: np.ndarray,
    fwd_ret: np.ndarray,
    ic: np.ndarray,
    is_mask: np.ndarray,
    held_out_mask: np.ndarray,
    post_cutoff_mask: np.ndarray | None,
    cost_bps: float,
) -> dict:
    valid_ret = np.where(np.isfinite(fwd_ret), fwd_ret, 0.0)
    gross = np.sum(w * valid_ret, axis=1)
    prev_w = np.vstack([np.zeros((1, w.shape[1])), w[:-1]])
    turnover = np.sum(np.abs(w - prev_w), axis=1)
    net = gross - (cost_bps / 1e4) * turnover
    active = np.sum(np.abs(w), axis=1) > 0.5

    def _slice_stats(mask):
        if mask is None:
            return None
        m = mask & active
        n = int(m.sum())
        if n < 20:
            return {"days": n, "sharpe_gross": 0.0, "sharpe_net": 0.0, "ann_ret_gross": 0.0,
                    "ann_ret_net": 0.0, "ann_vol": 0.0, "ic_mean": 0.0, "icir": 0.0, "turnover": 0.0}
        g, nr, to = gross[m], net[m], turnover[m]
        g_sd = float(np.std(g, ddof=1))
        n_sd = float(np.std(nr, ddof=1))
        ic_m = ic[m]
        ic_m = ic_m[np.isfinite(ic_m)]
        ic_mean = float(np.mean(ic_m)) if len(ic_m) else 0.0
        ic_std = float(np.std(ic_m, ddof=1)) if len(ic_m) > 1 else 0.0
        return {
            "days": n,
            "sharpe_gross": float(np.mean(g) / g_sd * math.sqrt(TRADING_DAYS)) if g_sd > 1e-12 else 0.0,
            "sharpe_net": float(np.mean(nr) / n_sd * math.sqrt(TRADING_DAYS)) if n_sd > 1e-12 else 0.0,
            "ann_ret_gross": float(np.mean(g) * TRADING_DAYS),
            "ann_ret_net": float(np.mean(nr) * TRADING_DAYS),
            "ann_vol": float(n_sd * math.sqrt(TRADING_DAYS)),
            "ic_mean": ic_mean,
            "icir": float(ic_mean / ic_std * math.sqrt(TRADING_DAYS)) if ic_std > 1e-12 else 0.0,
            "turnover": float(np.mean(to)),
        }

    return {
        "gross": gross,
        "net": net,
        "turnover": turnover,
        "active": active,
        "is": _slice_stats(is_mask),
        "held_out": _slice_stats(held_out_mask),
        "post_cutoff": _slice_stats(post_cutoff_mask),
    }


def evaluate_signal(
    signal: np.ndarray,
    fwd_ret: np.ndarray,
    is_mask: np.ndarray,
    held_out_mask: np.ndarray,
    post_cutoff_mask: np.ndarray | None = None,
    cost_bps: float = DEFAULT_COST_BPS,
    smooth_alpha: float = 0.2,
) -> dict:
    """Backtest a single (T, N) signal strictly point-in-time (both daily rebalance and EMA-smoothed).

    Convention: `signal[t]` uses data up to close of day t. `fwd_ret[t]` is the
    strictly future open(t+1) -> open(t+2) return, so executing at the open after
    observing day t's close has zero overnight/close lookahead.
    """
    w = signal_to_weights(signal)
    active = np.sum(np.abs(w), axis=1) > 0.5
    ic = _daily_rank_ic(signal, fwd_ret, active)
    daily = _evaluate_weights(w, fwd_ret, ic, is_mask, held_out_mask, post_cutoff_mask, cost_bps)
    w_s = smooth_weights(w, alpha=smooth_alpha)
    smoothed = _evaluate_weights(w_s, fwd_ret, ic, is_mask, held_out_mask, post_cutoff_mask, cost_bps)
    return {
        **daily,
        "weights": w,
        "ic": ic,
        "smoothed": smoothed,
    }


def deflated_sharpe_ratio(returns: np.ndarray, n_trials: int, var_sr: float | None = None) -> float:
    """Bailey & López de Prado (2014) Deflated Sharpe Ratio probability in [0, 1].

    Estimates the probability that the observed Sharpe ratio exceeds the expected
    maximum Sharpe ratio from `n_trials` independent noise trials.
    """
    r = returns[np.isfinite(returns)]
    T = len(r)
    if T < 30 or n_trials < 1:
        return 0.0
    sd = float(np.std(r, ddof=1))
    if sd < 1e-12:
        return 0.0
    sr = float(np.mean(r) / sd)  # daily Sharpe
    skew = float(stats.skew(r))
    kurt = float(stats.kurtosis(r, fisher=False))  # Pearson kurtosis (normal = 3)

    # Expected max Sharpe under N independent trials (extreme value approximation)
    if n_trials <= 1:
        sr0 = 0.0
    else:
        euler_gamma = 0.5772156649
        z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
        z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e))
        std_sr = math.sqrt(var_sr) if var_sr is not None else (1.0 / math.sqrt(T))
        sr0 = std_sr * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)

    denom = math.sqrt(max(1e-12, 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr ** 2)))
    z = (sr - sr0) * math.sqrt(T - 1) / denom
    return float(stats.norm.cdf(z))
