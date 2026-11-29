"""Safe, AST-validated vectorized Alpha Formula DSL.

Every operator is strictly causal in time (uses only data through day t) and
operates over (T, N) float64 matrices (T trading days, N equities). No arbitrary
code execution is permitted.
"""
import ast
import warnings
import numpy as np
import pandas as pd


MAX_WINDOW = 252
EPS = 1e-12


def _to_df(x):
    return pd.DataFrame(x)


def _clean(arr):
    out = np.asarray(arr, dtype=np.float64)
    return np.where(np.isfinite(out), out, np.nan)


# --- Cross-sectional operators (axis=1, across stocks on each day t) ---

def rank(x):
    """Cross-sectional percentile rank in [0, 1] per day."""
    return _to_df(x).rank(axis=1, pct=True).to_numpy(dtype=np.float64)


def demean(x):
    """Cross-sectional mean subtraction per day."""
    arr = _clean(x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mu = np.nanmean(arr, axis=1, keepdims=True)
    return arr - mu


def zscore(x):
    """Cross-sectional z-score per day, clipped to [-3, 3]."""
    arr = _clean(x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mu = np.nanmean(arr, axis=1, keepdims=True)
        sd = np.nanstd(arr, axis=1, keepdims=True)
    z = (arr - mu) / np.where(sd > EPS, sd, np.nan)
    return np.clip(z, -3.0, 3.0)


def scale(x):
    """Scale each day so sum(|x|) = 1."""
    arr = _clean(x)
    denom = np.nansum(np.abs(arr), axis=1, keepdims=True)
    return arr / np.where(denom > EPS, denom, np.nan)


# --- Strictly causal time-series operators (axis=0, past days only) ---

def _win(d):
    w = int(round(float(d)))
    if w < 1 or w > MAX_WINDOW:
        raise ValueError(f"window {d} out of range [1, {MAX_WINDOW}]")
    return w


def delay(x, d=1):
    w = _win(d)
    return _to_df(x).shift(w).to_numpy(dtype=np.float64)


def delta(x, d=1):
    w = _win(d)
    arr = _clean(x)
    return arr - _to_df(arr).shift(w).to_numpy(dtype=np.float64)


def ts_mean(x, d=10):
    w = _win(d)
    return _to_df(x).rolling(w, min_periods=max(2, w // 2)).mean().to_numpy(dtype=np.float64)


def ts_sum(x, d=10):
    w = _win(d)
    return _to_df(x).rolling(w, min_periods=max(2, w // 2)).sum().to_numpy(dtype=np.float64)


def ts_std(x, d=10):
    w = _win(d)
    return _to_df(x).rolling(w, min_periods=max(2, w // 2)).std().to_numpy(dtype=np.float64)


def ts_min(x, d=10):
    w = _win(d)
    return _to_df(x).rolling(w, min_periods=max(2, w // 2)).min().to_numpy(dtype=np.float64)


def ts_max(x, d=10):
    w = _win(d)
    return _to_df(x).rolling(w, min_periods=max(2, w // 2)).max().to_numpy(dtype=np.float64)


def ts_rank(x, d=10):
    w = _win(d)
    return _to_df(x).rolling(w, min_periods=max(3, w // 2)).rank(pct=True).to_numpy(dtype=np.float64)


def ts_corr(x, y, d=10):
    w = _win(d)
    dx, dy = _to_df(x), _to_df(y)
    out = dx.rolling(w, min_periods=max(3, w // 2)).corr(dy).to_numpy(dtype=np.float64)
    return np.clip(_clean(out), -1.0, 1.0)


def ts_cov(x, y, d=10):
    w = _win(d)
    dx, dy = _to_df(x), _to_df(y)
    return _clean(dx.rolling(w, min_periods=max(3, w // 2)).cov(dy).to_numpy(dtype=np.float64))


def decay_linear(x, d=10):
    """Linearly weighted moving average with weights 1, 2, ..., d."""
    w = _win(d)
    weights = np.arange(1, w + 1, dtype=np.float64)
    weights /= weights.sum()
    arr = _clean(x)
    T, N = arr.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    # Vectorized convolution via shifted accumulation (fast for typical w <= 60)
    num = np.zeros((T, N), dtype=np.float64)
    den = np.zeros((T, N), dtype=np.float64)
    for k in range(w):
        wt = weights[w - 1 - k]
        shifted = arr if k == 0 else np.vstack([np.full((k, N), np.nan), arr[:-k]])
        valid = np.isfinite(shifted)
        num += np.where(valid, shifted * wt, 0.0)
        den += np.where(valid, wt, 0.0)
    out = np.where(den > 0.5, num / np.where(den > EPS, den, np.nan), np.nan)
    return out


def ts_argmax(x, d=10):
    """Normalized recency of the rolling max in [0, 1] (1 = today, 0 = d-1 days ago)."""
    w = _win(d)
    arr = _clean(x)
    T, N = arr.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    if T < w:
        return out
    windows = np.lib.stride_tricks.sliding_window_view(arr, w, axis=0)  # (T-w+1, N, w)
    all_nan = np.all(np.isnan(windows), axis=2)
    safe = np.where(np.isnan(windows), -np.inf, windows)
    idx = np.argmax(safe, axis=2).astype(np.float64) / max(1, w - 1)
    out[w - 1 :] = np.where(all_nan, np.nan, idx)
    return out


def ts_argmin(x, d=10):
    """Normalized recency of the rolling min in [0, 1] (1 = today, 0 = d-1 days ago)."""
    return ts_argmax(-_clean(x), d)


# --- Elementwise safe math ---

def safe_abs(x):
    return np.abs(_clean(x))


def safe_log(x):
    arr = _clean(x)
    return np.where(arr > EPS, np.log(np.where(arr > EPS, arr, 1.0)), np.nan)


def safe_sign(x):
    return np.sign(_clean(x))


def safe_sqrt(x):
    arr = _clean(x)
    return np.where(arr >= 0, np.sqrt(np.where(arr >= 0, arr, 0.0)), np.nan)


def signed_power(x, p):
    arr = _clean(x)
    return np.sign(arr) * (np.abs(arr) ** float(p))


def clip(x, lo=-3.0, hi=3.0):
    return np.clip(_clean(x), float(lo), float(hi))


def where(cond, a, b):
    return np.where(np.asarray(cond, dtype=bool), a, b)


def maximum(a, b):
    return np.fmax(a, b)


def minimum(a, b):
    return np.fmin(a, b)


def make_sector_demean(sector_ids):
    """Return a fast cross-sectional sector-neutral demeaning operator."""
    unique_sectors = np.unique(sector_ids)
    masks = [sector_ids == s for s in unique_sectors]

    def sector_demean(x):
        arr = _clean(x)
        out = arr.copy()
        for mask in masks:
            if mask.sum() < 2:
                continue
            sub = arr[:, mask]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mu = np.nanmean(sub, axis=1, keepdims=True)
            out[:, mask] = sub - mu
        return out

    return sector_demean


BASE_FUNCS = {
    "rank": rank,
    "demean": demean,
    "zscore": zscore,
    "scale": scale,
    "delay": delay,
    "delta": delta,
    "ts_mean": ts_mean,
    "ts_sum": ts_sum,
    "ts_std": ts_std,
    "ts_min": ts_min,
    "ts_max": ts_max,
    "ts_rank": ts_rank,
    "ts_corr": ts_corr,
    "ts_cov": ts_cov,
    "decay_linear": decay_linear,
    "ts_argmax": ts_argmax,
    "ts_argmin": ts_argmin,
    "abs": safe_abs,
    "log": safe_log,
    "sign": safe_sign,
    "sqrt": safe_sqrt,
    "signed_power": signed_power,
    "clip": clip,
    "where": where,
    "max": maximum,
    "min": minimum,
}

BIN_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: np.where(np.abs(b) > EPS, a / np.where(np.abs(b) > EPS, b, np.nan), np.nan),
    ast.Pow: lambda a, b: np.sign(a) * (np.abs(a) ** b) if np.isscalar(b) and float(b) != int(b) else a ** b,
}

CMP_OPS = {
    ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b,
    ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b,
}


def evaluate(expr: str, env: dict, funcs: dict | None = None) -> np.ndarray:
    """Safely parse and evaluate an alpha expression string against `env` matrices."""
    tree = ast.parse(expr.strip(), mode="eval")
    allowed_funcs = BASE_FUNCS if funcs is None else {**BASE_FUNCS, **funcs}

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise ValueError(f"unknown variable: {node.id}")
            return env[node.id]
        if isinstance(node, ast.UnaryOp):
            val = _eval(node.operand)
            if isinstance(node.op, ast.USub):
                return -val
            if isinstance(node.op, ast.UAdd):
                return +val
            raise ValueError(f"unsupported unary op: {type(node.op).__name__}")
        if isinstance(node, ast.BinOp):
            op = BIN_OPS.get(type(node.op))
            if op is None:
                raise ValueError(f"unsupported binary op: {type(node.op).__name__}")
            return op(_eval(node.left), _eval(node.right))
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            op = CMP_OPS.get(type(node.ops[0]))
            if op is None:
                raise ValueError(f"unsupported comparison: {type(node.ops[0]).__name__}")
            return op(_eval(node.left), _eval(node.comparators[0]))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = allowed_funcs.get(node.func.id)
            if fn is None:
                raise ValueError(f"unknown function: {node.func.id}")
            args = [_eval(a) for a in node.args]
            kwargs = {kw.arg: _eval(kw.value) for kw in node.keywords}
            return fn(*args, **kwargs)
        raise ValueError(f"disallowed syntax: {type(node).__name__}")

    result = _clean(_eval(tree))
    shape = next(iter(env.values())).shape
    if result.shape != shape:
        raise ValueError(f"expression returned shape {result.shape}, expected {shape}")
    return result
