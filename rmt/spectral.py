"""Marchenko–Pastur Random Matrix Theory & Effective Rank analytics.

Given a (T, P) matrix of daily signal return series (P signals across T trading days),
computes:
- Empirical correlation matrix eigenvalues
- Theoretical Marchenko–Pastur noise bulk density and edges (lambda_-, lambda_+)
- Effective rank via Participation Ratio (Anderson localization) and Shannon entropy
- Breadth saturation curve N_eff(k) as signal count grows from k = 1 .. P
- Cross-pool / cross-model crowding correlation and principal subspace overlap
- Portfolio comparison: Equal-Weight vs Top-Sharpe vs RMT-Cleaned / Orthogonalized
"""
import math
import numpy as np
from scipy import stats


def _standardize(X: np.ndarray) -> np.ndarray:
    """Column-wise standardize (T, P) matrix to zero mean, unit variance."""
    X = np.asarray(X, dtype=np.float64)
    mu = np.mean(X, axis=0, keepdims=True)
    sd = np.std(X, axis=0, keepdims=True)
    ok = sd[0] > 1e-12
    Z = np.zeros_like(X)
    Z[:, ok] = (X[:, ok] - mu[:, ok]) / sd[:, ok]
    return Z[:, ok]


def correlation_spectrum(returns_matrix: np.ndarray) -> dict:
    """Compute eigenvalues, Marchenko–Pastur bounds, and effective rank for (T, P) returns."""
    Z = _standardize(returns_matrix)
    T, P = Z.shape
    if P < 2 or T < 10:
        raise ValueError(f"need at least 2 active signals and 10 days, got ({T}, {P})")

    C = (Z.T @ Z) / T
    C = 0.5 * (C + C.T)
    eigvals, eigvecs = np.linalg.eigh(C)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]

    q = P / T
    lam_minus = (1.0 - math.sqrt(q)) ** 2 if q < 1.0 else 0.0
    lam_plus = (1.0 + math.sqrt(q)) ** 2

    # 1. Participation Ratio (inverse Herfindahl of eigenvalues)
    sum_l = float(np.sum(eigvals))
    sum_l2 = float(np.sum(eigvals ** 2))
    n_eff_pr = (sum_l ** 2) / sum_l2 if sum_l2 > 0 else 0.0

    # 2. Roy–Vetterli / Shannon effective rank: exp(-sum p_i log p_i)
    probs = eigvals / sum_l
    pos = probs[probs > 1e-15]
    n_eff_ent = float(math.exp(-np.sum(pos * np.log(pos))))

    # Signals genuinely above the Marchenko–Pastur random noise upper edge
    n_above_mp = int(np.sum(eigvals > lam_plus))
    var_top1 = float(eigvals[0] / sum_l)
    var_top5 = float(np.sum(eigvals[:5]) / sum_l)
    var_top10 = float(np.sum(eigvals[:10]) / sum_l)

    # Off-diagonal absolute correlation summary
    tri = C[np.triu_indices(P, k=1)]
    mean_abs_corr = float(np.mean(np.abs(tri)))
    median_abs_corr = float(np.median(np.abs(tri)))
    frac_high_corr = float(np.mean(np.abs(tri) > 0.5))

    return {
        "T": int(T),
        "P": int(P),
        "q": float(q),
        "lam_minus": float(lam_minus),
        "lam_plus": float(lam_plus),
        "eigvals": eigvals,
        "eigvecs": eigvecs,
        "corr": C,
        "n_eff_pr": float(n_eff_pr),
        "n_eff_ent": float(n_eff_ent),
        "efficiency_pr": float(n_eff_pr / P),
        "efficiency_ent": float(n_eff_ent / P),
        "n_above_mp": n_above_mp,
        "var_top1": var_top1,
        "var_top5": var_top5,
        "var_top10": var_top10,
        "mean_abs_corr": mean_abs_corr,
        "median_abs_corr": median_abs_corr,
        "frac_high_corr": frac_high_corr,
    }


def marchenko_pastur_curve(q: float, n_points: int = 120) -> tuple[np.ndarray, np.ndarray]:
    """Theoretical Marchenko–Pastur probability density over [lambda_-, lambda_+]."""
    lam_minus = (1.0 - math.sqrt(q)) ** 2 if q < 1.0 else 1e-6
    lam_plus = (1.0 + math.sqrt(q)) ** 2
    xs = np.linspace(max(lam_minus, 1e-6), lam_plus, n_points)
    inside = np.maximum(0.0, (lam_plus - xs) * (xs - lam_minus))
    pdf = np.sqrt(inside) / (2.0 * math.pi * q * xs)
    return xs, pdf


def noise_trimmed_pr(eigvals: np.ndarray, edge: float) -> float:
    """Participation ratio computed strictly over eigenvalues above the empirical noise edge."""
    sig = np.asarray(eigvals, dtype=np.float64)
    sig = sig[sig > edge]
    if len(sig) == 0:
        return 0.0
    s = float(np.sum(sig))
    s2 = float(np.sum(sig ** 2))
    return (s ** 2) / s2 if s2 > 0 else 0.0


def matched_k_spectrum(
    returns_matrix: np.ndarray,
    k: int = 20,
    reps: int = 50,
    shuffle_reps: int = 60,
    seed: int = 42,
) -> dict:
    """Matched-size subsampled spectrum (mean + 5–95% band) including matched-k noise-trimmed PR
    and modes above a column-wise date-shuffle empirical 95% edge so pools with different P
    are compared at identical aspect ratio q = k / T.
    """
    Z = _standardize(returns_matrix)
    T, P = Z.shape
    if P < k:
        raise ValueError(f"cannot subsample k={k} from pool of P={P}")
    rng = np.random.default_rng(seed)
    actual_reps = 1 if P == k else reps
    prs = np.empty(actual_reps, dtype=np.float64)
    ents = np.empty(actual_reps, dtype=np.float64)
    top1s = np.empty(actual_reps, dtype=np.float64)
    mean_rs = np.empty(actual_reps, dtype=np.float64)
    trimmed_prs = np.empty(actual_reps, dtype=np.float64)
    n_above_emps = np.empty(actual_reps, dtype=np.float64)
    emp_edges = np.empty(actual_reps, dtype=np.float64)
    tri_idx = np.triu_indices(k, k=1)

    for r in range(actual_reps):
        idx = np.arange(P) if k == P else rng.choice(P, size=k, replace=False)
        sub = Z[:, idx]
        C = (sub.T @ sub) / T
        C = 0.5 * (C + C.T)
        ev = np.maximum(np.linalg.eigvalsh(C)[::-1], 0.0)
        s = float(ev.sum())
        s2 = float((ev ** 2).sum())
        prs[r] = (s ** 2) / s2 if s2 > 0 else 0.0
        p = ev / s
        p = p[p > 1e-15]
        ents[r] = math.exp(-float(np.sum(p * np.log(p))))
        top1s[r] = float(ev[0] / s) if s > 0 else 0.0
        mean_rs[r] = float(np.mean(np.abs(C[tri_idx])))

        # Column-wise date-shuffle empirical 95% noise edge at this exact (T, k)
        shuf_max = np.empty(shuffle_reps, dtype=np.float64)
        perm = np.empty_like(sub)
        for sr in range(shuffle_reps):
            for j in range(k):
                perm[:, j] = sub[rng.permutation(T), j]
            Cs = (perm.T @ perm) / T
            shuf_max[sr] = float(np.linalg.eigvalsh(Cs)[-1])
        edge = float(np.quantile(shuf_max, 0.95))
        emp_edges[r] = edge
        n_above_emps[r] = float(np.sum(ev > edge))
        trimmed_prs[r] = noise_trimmed_pr(ev, edge)

    def _band(arr):
        return {
            "mean": float(np.mean(arr)),
            "p05": float(np.quantile(arr, 0.05)),
            "p95": float(np.quantile(arr, 0.95)),
        }

    q = k / T
    return {
        "T": int(T),
        "k": int(k),
        "P_full": int(P),
        "q": float(q),
        "reps": int(actual_reps),
        "shuffle_reps": int(shuffle_reps),
        "empirical_edge_95_mean": float(np.mean(emp_edges)),
        "n_eff_pr": _band(prs),
        "n_eff_pr_trimmed": _band(trimmed_prs),
        "n_above_empirical": _band(n_above_emps),
        "n_eff_ent": _band(ents),
        "var_top1": _band(top1s),
        "mean_abs_corr": _band(mean_rs),
    }


def direction_hit_rate(
    gross_matrix: np.ndarray,
    ic_means: np.ndarray | None = None,
    ref_hits: int | None = None,
    ref_n: int | None = None,
) -> dict:
    """Share of formulas with positive gross mean in the model's intended direction,
    with Wilson 95% binomial CI, p-value vs 0.50, optional two-proportion test vs pooled
    random DSL baseline, and mean sign-correct IC.
    """
    col_means = np.mean(gross_matrix, axis=0)
    n = int(len(col_means))
    hits = int(np.sum(col_means > 0.0))
    rate = hits / n if n > 0 else 0.0

    # Wilson score 95% CI
    z = 1.959963984540054
    denom = 1.0 + (z ** 2) / n
    center = (rate + (z ** 2) / (2.0 * n)) / denom
    half = (z * math.sqrt((rate * (1.0 - rate) + (z ** 2) / (4.0 * n)) / n)) / denom
    ci95 = [max(0.0, center - half), min(1.0, center + half)]

    p_vs_half = float(stats.binomtest(hits, n, 0.5).pvalue) if n > 0 else 1.0

    p_vs_random = None
    if ref_hits is not None and ref_n is not None and n > 0 and ref_n > 0:
        table = np.array([[hits, n - hits], [ref_hits, ref_n - ref_hits]])
        p_vs_random = float(stats.fisher_exact(table).pvalue)

    mean_ic = float(np.mean(ic_means)) if ic_means is not None and len(ic_means) else None
    median_ic = float(np.median(ic_means)) if ic_means is not None and len(ic_means) else None
    ic_pos_rate = float(np.mean(np.asarray(ic_means) > 0.0)) if ic_means is not None and len(ic_means) else None

    return {
        "hits": hits,
        "n": n,
        "rate": float(rate),
        "ci95": [float(ci95[0]), float(ci95[1])],
        "p_vs_0_50": p_vs_half,
        "p_vs_random_dsl": p_vs_random,
        "mean_signed_ic": mean_ic,
        "median_signed_ic": median_ic,
        "ic_positive_rate": ic_pos_rate,
    }


def breadth_saturation_curve(
    returns_matrix: np.ndarray,
    steps: list[int] | None = None,
    trials: int = 20,
    seed: int = 42,
) -> list[dict]:
    """Plot how effective rank grows as you add k = 5, 10, ..., P signals."""
    Z = _standardize(returns_matrix)
    T, P = Z.shape
    if steps is None:
        raw = [5, 10, 15, 20, 30, 38, 40, 50, 65, 80, 100, 125, 150, 200, 250, 300]
        steps = [k for k in raw if k < P] + [P]
    rng = np.random.default_rng(seed)
    out = []
    for k in steps:
        prs, ents = [], []
        n_iter = 1 if k == P else trials
        for _ in range(n_iter):
            idx = np.arange(P) if k == P else rng.choice(P, size=k, replace=False)
            sub = Z[:, idx]
            C = (sub.T @ sub) / T
            ev = np.maximum(np.linalg.eigvalsh(C), 0.0)
            s = float(ev.sum())
            s2 = float((ev ** 2).sum())
            prs.append((s ** 2) / s2 if s2 > 0 else 0.0)
            p = ev / s
            p = p[p > 1e-15]
            ents.append(math.exp(-float(np.sum(p * np.log(p)))))
        out.append({
            "k": int(k),
            "q": float(k / T),
            "n_eff_pr": float(np.mean(prs)),
            "n_eff_ent": float(np.mean(ents)),
        })
    return out


def cross_pool_crowding(
    mat_a: np.ndarray,
    mat_b: np.ndarray,
    signs_a: np.ndarray | None = None,
    signs_b: np.ndarray | None = None,
    top_k: int = 5,
) -> dict:
    """Measure how much two signal pools trade the same hidden factors.

    Reports BOTH:
    - `book_corr_raw`: equal-weight correlation in the formulas' raw/intended signs.
    - `book_corr_aligned`: equal-weight correlation after orienting each formula by
      pre-computed `signs_a` / `signs_b` (ALWAYS derived strictly from IS, never from
      the evaluation window). None when signs are omitted (e.g. on IS itself).
    """
    A = _standardize(mat_a)
    B = _standardize(mat_b)
    T = A.shape[0]
    assert B.shape[0] == T

    # 1. Raw equal-weight composite book correlation
    book_a_raw = np.mean(A, axis=1)
    book_b_raw = np.mean(B, axis=1)
    book_corr_raw = float(np.corrcoef(book_a_raw, book_b_raw)[0, 1])

    # 2. IS-sign-aligned composite book correlation (only when out-of-window signs are supplied)
    book_corr_aligned = None
    if signs_a is not None and signs_b is not None:
        sa = np.asarray(signs_a, dtype=np.float64)
        sb = np.asarray(signs_b, dtype=np.float64)
        # Filter to active columns matching _standardize if needed
        ok_a = np.std(mat_a, axis=0) > 1e-12
        ok_b = np.std(mat_b, axis=0) > 1e-12
        A_al = A * sa[ok_a][None, :]
        B_al = B * sb[ok_b][None, :]
        book_corr_aligned = float(np.corrcoef(np.mean(A_al, axis=1), np.mean(B_al, axis=1))[0, 1])

    # 3. Cross-correlation matrix between every signal in A and every signal in B
    cross = (A.T @ B) / T  # (Pa, Pb)
    mean_max_a_to_b = float(np.mean(np.max(np.abs(cross), axis=1)))
    mean_max_b_to_a = float(np.mean(np.max(np.abs(cross), axis=0)))
    mean_abs_cross = float(np.mean(np.abs(cross)))

    # 4. Principal subspace overlap (mean squared canonical correlation of top-k PCs)
    spec_a = correlation_spectrum(A)
    spec_b = correlation_spectrum(B)
    k = min(top_k, A.shape[1], B.shape[1])
    pcs_a = A @ spec_a["eigvecs"][:, :k]
    pcs_b = B @ spec_b["eigvecs"][:, :k]
    qa, _ = np.linalg.qr(pcs_a)
    qb, _ = np.linalg.qr(pcs_b)
    svals = np.clip(np.linalg.svd(qa.T @ qb, compute_uv=False), 0.0, 1.0)
    pc1_corr = float(abs(np.corrcoef(pcs_a[:, 0], pcs_b[:, 0])[0, 1]))
    subspace_overlap = float(np.mean(svals ** 2))

    return {
        "book_corr_raw": book_corr_raw,
        "book_corr_aligned": book_corr_aligned,
        "pc1_corr": pc1_corr,
        "subspace_overlap_top5": subspace_overlap,
        "mean_max_corr_a_to_b": mean_max_a_to_b,
        "mean_max_corr_b_to_a": mean_max_b_to_a,
        "mean_abs_cross": mean_abs_cross,
    }


def rmt_clean_correlation(returns_matrix: np.ndarray) -> np.ndarray:
    """Marchenko–Pastur eigenvalue clipping (Laloux–Cizeau–Bouchaud–Potters 1999).

    Preserves eigenvalues above lambda_+ and replaces all noise-bulk eigenvalues
    with their average so trace(C) is preserved without inverting noise.
    """
    spec = correlation_spectrum(returns_matrix)
    ev = spec["eigvals"].copy()
    V = spec["eigvecs"]
    noise = ev <= spec["lam_plus"]
    if np.any(noise):
        ev[noise] = float(np.mean(ev[noise]))
    C_clean = (V * ev) @ V.T
    C_clean = 0.5 * (C_clean + C_clean.T)
    # Rescale to unit diagonal
    d = np.sqrt(np.maximum(np.diag(C_clean), 1e-12))
    return C_clean / np.outer(d, d)


def empirical_noise_edge(
    returns_matrix: np.ndarray,
    reps: int = 200,
    quantile: float = 0.95,
    seed: int = 42,
) -> dict:
    """Column-wise date-permutation shuffle null for the empirical noise upper edge.

    Daily P&L streams have fat tails and volatility clustering that push the true
    null top eigenvalue above the Gaussian Marchenko–Pastur edge lambda_+.
    """
    Z = _standardize(returns_matrix)
    T, P = Z.shape
    rng = np.random.default_rng(seed)
    max_eigs = np.empty(reps, dtype=np.float64)
    perm = np.empty_like(Z)
    for r in range(reps):
        for j in range(P):
            perm[:, j] = Z[rng.permutation(T), j]
        C = (perm.T @ perm) / T
        max_eigs[r] = float(np.linalg.eigvalsh(C)[-1])
    return {
        "edge_95": float(np.quantile(max_eigs, quantile)),
        "edge_mean": float(np.mean(max_eigs)),
        "edge_max": float(np.max(max_eigs)),
        "reps": int(reps),
        "quantile": float(quantile),
    }


def block_bootstrap_rank_ci(
    returns_matrix: np.ndarray,
    block_size: int = 10,
    reps: int = 200,
    seed: int = 42,
) -> dict:
    """Circular moving-block bootstrap over trading days for PR and entropy effective rank CIs."""
    Z = _standardize(returns_matrix)
    T, P = Z.shape
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(T / block_size))
    prs = np.empty(reps, dtype=np.float64)
    ents = np.empty(reps, dtype=np.float64)
    offsets = np.arange(block_size)

    for r in range(reps):
        starts = rng.integers(0, T, size=n_blocks)
        idx = (starts[:, None] + offsets[None, :]).ravel()[:T] % T
        sub = _standardize(Z[idx])
        if sub.shape[1] < 2:
            prs[r], ents[r] = np.nan, np.nan
            continue
        C = (sub.T @ sub) / sub.shape[0]
        ev = np.maximum(np.linalg.eigvalsh(C), 0.0)
        s = float(ev.sum())
        s2 = float((ev ** 2).sum())
        prs[r] = (s ** 2) / s2 if s2 > 0 else np.nan
        p = ev / s
        p = p[p > 1e-15]
        ents[r] = math.exp(-float(np.sum(p * np.log(p))))

    prs = prs[np.isfinite(prs)]
    ents = ents[np.isfinite(ents)]
    return {
        "block_size": int(block_size),
        "reps": int(reps),
        "n_eff_pr_ci95": [float(np.quantile(prs, 0.025)), float(np.quantile(prs, 0.975))],
        "n_eff_ent_ci95": [float(np.quantile(ents, 0.025)), float(np.quantile(ents, 0.975))],
    }


def portfolio_strategies(
    gross_is: np.ndarray,
    net_is: np.ndarray,
    gross_ho: np.ndarray,
    net_ho: np.ndarray,
    gross_pc: np.ndarray | None = None,
    net_pc: np.ndarray | None = None,
    selection_basis: str = "gross",
) -> dict:
    """Compare portfolio combination methods trained strictly on IS, evaluated on held-out and post-cutoff.

    - Selects and weights using `selection_basis` ("gross" by default, or "net") so daily-rebalance
      turnover doesn't erase all candidates before combining.
    - NEVER silently falls back to equal weight: if no signals pass the eligibility rule, returns
      `eligible: False` with an explicit reason.
    """
    P = net_is.shape[1]
    basis_is = gross_is if selection_basis == "gross" else net_is
    is_mu = np.mean(basis_is, axis=0)
    is_sd = np.maximum(np.std(basis_is, axis=0, ddof=1), 1e-12)
    is_sr = (is_mu / is_sd) * math.sqrt(252)

    def _metrics(r):
        if r is None or len(r) < 10:
            return None
        sd = float(np.std(r, ddof=1))
        return {
            "days": int(len(r)),
            "sharpe": float(np.mean(r) / sd * math.sqrt(252)) if sd > 1e-12 else 0.0,
            "ann_ret": float(np.mean(r) * 252),
            "ann_vol": float(sd * math.sqrt(252)),
            "cum_ret": float(np.prod(1.0 + r) - 1.0),
        }

    def _ineligible(reason: str) -> dict:
        return {
            "eligible": False,
            "eligible_count": 0,
            "reason": reason,
            "selection_basis": selection_basis,
            "is_gross": None,
            "is_net": None,
            "held_out_gross": None,
            "held_out_net": None,
            "post_cutoff_gross": None,
            "post_cutoff_net": None,
            "held_out_net_series": None,
        }

    cost_is = gross_is - net_is
    cost_ho = gross_ho - net_ho
    cost_pc = (gross_pc - net_pc) if (gross_pc is not None and net_pc is not None) else None

    def _eval(weights: np.ndarray, eligible_count: int) -> dict:
        w = np.asarray(weights, dtype=np.float64)
        l1 = float(np.sum(np.abs(w)))
        if l1 < 1e-12 or eligible_count <= 0:
            return _ineligible(f"no eligible signals with positive IS {selection_basis} Sharpe")
        w = w / l1
        aw = np.abs(w)
        r_is_g = gross_is @ w
        r_is_n = r_is_g - (cost_is @ aw)
        r_ho_g = gross_ho @ w
        r_ho_n = r_ho_g - (cost_ho @ aw)
        r_pc_g = (gross_pc @ w) if gross_pc is not None else None
        r_pc_n = (r_pc_g - (cost_pc @ aw)) if (r_pc_g is not None and cost_pc is not None) else None
        return {
            "eligible": True,
            "eligible_count": int(eligible_count),
            "reason": None,
            "selection_basis": selection_basis,
            "is_gross": _metrics(r_is_g),
            "is_net": _metrics(r_is_n),
            "held_out_gross": _metrics(r_ho_g),
            "held_out_net": _metrics(r_ho_n),
            "post_cutoff_gross": _metrics(r_pc_g),
            "post_cutoff_net": _metrics(r_pc_n),
            "held_out_net_series": r_ho_n,
        }

    # 1. Pre-declared headline: Equal-weight IS-sign-aligned (orients every signal to its IS gross sign,
    #    paying cost on that oriented stream; zero selection overfitting beyond the sign bit).
    signs = np.where(is_mu >= 0.0, 1.0, -1.0)
    w_ew_aligned = signs / P

    # 2. Equal weight in raw/intended formula direction
    w_eq = np.ones(P) / P

    # 3. Naive Top-10 by IS Sharpe (classic multiple-testing trap)
    top_k = min(10, P)
    top_idx = np.argsort(is_sr)[::-1][:top_k]
    pos_top = [i for i in top_idx if is_sr[i] > 0]
    w_top = np.zeros(P)
    if pos_top:
        w_top[pos_top] = 1.0 / len(pos_top)

    # 4. Positive-IS equal weight (strictly positive IS Sharpe on selection_basis)
    pos = is_sr > 0
    pos_count = int(np.sum(pos))
    w_pos = np.where(pos, 1.0, 0.0)

    # 5. RMT-cleaned inverse-covariance on the selected basis (MP eigenvalue clipping)
    mu_pos = np.maximum(is_sr, 0.0)
    if pos_count == 0:
        w_rmt = np.zeros(P)
        rmt_count = 0
    else:
        C_clean = rmt_clean_correlation(basis_is)
        C_reg = 0.9 * C_clean + 0.1 * np.eye(P)
        raw_w = np.linalg.solve(C_reg, mu_pos)
        w_rmt = np.maximum(raw_w, 0.0)
        rmt_count = int(np.sum(w_rmt > 1e-12))

    return {
        "ew_is_aligned": _eval(w_ew_aligned, P),
        "equal_weight": _eval(w_eq, P),
        "positive_is": _eval(w_pos, pos_count),
        "top10_is_sharpe": _eval(w_top, len(pos_top)),
        "rmt_de_crowded": _eval(w_rmt, rmt_count),
    }
