"""Run full RMT spectral, empirical shuffle null, block-bootstrap CI, direction-skill,
memorization, raw & IS-sign-aligned crowding, matched-k spectra, and held-out / post-cutoff
portfolio analysis across all pools.

Usage:
  .venv/bin/python -m rmt.experiment [blog_public_rmt_dir]
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

from rmt.alpha101 import ALPHA101
from rmt.backtest import DEFAULT_COST_BPS, deflated_sharpe_ratio, evaluate_signal
from rmt.data import load_market
from rmt.dsl import evaluate, make_sector_demean
from rmt.env import DATA
from rmt.spectral import (
    block_bootstrap_rank_ci,
    breadth_saturation_curve,
    correlation_spectrum,
    cross_pool_crowding,
    direction_hit_rate,
    empirical_noise_edge,
    marchenko_pastur_curve,
    matched_k_spectrum,
    noise_trimmed_pr,
    portfolio_strategies,
)

POOLS_DIR = DATA / "pools"

TEXTBOOK_BENCHMARKS = {
    "rev_5d": "-delta(close, 5) / delay(close, 5)",
    "rev_20d": "-delta(close, 20) / delay(close, 20)",
    "mom_60d": "delta(close, 60) / delay(close, 60)",
    "low_vol_20d": "-ts_std(returns, 20)",
}


def _eval_textbook_benchmarks(market: dict) -> tuple[dict, dict]:
    """Evaluate simple textbook OHLCV factors on IS, held-out, and post-cutoff."""
    funcs = {"sector_demean": make_sector_demean(market["sector_ids"])}
    series = {}
    summary = {}
    for name, expr in TEXTBOOK_BENCHMARKS.items():
        sig = evaluate(expr, market["env"], funcs)
        bt = evaluate_signal(sig, market["fwd_ret"], market["is_mask"], market["held_out_mask"], market["post_cutoff_mask"])
        series[name] = {
            "is": bt["gross"][market["is_mask"]],
            "held_out": bt["gross"][market["held_out_mask"]],
            "post_cutoff": bt["gross"][market["post_cutoff_mask"]],
        }
        summary[name] = {
            "expression": expr,
            "is": _round_dict(bt["is"], 4),
            "held_out": _round_dict(bt["held_out"], 4),
            "post_cutoff": _round_dict(bt["post_cutoff"], 4),
        }
    return series, summary


def _book_series(mat: np.ndarray, signs: np.ndarray | None = None) -> np.ndarray:
    z = (mat - np.mean(mat, axis=0, keepdims=True)) / np.maximum(np.std(mat, axis=0, keepdims=True), 1e-12)
    if signs is not None:
        z = z * np.asarray(signs, dtype=np.float64)[None, :]
    return np.mean(z, axis=1)


def _textbook_loadings(evaluated: dict, bench_series: dict) -> dict:
    """Correlation of a pool's equal-weight raw and IS-aligned book with textbook factors."""
    signs = _is_signs(evaluated)
    out = {}
    for win, mat_key, allow_aligned in (("is", "gross_is", False), ("held_out", "gross_ho", True), ("post_cutoff", "gross_pc", True)):
        raw_b = _book_series(evaluated[mat_key])
        ali_b = _book_series(evaluated[mat_key], signs=signs) if allow_aligned else None
        raw_corr = {}
        ali_corr = {}
        for bn, bdict in bench_series.items():
            ref = bdict[win]
            raw_corr[bn] = round(float(np.corrcoef(raw_b, ref)[0, 1]), 4)
            if ali_b is not None:
                ali_corr[bn] = round(float(np.corrcoef(ali_b, ref)[0, 1]), 4)
        out[win] = {"raw": raw_corr, "aligned": ali_corr if allow_aligned else None}
    return out


def _usage_summary(raw_meta: dict | None) -> dict | None:
    if not raw_meta or not raw_meta.get("usage"):
        return None
    u = raw_meta["usage"]
    inp = [x.get("input_tokens", 0) for x in u]
    out = [x.get("output_tokens", 0) for x in u]
    rea = [x["reasoning_tokens"] for x in u if "reasoning_tokens" in x]
    th = [x["thoughts_tokens"] for x in u if "thoughts_tokens" in x]
    levels = sorted({x.get("thinking_level") for x in u if x.get("thinking_level")})
    return {
        "n_calls": len(u),
        "thinking_level": raw_meta.get("thinking_level") or (levels[0] if len(levels) == 1 else (",".join(levels) if levels else "default")),
        "mean_input_tokens": round(float(np.mean(inp)), 1),
        "mean_output_tokens": round(float(np.mean(out)), 1),
        "mean_reasoning_tokens": round(float(np.mean(rea)), 1) if rea else None,
        "mean_thoughts_tokens": round(float(np.mean(th)), 1) if th else None,
        "total_retries": int(sum(x.get("retries", 0) for x in u)),
        "total_timeouts": int(sum(x.get("timeouts", 0) for x in u)),
    }


def _norm_expr(expr: str) -> str:
    return re.sub(r"\s+", "", expr.strip().lower())


def _round_list(arr, digits=4):
    return [round(float(x), digits) for x in arr]


def _round_dict(d: dict | None, digits=4):
    if d is None:
        return None
    out = {}
    for k, v in d.items():
        if isinstance(v, (float, np.floating)):
            out[k] = round(float(v), digits)
        elif isinstance(v, list):
            out[k] = [round(float(x), digits) if isinstance(x, (float, np.floating)) else x for x in v]
        elif isinstance(v, dict):
            out[k] = _round_dict(v, digits)
        else:
            out[k] = v
    return out


def _is_signs(evaluated: dict) -> np.ndarray:
    """Strictly in-sample direction orientation (+1 / -1) for each signal."""
    return np.where(np.mean(evaluated["gross_is"], axis=0) >= 0.0, 1.0, -1.0)


def _eval_pool(signals_spec: list[dict], market: dict) -> dict:
    env = market["env"]
    fwd_ret = market["fwd_ret"]
    is_mask = market["is_mask"]
    ho_mask = market["held_out_mask"]
    pc_mask = market["post_cutoff_mask"]
    funcs = {"sector_demean": make_sector_demean(market["sector_ids"])}

    gross_is, net_is, gross_ho, net_ho, gross_pc, net_pc = [], [], [], [], [], []
    sm_gross_is, sm_net_is, sm_gross_ho, sm_net_ho, sm_gross_pc, sm_net_pc = [], [], [], [], [], []
    kept = []

    for item in signals_spec:
        try:
            sig = evaluate(item["expression"], env, funcs)
            bt = evaluate_signal(sig, fwd_ret, is_mask, ho_mask, pc_mask)
        except Exception:
            continue
        g_is = bt["gross"][is_mask]
        if bt["is"]["days"] < 250 or np.std(g_is) < 1e-10:
            continue
        gross_is.append(g_is)
        net_is.append(bt["net"][is_mask])
        gross_ho.append(bt["gross"][ho_mask])
        net_ho.append(bt["net"][ho_mask])
        gross_pc.append(bt["gross"][pc_mask])
        net_pc.append(bt["net"][pc_mask])

        sm = bt["smoothed"]
        sm_gross_is.append(sm["gross"][is_mask])
        sm_net_is.append(sm["net"][is_mask])
        sm_gross_ho.append(sm["gross"][ho_mask])
        sm_net_ho.append(sm["net"][ho_mask])
        sm_gross_pc.append(sm["gross"][pc_mask])
        sm_net_pc.append(sm["net"][pc_mask])

        kept.append({
            "id": item["id"],
            "name": item["name"],
            "family": item.get("family", "classic"),
            "hypothesis": item.get("hypothesis", ""),
            "expression": item["expression"],
            "is": bt["is"],
            "held_out": bt["held_out"],
            "post_cutoff": bt["post_cutoff"],
            "smoothed_is": sm["is"],
            "smoothed_held_out": sm["held_out"],
            "smoothed_post_cutoff": sm["post_cutoff"],
        })

    return {
        "signals": kept,
        "gross_is": np.column_stack(gross_is),
        "net_is": np.column_stack(net_is),
        "gross_ho": np.column_stack(gross_ho),
        "net_ho": np.column_stack(net_ho),
        "gross_pc": np.column_stack(gross_pc),
        "net_pc": np.column_stack(net_pc),
        "sm_gross_is": np.column_stack(sm_gross_is),
        "sm_net_is": np.column_stack(sm_net_is),
        "sm_gross_ho": np.column_stack(sm_gross_ho),
        "sm_net_ho": np.column_stack(sm_net_ho),
        "sm_gross_pc": np.column_stack(sm_gross_pc),
        "sm_net_pc": np.column_stack(sm_net_pc),
    }


def _spectrum_block(mat: np.ndarray, include_curve: bool = False, ci_reps: int = 150, shuffle_reps: int = 150) -> dict:
    spec = correlation_spectrum(mat)
    shuf = empirical_noise_edge(mat, reps=shuffle_reps, quantile=0.95, seed=42)
    ci = block_bootstrap_rank_ci(mat, block_size=10, reps=ci_reps, seed=42)
    n_above_emp = int(np.sum(spec["eigvals"] > shuf["edge_95"]))
    pr_trimmed = noise_trimmed_pr(spec["eigvals"], shuf["edge_95"])

    block = {
        "T": spec["T"],
        "P": spec["P"],
        "q": round(spec["q"], 4),
        "lam_minus": round(spec["lam_minus"], 4),
        "lam_plus": round(spec["lam_plus"], 4),
        "empirical_edge_95": round(shuf["edge_95"], 4),
        "empirical_edge_mean": round(shuf["edge_mean"], 4),
        "n_above_mp": spec["n_above_mp"],
        "n_above_empirical": n_above_emp,
        "n_eff_pr": round(spec["n_eff_pr"], 2),
        "n_eff_pr_ci95": [round(x, 2) for x in ci["n_eff_pr_ci95"]],
        "n_eff_pr_trimmed": round(pr_trimmed, 2),
        "n_eff_ent": round(spec["n_eff_ent"], 2),
        "n_eff_ent_ci95": [round(x, 2) for x in ci["n_eff_ent_ci95"]],
        "efficiency_pr": round(spec["efficiency_pr"], 4),
        "efficiency_ent": round(spec["efficiency_ent"], 4),
        "var_top1": round(spec["var_top1"], 4),
        "var_top5": round(spec["var_top5"], 4),
        "var_top10": round(spec["var_top10"], 4),
        "mean_abs_corr": round(spec["mean_abs_corr"], 4),
        "median_abs_corr": round(spec["median_abs_corr"], 4),
        "frac_high_corr": round(spec["frac_high_corr"], 4),
    }
    if include_curve:
        mp_x, mp_y = marchenko_pastur_curve(spec["q"], n_points=80)
        block["eigvals"] = _round_list(spec["eigvals"], 4)
        block["mp_x"] = _round_list(mp_x, 4)
        block["mp_y"] = _round_list(mp_y, 4)
    return block


def _memorization_check(evaluated: dict, alpha101_eval: dict) -> dict:
    """Flag signals that match WorldQuant Alpha101 by normalized formula or |r| > 0.90 on IS returns."""
    a101_exprs = {_norm_expr(s["expression"]): s["name"] for s in alpha101_eval["signals"]}
    A = alpha101_eval["gross_is"]
    A_z = (A - np.mean(A, axis=0, keepdims=True)) / np.maximum(np.std(A, axis=0, keepdims=True), 1e-12)
    B = evaluated["gross_is"]
    B_z = (B - np.mean(B, axis=0, keepdims=True)) / np.maximum(np.std(B, axis=0, keepdims=True), 1e-12)
    cross = np.abs((B_z.T @ A_z) / A_z.shape[0])

    exact_matches = []
    corr_matches = []
    for i, sig in enumerate(evaluated["signals"]):
        norm = _norm_expr(sig["expression"])
        if norm in a101_exprs:
            exact_matches.append({"signal": sig["name"], "matched_alpha101": a101_exprs[norm]})
        best_j = int(np.argmax(cross[i]))
        best_r = float(cross[i, best_j])
        if best_r > 0.90:
            corr_matches.append({
                "signal": sig["name"],
                "matched_alpha101": alpha101_eval["signals"][best_j]["name"],
                "abs_corr": round(best_r, 4),
            })

    return {
        "exact_expr_matches": len(exact_matches),
        "high_corr_gt_0_90": len(corr_matches),
        "frac_flagged_gt_0_90": round(len(corr_matches) / max(1, len(evaluated["signals"])), 4),
        "max_corr_to_alpha101": round(float(np.max(cross)), 4),
        "median_max_corr_to_alpha101": round(float(np.median(np.max(cross, axis=1))), 4),
        "examples": corr_matches[:10],
    }


def _format_portfolios(port: dict) -> dict:
    out = {}
    for name, res in port.items():
        series = res.get("held_out_net_series")
        equity = _round_list(np.cumprod(1.0 + series), 4) if series is not None else None
        out[name] = {
            "eligible": res["eligible"],
            "eligible_count": res["eligible_count"],
            "reason": res["reason"],
            "selection_basis": res["selection_basis"],
            "is_gross": _round_dict(res["is_gross"], 4),
            "is_net": _round_dict(res["is_net"], 4),
            "held_out_gross": _round_dict(res["held_out_gross"], 4),
            "held_out_net": _round_dict(res["held_out_net"], 4),
            "post_cutoff_gross": _round_dict(res["post_cutoff_gross"], 4),
            "post_cutoff_net": _round_dict(res["post_cutoff_net"], 4),
            "held_out_equity_net": equity,
        }
    return out


def _direction_block(evaluated: dict, random_refs: dict | None = None) -> dict:
    out = {}
    for win, mat_key, sig_key in (
        ("is", "gross_is", "is"),
        ("held_out", "gross_ho", "held_out"),
        ("post_cutoff", "gross_pc", "post_cutoff"),
    ):
        ics = np.array([s[sig_key]["ic_mean"] for s in evaluated["signals"]], dtype=np.float64)
        ref = random_refs.get(win) if random_refs else None
        res = direction_hit_rate(
            evaluated[mat_key],
            ic_means=ics,
            ref_hits=ref["hits"] if ref else None,
            ref_n=ref["n"] if ref else None,
        )
        out[win] = _round_dict(res, 4)
    return out


def _pool_summary(
    key: str,
    label: str,
    model: str,
    evaluated: dict,
    total_trials: int,
    alpha101_eval: dict | None = None,
    random_refs: dict | None = None,
    bench_series: dict | None = None,
    raw_meta_entry: dict | None = None,
    is_ortho: bool = False,
) -> dict:
    spec_is = _spectrum_block(evaluated["gross_is"], include_curve=True)
    spec_ho = _spectrum_block(evaluated["gross_ho"], include_curve=True)
    spec_pc = _spectrum_block(evaluated["gross_pc"], include_curve=False, ci_reps=100, shuffle_reps=100)

    # Matched-k subsampled spectra (including matched-k empirical shuffle edge & noise-trimmed PR)
    ho_matched_k38 = _round_dict(matched_k_spectrum(evaluated["gross_ho"], k=38, reps=50, shuffle_reps=60, seed=42), 4)
    pc_matched_k20 = _round_dict(matched_k_spectrum(evaluated["gross_pc"], k=20, reps=50, shuffle_reps=60, seed=42), 4)

    sat_is = breadth_saturation_curve(evaluated["gross_is"])
    sat_ho = breadth_saturation_curve(evaluated["gross_ho"])

    port_daily = portfolio_strategies(
        evaluated["gross_is"], evaluated["net_is"],
        evaluated["gross_ho"], evaluated["net_ho"],
        evaluated["gross_pc"], evaluated["net_pc"],
        selection_basis="gross",
    )
    port_daily_net_sel = portfolio_strategies(
        evaluated["gross_is"], evaluated["net_is"],
        evaluated["gross_ho"], evaluated["net_ho"],
        evaluated["gross_pc"], evaluated["net_pc"],
        selection_basis="net",
    )
    port_smoothed = portfolio_strategies(
        evaluated["sm_gross_is"], evaluated["sm_net_is"],
        evaluated["sm_gross_ho"], evaluated["sm_net_ho"],
        evaluated["sm_gross_pc"], evaluated["sm_net_pc"],
        selection_basis="gross",
    )

    is_gross_sharpes = [s["is"]["sharpe_gross"] for s in evaluated["signals"]]
    is_net_sharpes = [s["is"]["sharpe_net"] for s in evaluated["signals"]]
    sm_is_net_sharpes = [s["smoothed_is"]["sharpe_net"] for s in evaluated["signals"]]
    best_i = int(np.argmax(is_gross_sharpes))
    best_dsr_gross = deflated_sharpe_ratio(evaluated["gross_is"][:, best_i], n_trials=max(total_trials, len(is_gross_sharpes)))

    families = {}
    for s in evaluated["signals"]:
        families[s["family"]] = families.get(s["family"], 0) + 1

    top_signals = sorted(evaluated["signals"], key=lambda s: -s["is"]["sharpe_gross"])[:12]

    return {
        "key": key,
        "label": label,
        "model": model,
        "is_ortho_filtered": is_ortho,
        "headline_spectrum": "held_out" if is_ortho else "is",
        "headline_note": (
            "IS effective rank is constrained by |r| < 0.35 rejection by construction; judge generalization on spectrum_held_out (matched k=38) and spectrum_post_cutoff_matched_k20."
            if is_ortho else None
        ),
        "n_signals": len(evaluated["signals"]),
        "total_trials": int(total_trials),
        "acceptance_rate": round(len(evaluated["signals"]) / max(1, total_trials), 4),
        "families": families,
        "spectrum_is": spec_is,
        "spectrum_held_out": spec_ho,
        "spectrum_held_out_matched_k38": ho_matched_k38,
        "spectrum_post_cutoff": spec_pc,
        "spectrum_post_cutoff_matched_k20": pc_matched_k20,
        "saturation_is": [{"k": r["k"], "q": round(r["q"], 4), "n_eff_pr": round(r["n_eff_pr"], 2), "n_eff_ent": round(r["n_eff_ent"], 2)} for r in sat_is],
        "saturation_held_out": [{"k": r["k"], "q": round(r["q"], 4), "n_eff_pr": round(r["n_eff_pr"], 2), "n_eff_ent": round(r["n_eff_ent"], 2)} for r in sat_ho],
        "direction_skill": _direction_block(evaluated, random_refs=random_refs),
        "textbook_loadings": _textbook_loadings(evaluated, bench_series) if bench_series is not None else None,
        "reasoning_usage": _usage_summary(raw_meta_entry),
        "memorization_vs_alpha101": _memorization_check(evaluated, alpha101_eval) if alpha101_eval is not None else None,
        "best_is_dsr_gross": round(best_dsr_gross, 4),
        "n_positive_is_gross": int(sum(x > 0 for x in is_gross_sharpes)),
        "n_positive_is_net_daily": int(sum(x > 0 for x in is_net_sharpes)),
        "n_positive_is_net_smoothed": int(sum(x > 0 for x in sm_is_net_sharpes)),
        "median_is_sharpe_gross": round(float(np.median(is_gross_sharpes)), 3),
        "median_is_sharpe_net_daily": round(float(np.median(is_net_sharpes)), 3),
        "median_is_sharpe_net_smoothed": round(float(np.median(sm_is_net_sharpes)), 3),
        "median_held_out_sharpe_gross": round(float(np.median([s["held_out"]["sharpe_gross"] for s in evaluated["signals"]])), 3),
        "median_held_out_sharpe_net_smoothed": round(float(np.median([s["smoothed_held_out"]["sharpe_net"] for s in evaluated["signals"]])), 3),
        "median_turnover_daily": round(float(np.median([s["is"]["turnover"] for s in evaluated["signals"]])), 3),
        "median_turnover_smoothed": round(float(np.median([s["smoothed_is"]["turnover"] for s in evaluated["signals"]])), 3),
        "portfolios_daily": _format_portfolios(port_daily),
        "portfolios_daily_net_selected": _format_portfolios(port_daily_net_sel),
        "portfolios_smoothed": _format_portfolios(port_smoothed),
        "sample_signals": [
            {
                "name": s["name"],
                "family": s["family"],
                "hypothesis": s["hypothesis"],
                "expression": s["expression"],
                "is_sharpe_gross": round(s["is"]["sharpe_gross"], 2),
                "held_out_sharpe_gross": round(s["held_out"]["sharpe_gross"], 2),
                "smoothed_held_out_sharpe_net": round(s["smoothed_held_out"]["sharpe_net"], 2),
                "is_ic": round(s["is"]["ic_mean"], 4),
                "held_out_ic": round(s["held_out"]["ic_mean"], 4),
                "turnover_daily": round(s["is"]["turnover"], 2),
                "turnover_smoothed": round(s["smoothed_is"]["turnover"], 2),
            }
            for s in top_signals
        ],
    }


def _aggregate_group(
    summaries: list[dict],
    evaluated_list: list[dict],
    alpha101_eval: dict | None = None,
    random_refs: dict | None = None,
) -> dict:
    """Summarize multi-seed or multi-run variance including BOTH raw and IS-aligned book correlations."""
    def _stats(vals):
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(np.mean(arr)), 3),
            "std": round(float(np.std(arr, ddof=1)), 3) if len(arr) > 1 else 0.0,
            "min": round(float(np.min(arr)), 3),
            "max": round(float(np.max(arr)), 3),
        }

    pair_is_raw, pair_ho_raw, pair_ho_aligned, pair_pc_raw, pair_pc_aligned = [], [], [], [], []
    for i in range(len(evaluated_list)):
        si = _is_signs(evaluated_list[i])
        for j in range(i + 1, len(evaluated_list)):
            sj = _is_signs(evaluated_list[j])
            pair_is_raw.append(cross_pool_crowding(evaluated_list[i]["gross_is"], evaluated_list[j]["gross_is"])["book_corr_raw"])
            ho_c = cross_pool_crowding(evaluated_list[i]["gross_ho"], evaluated_list[j]["gross_ho"], signs_a=si, signs_b=sj)
            pc_c = cross_pool_crowding(evaluated_list[i]["gross_pc"], evaluated_list[j]["gross_pc"], signs_a=si, signs_b=sj)
            pair_ho_raw.append(ho_c["book_corr_raw"])
            pair_ho_aligned.append(ho_c["book_corr_aligned"])
            pair_pc_raw.append(pc_c["book_corr_raw"])
            pair_pc_aligned.append(pc_c["book_corr_aligned"])

    # Pooled direction skill across all runs in the group
    pooled_dir = {}
    for win, mat_key, sig_key in (("is", "gross_is", "is"), ("held_out", "gross_ho", "held_out"), ("post_cutoff", "gross_pc", "post_cutoff")):
        mat = np.column_stack([ev[mat_key] for ev in evaluated_list])
        ics = np.array([s[sig_key]["ic_mean"] for ev in evaluated_list for s in ev["signals"]], dtype=np.float64)
        ref = random_refs.get(win) if random_refs else None
        pooled_dir[win] = _round_dict(
            direction_hit_rate(mat, ic_means=ics, ref_hits=ref["hits"] if ref else None, ref_n=ref["n"] if ref else None),
            4,
        )

    vs_a101_ho = []
    if alpha101_eval is not None:
        sa = _is_signs(alpha101_eval)
        for ev in evaluated_list:
            vs_a101_ho.append(cross_pool_crowding(ev["gross_ho"], alpha101_eval["gross_ho"], signs_a=_is_signs(ev), signs_b=sa))

    return {
        "n_runs": len(summaries),
        "keys": [s["key"] for s in summaries],
        "is_n_eff_pr": _stats([s["spectrum_is"]["n_eff_pr"] for s in summaries]),
        "is_n_eff_pr_trimmed": _stats([s["spectrum_is"]["n_eff_pr_trimmed"] for s in summaries]),
        "is_n_eff_ent": _stats([s["spectrum_is"]["n_eff_ent"] for s in summaries]),
        "is_n_above_empirical": _stats([s["spectrum_is"]["n_above_empirical"] for s in summaries]),
        "is_var_top1": _stats([s["spectrum_is"]["var_top1"] * 100.0 for s in summaries]),
        "held_out_n_eff_pr": _stats([s["spectrum_held_out"]["n_eff_pr"] for s in summaries]),
        "held_out_n_eff_pr_trimmed": _stats([s["spectrum_held_out"]["n_eff_pr_trimmed"] for s in summaries]),
        "held_out_matched_k38_pr": _stats([s["spectrum_held_out_matched_k38"]["n_eff_pr"]["mean"] for s in summaries]),
        "held_out_matched_k38_trimmed_pr": _stats([s["spectrum_held_out_matched_k38"]["n_eff_pr_trimmed"]["mean"] for s in summaries]),
        "held_out_matched_k38_modes": _stats([s["spectrum_held_out_matched_k38"]["n_above_empirical"]["mean"] for s in summaries]),
        "post_cutoff_matched_k20_pr": _stats([s["spectrum_post_cutoff_matched_k20"]["n_eff_pr"]["mean"] for s in summaries]),
        "post_cutoff_matched_k20_trimmed_pr": _stats([s["spectrum_post_cutoff_matched_k20"]["n_eff_pr_trimmed"]["mean"] for s in summaries]),
        "post_cutoff_matched_k20_modes": _stats([s["spectrum_post_cutoff_matched_k20"]["n_above_empirical"]["mean"] for s in summaries]),
        "acceptance_rate_pct": _stats([s["acceptance_rate"] * 100.0 for s in summaries]),
        "total_trials": _stats([s["total_trials"] for s in summaries]),
        "within_group_is_book_raw": _stats(pair_is_raw) if pair_is_raw else None,
        "within_group_ho_book_raw": _stats(pair_ho_raw) if pair_ho_raw else None,
        "within_group_ho_book_aligned": _stats(pair_ho_aligned) if pair_ho_aligned else None,
        "within_group_pc_book_raw": _stats(pair_pc_raw) if pair_pc_raw else None,
        "within_group_pc_book_aligned": _stats(pair_pc_aligned) if pair_pc_aligned else None,
        "pooled_direction_skill": pooled_dir,
        "vs_alpha101_ho_book_raw": _stats([c["book_corr_raw"] for c in vs_a101_ho]) if vs_a101_ho else None,
        "vs_alpha101_ho_book_aligned": _stats([c["book_corr_aligned"] for c in vs_a101_ho]) if vs_a101_ho else None,
        "vs_alpha101_ho_subspace_overlap": _stats([c["subspace_overlap_top5"] for c in vs_a101_ho]) if vs_a101_ho else None,
    }


def run_all(blog_dest: Path | None = None) -> dict:
    market = load_market()
    held_out_dates = [str(d) for d in market["dates"][market["held_out_mask"]]]
    post_cutoff_dates = [str(d) for d in market["dates"][market["post_cutoff_mask"]]]

    # 0. Textbook benchmark factors (for reproducible factor-loading diagnostics)
    bench_series, bench_summary = _eval_textbook_benchmarks(market)

    # 1. Human benchmark (WorldQuant Alpha101)
    a101_spec = [{"id": aid, "name": aid, "family": "worldquant101", "hypothesis": desc, "expression": expr}
                 for aid, desc, expr in ALPHA101]
    a101_eval = _eval_pool(a101_spec, market)
    evaluated_pools = {"alpha101": a101_eval}
    raw_meta = {}

    # First pass: evaluate all saved pools so we can build pooled Random DSL reference direction hit rate
    if POOLS_DIR.exists():
        for path in sorted(POOLS_DIR.glob("*.json")):
            raw = json.loads(path.read_text())
            key = raw["pool"]
            if not raw.get("accepted"):
                continue
            evaluated_pools[key] = _eval_pool(raw["accepted"], market)
            raw_meta[key] = raw

    random_dsl_evals = [ev for k, ev in evaluated_pools.items() if k.startswith("random_dsl_s")]
    random_refs = None
    if random_dsl_evals:
        random_refs = {}
        for win, mat_key in (("is", "gross_is"), ("held_out", "gross_ho"), ("post_cutoff", "gross_pc")):
            mat = np.column_stack([ev[mat_key] for ev in random_dsl_evals])
            means = np.mean(mat, axis=0)
            random_refs[win] = {"hits": int(np.sum(means > 0.0)), "n": int(len(means))}

    summaries = {
        "alpha101": _pool_summary(
            "alpha101", "Human quant (Alpha101)", "WorldQuant 2016", a101_eval, len(ALPHA101),
            random_refs=random_refs, bench_series=bench_series,
        )
    }

    # 2. Synthetic i.i.d. Gaussian noise null (matching P=80 on T_is)
    rng = np.random.default_rng(7)
    T_is = int(market["is_mask"].sum())
    noise_mat = rng.standard_normal((T_is, 80))
    noise_summary = {
        "key": "gaussian_null",
        "label": "Gaussian i.i.d. null (P=80)",
        "n_signals": 80,
        "spectrum_is": _spectrum_block(noise_mat, include_curve=True),
        "saturation_is": [
            {"k": r["k"], "q": round(r["q"], 4), "n_eff_pr": round(r["n_eff_pr"], 2), "n_eff_ent": round(r["n_eff_ent"], 2)}
            for r in breadth_saturation_curve(noise_mat)
        ],
    }

    # 3. Build summaries for all saved pools & group multi-run families
    groups = {}
    for key, raw in raw_meta.items():
        ev = evaluated_pools[key]
        is_ortho = raw.get("mode") == "ortho" or "ortho" in key
        label = key.replace("_", " ").title()
        summary = _pool_summary(
            key, label, raw.get("model", key), ev,
            raw.get("total_trials", len(raw["accepted"])),
            alpha101_eval=a101_eval,
            random_refs=None if key.startswith("random_dsl_") else random_refs,
            bench_series=bench_series,
            raw_meta_entry=raw,
            is_ortho=is_ortho,
        )
        summaries[key] = summary
        base = re.sub(r"_(?:s|r)\d+$", "", key)
        groups.setdefault(base, []).append((summary, ev))

    group_summaries = {}
    for base, items in groups.items():
        if len(items) >= 2:
            group_summaries[base] = _aggregate_group(
                [s for s, _ in items],
                [e for _, e in items],
                alpha101_eval=a101_eval,
                random_refs=None if base == "random_dsl" else random_refs,
            )

    # 4. Pairwise crowding matrix (raw AND IS-sign-aligned on held-out and post-cutoff)
    headline_candidates = [
        "alpha101", "random_dsl_s1", "random_ortho_s1",
        "naive_haiku_r1", "naive_sonnet_r1", "naive_opus_r1", "harness_ortho_r1",
        "naive_gemini_hydrogen_r1", "naive_gemini_neon_r1", "naive_gemini_carbon_r1",
        "naive_openai_luna_r1", "naive_openai_terra_r1", "naive_openai_sol_r1",
    ]
    keys = [k for k in headline_candidates if k in evaluated_pools]
    crowding = {}
    for i, ka in enumerate(keys):
        sa = _is_signs(evaluated_pools[ka])
        for kb in keys[i + 1 :]:
            sb = _is_signs(evaluated_pools[kb])
            crowding[f"{ka}__vs__{kb}"] = {
                "a": ka,
                "b": kb,
                # Never sign-align on IS itself; only pass IS signs to held-out and post-cutoff
                "is": _round_dict(cross_pool_crowding(evaluated_pools[ka]["gross_is"], evaluated_pools[kb]["gross_is"])),
                "held_out": _round_dict(cross_pool_crowding(evaluated_pools[ka]["gross_ho"], evaluated_pools[kb]["gross_ho"], signs_a=sa, signs_b=sb)),
                "post_cutoff": _round_dict(cross_pool_crowding(evaluated_pools[ka]["gross_pc"], evaluated_pools[kb]["gross_pc"], signs_a=sa, signs_b=sb)),
            }

    # 5. Minimal-prompt ablation crowding (vs original pools and cross-lab among minimal pools)
    ablation_pairs = [
        ("ablation_minimal_haiku_r1", "naive_haiku_r1"),
        ("ablation_minimal_hydrogen_r1", "naive_gemini_hydrogen_r1"),
        ("ablation_minimal_luna_r1", "naive_openai_luna_r1"),
        ("ablation_minimal_haiku_r1", "ablation_minimal_hydrogen_r1"),
        ("ablation_minimal_haiku_r1", "ablation_minimal_luna_r1"),
        ("ablation_minimal_hydrogen_r1", "ablation_minimal_luna_r1"),
    ]
    ablation_crowding = {}
    for ka, kb in ablation_pairs:
        if ka in evaluated_pools and kb in evaluated_pools:
            sa, sb = _is_signs(evaluated_pools[ka]), _is_signs(evaluated_pools[kb])
            ablation_crowding[f"{ka}__vs__{kb}"] = {
                "a": ka,
                "b": kb,
                "is": _round_dict(cross_pool_crowding(evaluated_pools[ka]["gross_is"], evaluated_pools[kb]["gross_is"])),
                "held_out": _round_dict(cross_pool_crowding(evaluated_pools[ka]["gross_ho"], evaluated_pools[kb]["gross_ho"], signs_a=sa, signs_b=sb)),
                "post_cutoff": _round_dict(cross_pool_crowding(evaluated_pools[ka]["gross_pc"], evaluated_pools[kb]["gross_pc"], signs_a=sa, signs_b=sb)),
            }

    # 6. Carbon reasoning ablation crowding (MEDIUM vs LOW and vs flagships)
    carbon_ablation_pairs = [
        ("naive_gemini_carbon_medium_r1", "naive_gemini_carbon_r1"),
        ("naive_gemini_carbon_medium_r2", "naive_gemini_carbon_r2"),
        ("naive_gemini_carbon_medium_r1", "naive_gemini_carbon_r2"),
        ("naive_gemini_carbon_medium_r2", "naive_gemini_carbon_r1"),
        ("naive_gemini_carbon_medium_r1", "naive_gemini_carbon_medium_r2"),
        ("naive_gemini_carbon_medium_r1", "naive_opus_r1"),
        ("naive_gemini_carbon_medium_r1", "naive_openai_sol_r1"),
        ("naive_gemini_carbon_medium_r1", "naive_gemini_hydrogen_r1"),
        ("naive_gemini_carbon_medium_r1", "naive_gemini_neon_r1"),
        ("naive_gemini_carbon_medium_r1", "harness_ortho_r1"),
    ]
    carbon_ablation_crowding = {}
    for ka, kb in carbon_ablation_pairs:
        if ka in evaluated_pools and kb in evaluated_pools:
            sa, sb = _is_signs(evaluated_pools[ka]), _is_signs(evaluated_pools[kb])
            carbon_ablation_crowding[f"{ka}__vs__{kb}"] = {
                "a": ka,
                "b": kb,
                "is": _round_dict(cross_pool_crowding(evaluated_pools[ka]["gross_is"], evaluated_pools[kb]["gross_is"])),
                "held_out": _round_dict(cross_pool_crowding(evaluated_pools[ka]["gross_ho"], evaluated_pools[kb]["gross_ho"], signs_a=sa, signs_b=sb)),
                "post_cutoff": _round_dict(cross_pool_crowding(evaluated_pools[ka]["gross_pc"], evaluated_pools[kb]["gross_pc"], signs_a=sa, signs_b=sb)),
            }

    out = {
        "meta": {
            **market["meta"],
            "is_days": int(market["is_mask"].sum()),
            "held_out_days": int(market["held_out_mask"].sum()),
            "post_cutoff_days": int(market["post_cutoff_mask"].sum()),
            "cost_bps": DEFAULT_COST_BPS,
            "smoothed_alpha": 0.2,
            "headline_portfolio": "portfolios_smoothed.ew_is_aligned",
            "headline_portfolio_note": "Pre-declared headline portfolio is equal-weight EMA-smoothed (alpha=0.2, ~5d hold) with signs fixed strictly from IS gross mean; other portfolio methods are reported as robustness checks. Observed held-out alpha differences are not statistically significant.",
            "scope_note": "AI pools span three frontier labs: Anthropic Claude 5.5 (Haiku, Sonnet, Opus + Haiku orthogonal harness; cutoff Jun 2026), Google Gemini 4 (Hydrogen, Neon, Carbon; cutoff Mar 2026, uniform thinkingLevel=LOW), and OpenAI GPT-6 (Luna May 18 2026, Terra Jun 1 2026, Sol Jun 1 2026), plus a 3-lab minimal-prompt ablation.",
            "execution_rule": "Signal computed after close(t), traded at open(t+1), held to open(t+2); dollar-neutral unit-gross-leverage rank book. Smoothed variant applies EMA(alpha=0.2, ~5-day hold) to daily weights before computing turnover and net returns.",
        },
        "held_out_dates": held_out_dates,
        "post_cutoff_dates": post_cutoff_dates,
        "textbook_benchmarks": bench_summary,
        "gaussian_null": noise_summary,
        "pools": summaries,
        "multi_run_groups": group_summaries,
        "crowding": crowding,
        "ablation_minimal_crowding": ablation_crowding,
        "carbon_reasoning_ablation": carbon_ablation_crowding,
    }

    (DATA / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote analysis -> {DATA / 'results.json'}")
    if blog_dest is not None:
        keep_pools = set(keys)
        slim_pools = {}
        for k, v in out["pools"].items():
            if k not in keep_pools:
                continue
            entry = dict(v)
            for pk in ("portfolios_daily", "portfolios_daily_net_selected", "portfolios_smoothed"):
                entry[pk] = {
                    sn: {fk: fv for fk, fv in sr.items() if fk != "held_out_equity_net"}
                    for sn, sr in v[pk].items()
                }
            slim_pools[k] = entry
        slim = {
            "meta": out["meta"],
            "textbook_benchmarks": out["textbook_benchmarks"],
            "gaussian_null": out["gaussian_null"],
            "pools": slim_pools,
            "multi_run_groups": out["multi_run_groups"],
            "crowding": out["crowding"],
            "ablation_minimal_crowding": out["ablation_minimal_crowding"],
            "carbon_reasoning_ablation": out["carbon_reasoning_ablation"],
        }
        blog_dest.mkdir(parents=True, exist_ok=True)
        (blog_dest / "summary.json").write_text(json.dumps(slim, separators=(",", ":")))
        print(f"Exported blog data -> {blog_dest / 'summary.json'} ({(blog_dest / 'summary.json').stat().st_size / 1024:.1f} KB)")
    return out


if __name__ == "__main__":
    dest = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else None
    run_all(dest)
