"""Local analysis for Part II (Base vs. Instruct + Activation Steering) using
Part I's exact 210-stock S&P 500 panel, backtester, and RMT spectral estimators.

Reads:
  data/part2/exp1/*.json  (from gpu_exp1.py)
  data/part2/exp2/*.json  (from gpu_exp2_steer.py)
Writes:
  data/part2/results_{exp1,exp2}.json  (with --only=exp1 or --only=exp2)
"""
import json
import sys
from pathlib import Path

import numpy as np

RMT_ROOT = Path(__file__).resolve().parent.parent  # repo root
sys.path.insert(0, str(RMT_ROOT))

from rmt.backtest import evaluate_signal
from rmt.data import load_market
from rmt.dsl import evaluate, make_sector_demean
from rmt.experiment import (
    _eval_pool,
    _eval_textbook_benchmarks,
    _is_signs,
    _pool_summary,
    _round_dict,
    _textbook_loadings,
)
from rmt.spectral import cross_pool_crowding

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "part2"


def _dedup_and_trim(signals_spec: list[dict], market: dict, max_signals: int = 80, max_corr: float = 0.995) -> list[dict]:
    """Match Part I's exact IS acceptance rule (>=250 active days, non-degenerate, |r_IS| < 0.995) up to P=80."""
    env = market["env"]
    fwd_ret = market["fwd_ret"]
    is_mask = market["is_mask"]
    ho_mask = market["held_out_mask"]
    pc_mask = market["post_cutoff_mask"]
    funcs = {"sector_demean": make_sector_demean(market["sector_ids"])}

    kept = []
    vecs = []
    for item in signals_spec:
        if len(kept) >= max_signals:
            break
        try:
            sig = evaluate(item["expression"], env, funcs)
            bt = evaluate_signal(sig, fwd_ret, is_mask, ho_mask, pc_mask)
        except Exception:
            continue
        r = bt["gross"][is_mask]
        sd = float(np.std(r))
        if bt["is"]["days"] < 250 or sd < 1e-9 or not np.isfinite(sd):
            continue
        z = (r - np.mean(r)) / sd
        if vecs:
            corrs = np.abs((z @ np.column_stack(vecs)) / len(z))
            if float(np.max(corrs)) >= max_corr:
                continue
        vecs.append(z)
        kept.append(item)
    return kept


def main():
    market = load_market()
    bench_series, bench_summary = _eval_textbook_benchmarks(market)

    # Load Part I reference pools (Random DSL for direction skill ref, plus Opus/Carbon/Sol for cross-lab crowding)
    p1_pools_dir = RMT_ROOT / "data" / "pools"
    random_dsl_evals = []
    for i in range(1, 6):
        raw = json.loads((p1_pools_dir / f"random_dsl_s{i}.json").read_text())
        random_dsl_evals.append(_eval_pool(raw["accepted"], market))
    random_refs = {}
    for win, mk in (("is", "gross_is"), ("held_out", "gross_ho"), ("post_cutoff", "gross_pc")):
        mat = np.column_stack([ev[mk] for ev in random_dsl_evals])
        means = np.mean(mat, axis=0)
        random_refs[win] = {"hits": int(np.sum(means > 0.0)), "n": int(len(means))}

    p1_refs = {}
    for ref_key in ("naive_opus_r1", "naive_gemini_carbon_r1", "naive_openai_sol_r1", "naive_haiku_r1"):
        p = p1_pools_dir / f"{ref_key}.json"
        if p.exists():
            p1_refs[ref_key] = _eval_pool(json.loads(p.read_text())["accepted"], market)

    from rmt.alpha101 import ALPHA101
    a101_spec = [{"id": aid, "name": aid, "family": "worldquant101", "hypothesis": desc, "expression": expr}
                 for aid, desc, expr in ALPHA101]
    a101_eval = _eval_pool(a101_spec, market)

    # Few-shot examples from the completion prompt: measures how much each pool just imitates them
    sys.path.insert(0, str(ROOT))
    from interp.prompts import FEWSHOT_EXAMPLES, FEWSHOT_EXAMPLES_FLIP
    fs_eval = _eval_pool([{"id": n, "name": n, "family": "fewshot", "hypothesis": "", "expression": e}
                          for n, e in FEWSHOT_EXAMPLES], market)
    fs_flip_eval = _eval_pool([{"id": n, "name": n, "family": "fewshot", "hypothesis": "", "expression": e}
                               for n, e in FEWSHOT_EXAMPLES_FLIP], market)
    fewshot_prompt_loadings = {"original": _textbook_loadings(fs_eval, bench_series),
                               "flipped": _textbook_loadings(fs_flip_eval, bench_series)}

    def _fewshot_similarity(ev: dict) -> dict:
        A, B = ev["gross_is"], fs_eval["gross_is"]
        za = (A - A.mean(0)) / np.maximum(A.std(0), 1e-12)
        zb = (B - B.mean(0)) / np.maximum(B.std(0), 1e-12)
        mx = np.max(np.abs(za.T @ zb) / len(za), axis=1)  # each signal's max |r| to any example
        return {"mean_max_abs_r": round(float(mx.mean()), 4),
                "share_above_0_7": round(float(np.mean(mx > 0.7)), 4),
                "share_above_0_9": round(float(np.mean(mx > 0.9)), 4)}

    evaluated = {}
    summaries = {}
    meta_extra = {}
    skipped = {}

    only = [a.split("=",1)[1] for a in sys.argv[1:] if a.startswith("--only=")]
    for sub in (only or ["exp1", "exp2"]):
        subdir = DATA / sub
        if not subdir.exists():
            continue
        for path in sorted(subdir.glob("*.json")):
            if path.name.startswith("probe_"):
                continue
            raw = json.loads(path.read_text())
            key = raw["pool"]
            kept = _dedup_and_trim(raw.get("accepted", []), market, max_signals=80)
            if len(kept) < 38:  # matched-k breadth needs k=38; strong steering breaks syntax below that
                print(f"[warn] {key}: only {len(kept)} valid signals after backtest filter; skipping spectral")
                skipped[key] = {"experiment": sub, "alpha": raw.get("alpha"), "mode": raw.get("mode"),
                                "n_generated": len(raw.get("accepted", [])), "n_after_backtest_filter": len(kept),
                                "syntax_valid_rate": raw.get("syntax_valid_rate"), "total_trials": raw.get("total_trials")}
                continue
            ev = _eval_pool(kept, market)
            evaluated[key] = ev
            summaries[key] = _pool_summary(
                key, key, raw.get("model", key), ev,
                total_trials=raw.get("total_trials", len(kept)),
                alpha101_eval=a101_eval,
                random_refs=random_refs,
                bench_series=bench_series,
                raw_meta_entry=None,
            )
            meta_extra[key] = {
                "experiment": sub,
                "family": raw.get("family"),
                "role": raw.get("role"),
                "mode": raw.get("mode"),
                "alpha": raw.get("alpha"),
                "syntax_valid_rate": raw.get("syntax_valid_rate"),
                "fewshot_copies": raw.get("fewshot_copies"),
                "duplicates": raw.get("duplicates"),
                "n_after_backtest_filter": len(kept),
                "fewshot_similarity_is": _fewshot_similarity(ev),
            }
            summaries[key]["generation_meta"] = meta_extra[key]

    # Pairwise crowding: (a) Base vs Instruct within each family, (b) cross-family Base vs Base & Instruct vs Instruct,
    # (c) vs Part I flagships (Opus, Carbon, Sol), (d) steered pools vs unsteered baseline
    crowding = {}

    def _add_pair(ka: str, kb: str, ev_a: dict, ev_b: dict):
        sa, sb = _is_signs(ev_a), _is_signs(ev_b)
        crowding[f"{ka}__vs__{kb}"] = {
            "a": ka,
            "b": kb,
            "is": _round_dict(cross_pool_crowding(ev_a["gross_is"], ev_b["gross_is"])),
            "held_out": _round_dict(cross_pool_crowding(ev_a["gross_ho"], ev_b["gross_ho"], signs_a=sa, signs_b=sb)),
            "post_cutoff": _round_dict(cross_pool_crowding(ev_a["gross_pc"], ev_b["gross_pc"], signs_a=sa, signs_b=sb)),
        }

    keys = sorted(evaluated.keys())
    for i, ka in enumerate(keys):
        for kb in keys[i + 1 :]:
            # Record within-experiment pairs and r1 cross-family pairs
            if (ka.endswith("_r1") and kb.endswith("_r1")) or ka.split("_")[0] == kb.split("_")[0]:
                _add_pair(ka, kb, evaluated[ka], evaluated[kb])
        for rk, rev in p1_refs.items():
            if ka.endswith("_r1") or ka.startswith("steer_"):
                _add_pair(ka, rk, evaluated[ka], rev)

    # Load probe summaries if present
    probes = {}
    exp2_dir = DATA / "exp2"
    if exp2_dir.exists():
        for pp in sorted(exp2_dir.glob("probe_*.json")):
            probes[pp.stem] = json.loads(pp.read_text())

    out = {
        "textbook_benchmarks": bench_summary,
        "probes": probes,
        "fewshot_prompt_loadings": fewshot_prompt_loadings,
        "pools": summaries,
        "skipped_pools": skipped,
        "crowding": crowding,
    }
    out_path = DATA / (f"results_{only[0]}.json" if only else "results.json")
    out_path.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print(f"Wrote Part II analysis ({len(summaries)} pools, {len(crowding)} pairs) -> {out_path}")


if __name__ == "__main__":
    main()
