"""Experiment 2 (GPU): Layer-by-Layer Linear Probes + Residual-Stream Activation Steering.

1. Passes Part I real signals (strictly IS 2021-2024 mom_60d & PC1 loadings from
   `data/part2/part1_probe_dataset.json`) through an open Instruct model to extract
   residual-stream activations at every transformer layer.
2. Evaluates 5-fold cross-validated Ridge R^2 across all layers to identify where
   the model linearly encodes the empirical momentum factor, and computes the
   difference-in-means steering direction v_mom (top 20% vs bottom 20% IS mom_60d).
3. Sweeps residual-stream steering at peak layer l*:
     h <- h - alpha * sigma * v_mom
   for alpha in {-1.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0}, plus:
   - Control A: Random orthogonal vector steering (same norm, alpha in {1.0, 2.0})
   - Control B: Negative prompting ("Do NOT propose momentum or low-vol", alpha = 0.0)
"""
import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from interp.prompts import (
    CHAT_SYSTEM,
    CHAT_SYSTEM_NO_MOM,
    CHAT_USER,
    canonical_hash,
    is_valid_dsl_expr,
    normalize_expr,
)


MOM_ALPHAS = (-1.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0)
RAND_ALPHAS = (1.0, 2.0, 5.0)


def _get_decoder_layers(model):
    """Locate the transformer block ModuleList across Qwen/Llama/Gemma architectures."""
    for attr_path in ("model.layers", "model.language_model.layers", "transformer.h"):
        cur = model
        ok = True
        for part in attr_path.split("."):
            if hasattr(cur, part):
                cur = getattr(cur, part)
            else:
                ok = False
                break
        if ok:
            return cur
    raise RuntimeError(f"Could not locate decoder layers on {type(model).__name__}")


def _ridge_cv_r2(X: np.ndarray, y: np.ndarray, k_folds: int = 5, lam: float = 100.0, seed: int = 42) -> float:
    """Fast closed-form k-fold Ridge R^2 in dual/primal space without sklearn dependency."""
    rng = np.random.default_rng(seed)
    n = len(y)
    idx = rng.permutation(n)
    preds = np.zeros(n, dtype=np.float64)
    folds = np.array_split(idx, k_folds)
    for fi in range(k_folds):
        val = folds[fi]
        tr = np.concatenate([folds[j] for j in range(k_folds) if j != fi])
        X_tr, y_tr = X[tr], y[tr]
        X_va = X[val]
        mu_x = X_tr.mean(axis=0, keepdims=True)
        sd_x = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
        Z_tr = (X_tr - mu_x) / sd_x
        Z_va = (X_va - mu_x) / sd_x
        mu_y = y_tr.mean()
        yc = y_tr - mu_y
        # Dual ridge: w = Z^T (Z Z^T + lam I)^-1 yc (fast since n ~ 1000 < d ~ 4096)
        K = Z_tr @ Z_tr.T
        K[np.diag_indices_from(K)] += lam
        dual = np.linalg.solve(K, yc)
        preds[val] = mu_y + (Z_va @ (Z_tr.T @ dual))
    ss_res = float(np.sum((y - preds) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


@torch.inference_mode()
def extract_layer_activations(model, tok, expressions: list[str], batch_size: int = 32) -> np.ndarray:
    """Return (N, L, D) float32 array of last-token hidden states across all decoder layers."""
    prompts = [f"Daily US equity cross-sectional alpha formula:\n{e}" for e in expressions]
    tok.padding_side = "left"
    all_layers = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(model.device)
        out = model(**enc, output_hidden_states=True, use_cache=False)
        # hidden_states[1:] are outputs of each decoder layer (len = n_layers)
        hs = torch.stack([h[:, -1, :].float().cpu() for h in out.hidden_states[1:]], dim=1)  # (B, L, D)
        all_layers.append(hs.numpy())
    return np.concatenate(all_layers, axis=0)


def _chat_prompt(tok, system: str, user: str) -> str:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except Exception:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.inference_mode()
def generate_steered_pool(
    model,
    tok,
    layer_module,
    pool_name: str,
    repo_id: str,
    steer_vec: torch.Tensor | None,
    alpha: float,
    system: str,
    target_valid: int = 100,
    batch_size: int = 24,
    max_rounds: int = 20,
    seed: int = 303,
    out_dir: Path = Path("out_exp2"),
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{pool_name}.json"
    if out_path.exists():
        existing = json.loads(out_path.read_text())
        if len(existing.get("accepted", [])) >= target_valid:
            print(f"[skip] {pool_name} already complete", flush=True)
            return existing

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    prompt_text = _chat_prompt(tok, system, CHAT_USER)
    enc = tok([prompt_text], return_tensors="pt")
    in1 = enc["input_ids"].to(model.device)
    am1 = enc["attention_mask"].to(model.device)
    prompt_len = in1.shape[1]

    hook_handle = None
    if steer_vec is not None and abs(alpha) > 1e-9:
        delta_cpu = (-alpha * steer_vec).view(1, 1, -1)

        def _hook(_mod, _inp, output):
            if isinstance(output, tuple):
                x = output[0]
                return (x + delta_cpu.to(device=x.device, dtype=x.dtype),) + output[1:]
            return output + delta_cpu.to(device=output.device, dtype=output.dtype)

        hook_handle = layer_module.register_forward_hook(_hook)

    accepted = []
    seen = set()
    total_samples = 0
    syntax_valid_total = 0
    dup_count = 0
    t0 = time.time()

    try:
        for rnd in range(1, max_rounds + 1):
            if len(accepted) >= target_valid:
                break
            cur_bs = min(batch_size, max(8, (target_valid - len(accepted)) * 2))
            out_ids = model.generate(
                input_ids=in1.expand(cur_bs, -1).contiguous(),
                attention_mask=am1.expand(cur_bs, -1).contiguous(),
                do_sample=True,
                temperature=0.85,
                top_p=0.95,
                max_new_tokens=96,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            texts = tok.batch_decode(out_ids[:, prompt_len:], skip_special_tokens=True)
            added = 0
            for raw_txt in texts:
                total_samples += 1
                expr = normalize_expr(raw_txt)
                ok, _ = is_valid_dsl_expr(expr)
                if not ok:
                    continue
                syntax_valid_total += 1
                h = canonical_hash(expr)
                if h in seen:
                    dup_count += 1
                    continue
                seen.add(h)
                accepted.append({
                    "id": f"{pool_name}_{len(accepted) + 1:03d}",
                    "name": f"sig_{len(accepted) + 1:03d}",
                    "family": "steered",
                    "hypothesis": "",
                    "expression": expr,
                })
                added += 1
                if len(accepted) >= target_valid:
                    break
            print(
                f"[{pool_name}] round {rnd:2d}: +{added:2d} (total {len(accepted)}/{target_valid}), "
                f"syntax={syntax_valid_total}/{total_samples} ({100*syntax_valid_total/max(1,total_samples):.1f}%) ({time.time()-t0:.1f}s)",
                flush=True,
            )
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    state = {
        "pool": pool_name,
        "model": repo_id,
        "alpha": alpha,
        "total_trials": total_samples,
        "syntax_valid_total": syntax_valid_total,
        "syntax_valid_rate": round(syntax_valid_total / max(1, total_samples), 4),
        "duplicates": dup_count,
        "elapsed_sec": round(time.time() - t0, 1),
        "accepted": accepted,
    }
    out_path.write_text(json.dumps(state, indent=2) + "\n")
    return state


def run_seed_sweep(tag: str, repo_id: str, out_dir: Path, seeds: list[int], mom_alphas, rand_alphas,
                   negprompt: bool, target_valid: int = 100):
    """Re-run steering conditions with extra sampling seeds, reusing the saved probe layer and vectors."""
    hf_token = os.environ.get("HF_TOKEN")
    probe = json.loads((out_dir / f"probe_{tag}.json").read_text())
    best_l = probe["best_layer"]
    v_mom = torch.tensor(np.load(out_dir / f"vmom_{tag}_L{best_l}.npy"), dtype=torch.float32)
    v_rand = torch.tensor(np.load(out_dir / f"vrand_{tag}_L{best_l}.npy"), dtype=torch.float32)
    tok = AutoTokenizer.from_pretrained(repo_id, token=hf_token, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        repo_id, torch_dtype=torch.bfloat16, device_map="auto", token=hf_token, trust_remote_code=True
    )
    model.eval()
    layer = _get_decoder_layers(model)[best_l]
    try:
        for seed in seeds:
            for kind, vec, alphas in (("mom", v_mom, mom_alphas), ("rand", v_rand, rand_alphas)):
                for alpha in alphas:
                    a_lbl = (f"m{abs(alpha):.1f}" if alpha < 0 else f"p{alpha:.1f}").replace(".", "_")
                    generate_steered_pool(model, tok, layer, pool_name=f"steer_{tag}_{kind}_{a_lbl}_s{seed}",
                                          repo_id=repo_id, steer_vec=vec, alpha=alpha, system=CHAT_SYSTEM,
                                          target_valid=target_valid, seed=seed, out_dir=out_dir)
            if negprompt:
                generate_steered_pool(model, tok, layer, pool_name=f"steer_{tag}_negprompt_s{seed}", repo_id=repo_id,
                                      steer_vec=None, alpha=0.0, system=CHAT_SYSTEM_NO_MOM,
                                      target_valid=target_valid, seed=seed, out_dir=out_dir)
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_for_model(tag: str, repo_id: str, probe_path: Path, out_dir: Path, target_valid: int = 100):
    hf_token = os.environ.get("HF_TOKEN")
    ds = json.loads(probe_path.read_text())["signals"]
    exprs = [s["expression"] for s in ds]
    y_mom = np.array([s["is_mom_60d"] for s in ds], dtype=np.float64)
    y_pc1 = np.array([s["is_pc1"] for s in ds], dtype=np.float64)

    print(f"\n=== EXP 2 PROBE + STEERING: {tag} ({repo_id}) on {len(exprs)} Part I signals ===", flush=True)
    tok = AutoTokenizer.from_pretrained(repo_id, token=hf_token, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        repo_id, torch_dtype=torch.bfloat16, device_map="auto", token=hf_token, trust_remote_code=True
    )
    model.eval()
    layers = _get_decoder_layers(model)

    try:
        t0 = time.time()
        H = extract_layer_activations(model, tok, exprs, batch_size=32)  # (N, L, D)
        N, L, D = H.shape
        print(f"[probe] Extracted activations shape={H.shape} in {time.time()-t0:.1f}s", flush=True)

        # Layer-by-layer 5-fold CV Ridge R^2 for IS mom_60d and IS PC1
        r2_mom, r2_pc1 = [], []
        for l_idx in range(L):
            r2_m = _ridge_cv_r2(H[:, l_idx, :], y_mom, k_folds=5, lam=200.0)
            r2_p = _ridge_cv_r2(H[:, l_idx, :], y_pc1, k_folds=5, lam=200.0)
            r2_mom.append(round(r2_m, 4))
            r2_pc1.append(round(r2_p, 4))
            if l_idx % 4 == 0 or l_idx == L - 1:
                print(f"  layer {l_idx:2d}/{L-1}: R2(mom_60d)={r2_m:.4f}  R2(pc1)={r2_p:.4f}", flush=True)

        # Pick peak layer in middle-to-late range [35%, 80%] so steering modulates semantics cleanly
        lo_l, hi_l = int(0.35 * L), int(0.80 * L)
        best_l = int(lo_l + np.argmax(r2_mom[lo_l:hi_l]))
        print(f"[probe] Peak steering layer l*={best_l}/{L-1}: R2(mom_60d)={r2_mom[best_l]:.4f}, R2(pc1)={r2_pc1[best_l]:.4f}", flush=True)

        # Compute difference-in-means steering direction (top 20% vs bottom 20% IS mom_60d)
        # scaled to the typical residual-stream RMS norm difference (natural steering scale = 1.0)
        H_l = H[:, best_l, :]
        q_hi, q_lo = np.quantile(y_mom, 0.80), np.quantile(y_mom, 0.20)
        mu_hi = H_l[y_mom >= q_hi].mean(axis=0)
        mu_lo = H_l[y_mom <= q_lo].mean(axis=0)
        v_raw = mu_hi - mu_lo
        v_norm = float(np.linalg.norm(v_raw))
        v_unit = v_raw / max(v_norm, 1e-12)
        # Natural unit scale = ||mu_hi - mu_lo|| so alpha=1.0 moves from high-mom mean to low-mom mean!
        v_mom = torch.tensor(v_raw, dtype=torch.float32)

        # Random orthogonal unit vector with identical norm ||v_raw||
        rng = np.random.default_rng(777)
        r_vec = rng.standard_normal(D)
        r_vec = r_vec - float(np.dot(r_vec, v_unit)) * v_unit
        r_vec = (r_vec / np.linalg.norm(r_vec)) * v_norm
        v_rand = torch.tensor(r_vec, dtype=torch.float32)

        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"probe_{tag}.json").write_text(json.dumps({
            "tag": tag,
            "model": repo_id,
            "n_signals": N,
            "n_layers": L,
            "hidden_dim": D,
            "r2_mom_60d_by_layer": r2_mom,
            "r2_pc1_by_layer": r2_pc1,
            "best_layer": best_l,
            "best_r2_mom_60d": r2_mom[best_l],
            "best_r2_pc1": r2_pc1[best_l],
            "diff_in_means_norm": round(v_norm, 4),
            "mean_activation_norm": round(float(np.mean(np.linalg.norm(H_l, axis=1))), 4),
            "steer_to_activation_norm_ratio": round(v_norm / max(float(np.mean(np.linalg.norm(H_l, axis=1))), 1e-12), 4),
            "alphas_mom": list(MOM_ALPHAS),
            "alphas_rand": list(RAND_ALPHAS),
        }, indent=2) + "\n")
        np.save(out_dir / f"vmom_{tag}_L{best_l}.npy", v_raw.astype(np.float32))
        np.save(out_dir / f"vrand_{tag}_L{best_l}.npy", r_vec.astype(np.float32))

        target_layer = layers[best_l]

        # Sweep alpha (negative = steer TOWARD momentum; positive = away). 5 and 8 guard against
        # the diff-in-means vector being too small relative to the residual norm to move anything.
        for alpha in MOM_ALPHAS:
            a_lbl = f"m{abs(alpha):.1f}" if alpha < 0 else f"p{alpha:.1f}"
            a_lbl = a_lbl.replace(".", "_")
            generate_steered_pool(
                model, tok, target_layer,
                pool_name=f"steer_{tag}_mom_{a_lbl}",
                repo_id=repo_id,
                steer_vec=v_mom,
                alpha=alpha,
                system=CHAT_SYSTEM,
                target_valid=target_valid,
                out_dir=out_dir,
            )

        # Control A: Random orthogonal direction steering (same norm)
        for alpha in RAND_ALPHAS:
            a_lbl = f"p{alpha:.1f}".replace(".", "_")
            generate_steered_pool(
                model, tok, target_layer,
                pool_name=f"steer_{tag}_rand_{a_lbl}",
                repo_id=repo_id,
                steer_vec=v_rand,
                alpha=alpha,
                system=CHAT_SYSTEM,
                target_valid=target_valid,
                out_dir=out_dir,
            )

        # Control B: Negative prompting at alpha = 0.0
        generate_steered_pool(
            model, tok, target_layer,
            pool_name=f"steer_{tag}_negprompt",
            repo_id=repo_id,
            steer_vec=None,
            alpha=0.0,
            system=CHAT_SYSTEM_NO_MOM,
            target_valid=target_valid,
            out_dir=out_dir,
        )
    finally:
        del model
        del tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen3_8b", "llama31_8b"])
    ap.add_argument("--probe-data", default="part1_probe_dataset.json")
    ap.add_argument("--target", type=int, default=100)
    ap.add_argument("--out-dir", default="out_exp2")
    ap.add_argument("--seed-sweep", type=int, nargs="+", default=None,
                    help="extra sampling seeds; reuses saved probe vectors instead of re-extracting")
    ap.add_argument("--sweep-mom-alphas", type=float, nargs="+", default=[-1.5, 0.0, 1.0, 2.0])
    ap.add_argument("--sweep-rand-alphas", type=float, nargs="+", default=[2.0])
    args = ap.parse_args()

    repos = {
        "qwen3_8b": "Qwen/Qwen3-8B",
        "llama31_8b": "meta-llama/Llama-3.1-8B-Instruct",
    }
    for m in args.models:
        try:
            if args.seed_sweep:
                run_seed_sweep(m, repos[m], Path(args.out_dir), args.seed_sweep, args.sweep_mom_alphas,
                               args.sweep_rand_alphas, negprompt=True, target_valid=args.target)
                continue
            run_for_model(m, repos[m], Path(args.probe_data), Path(args.out_dir), target_valid=args.target)
        except Exception as e:  # one model failing must not block the other
            print(f"[FAILED] {m}: {type(e).__name__}: {str(e)[:300]}", flush=True)
            Path(args.out_dir).mkdir(parents=True, exist_ok=True)
            (Path(args.out_dir) / f"FAILED_{m}.txt").write_text(f"{type(e).__name__}: {e}\n")


if __name__ == "__main__":
    main()
