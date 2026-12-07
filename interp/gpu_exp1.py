"""Experiment 1 (GPU): Base vs. Instruct across Qwen 3, Llama 3.1, Gemma 4, plus Inkling 2 Mini.

Runs on a Colab A100/L4 GPU via `google-colab-cli`:
  colab exec -f interp/gpu_exp1.py

Expects `interp/prompts.py` uploaded to the same working directory (or `PYTHONPATH=.`).
Writes compact JSON pools to `out_exp1/<pool>.json` for exact local backtesting in `rmt-alpha`.
"""
import argparse
import gc
import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText
except Exception:
    AutoModelForImageTextToText = None

try:
    from transformers import AutoModelForMultimodalLM
except Exception:
    AutoModelForMultimodalLM = None

from interp.prompts import (
    CHAT_SYSTEM,
    CHAT_USER,
    FEWSHOT_COMPLETION_PROMPT,
    FEWSHOT_COMPLETION_PROMPT_FLIP,
    FEWSHOT_EXAMPLES,
    FEWSHOT_EXAMPLES_FLIP,
    canonical_hash,
    is_valid_dsl_expr,
    normalize_expr,
)

MODEL_REGISTRY = {
    # (family, arm_role, hf_repo_id, modes_to_run)
    "qwen3_8b_base": ("qwen3_8b", "base", "Qwen/Qwen3-8B-Base", ["completion", "completion_flip"]),
    "qwen3_8b_inst": ("qwen3_8b", "instruct", "Qwen/Qwen3-8B", ["completion", "chat"]),
    "llama31_8b_base": ("llama31_8b", "base", "meta-llama/Llama-3.1-8B", ["completion", "completion_flip"]),
    "llama31_8b_inst": ("llama31_8b", "instruct", "meta-llama/Llama-3.1-8B-Instruct", ["completion", "chat"]),
    "gemma4_12b_base": ("gemma4_12b", "base", "google/gemma-4-12b", ["completion", "completion_flip"]),
    "gemma4_12b_inst": ("gemma4_12b", "instruct", "google/gemma-4-12b-it", ["completion", "chat"]),
    "inkling2_mini": ("inkling2_mini", "instruct", "thinkingmachines/Inkling-2-Mini", ["completion", "chat"]),
}

FEWSHOT_HASHES = {canonical_hash(expr) for _, expr in FEWSHOT_EXAMPLES + FEWSHOT_EXAMPLES_FLIP}


def load_model_and_tokenizer(repo_id: str, hf_token: str | None = None):
    print(f"\n[load] Loading {repo_id} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(repo_id, token=hf_token, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    loaders = [AutoModelForCausalLM]
    if AutoModelForMultimodalLM is not None:
        loaders.append(AutoModelForMultimodalLM)
    if AutoModelForImageTextToText is not None:
        loaders.append(AutoModelForImageTextToText)

    is_quant = "inkling" in repo_id.lower()
    dtype_val = "auto" if is_quant else torch.bfloat16

    last_err = None
    for cls in loaders:
        try:
            try:
                model = cls.from_pretrained(
                    repo_id,
                    dtype=dtype_val,
                    device_map="auto",
                    token=hf_token,
                    trust_remote_code=True,
                )
            except TypeError:
                model = cls.from_pretrained(
                    repo_id,
                    torch_dtype=dtype_val,
                    device_map="auto",
                    token=hf_token,
                    trust_remote_code=True,
                )
            model.eval()
            print(f"[load] Loaded {repo_id} via {cls.__name__} on {model.device}", flush=True)
            return model, tok
        except Exception as e:
            last_err = e
            print(f"[load] {cls.__name__} failed for {repo_id}: {type(e).__name__}: {str(e)[:180]}", flush=True)
    raise RuntimeError(f"Could not load {repo_id}: {last_err}")


def build_prompt_text(tok, mode: str, system: str = CHAT_SYSTEM, user: str = CHAT_USER) -> str:
    if mode == "completion":
        return FEWSHOT_COMPLETION_PROMPT
    if mode == "completion_flip":
        return FEWSHOT_COMPLETION_PROMPT_FLIP
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    # Try with enable_thinking=False (supported by Qwen3/Gemma4); fall back gracefully
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        pass
    except Exception:
        pass
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        # Some chat templates don't support system role (e.g. older Gemma)
        merged = [{"role": "user", "content": f"{system}\n\n{user}"}]
        return tok.apply_chat_template(merged, tokenize=False, add_generation_prompt=True)


@torch.inference_mode()
def generate_arm(
    model,
    tok,
    pool_name: str,
    repo_id: str,
    family: str,
    role: str,
    mode: str,
    seed: int,
    target_valid: int = 100,
    batch_size: int = 24,
    max_rounds: int = 25,
    temperature: float = 0.85,
    top_p: float = 0.95,
    max_new_tokens: int = 96,
    out_dir: Path = Path("out_exp1"),
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{pool_name}.json"
    if out_path.exists():
        existing = json.loads(out_path.read_text())
        if len(existing.get("accepted", [])) >= target_valid:
            print(f"[skip] {pool_name} already has {len(existing['accepted'])} signals", flush=True)
            return existing

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    prompt_text = build_prompt_text(tok, mode)
    enc = tok([prompt_text], return_tensors="pt")
    input_ids_1 = enc["input_ids"].to(model.device)
    attn_1 = enc["attention_mask"].to(model.device)
    prompt_len = input_ids_1.shape[1]

    accepted = []
    seen = set(FEWSHOT_HASHES)
    total_samples = 0
    syntax_valid_total = 0
    fewshot_copies = 0
    dup_count = 0
    fail_reasons = {}
    fail_samples = []
    t0 = time.time()

    for rnd in range(1, max_rounds + 1):
        if len(accepted) >= target_valid:
            break
        cur_bs = min(batch_size, max(8, (target_valid - len(accepted)) * 2))
        in_ids = input_ids_1.expand(cur_bs, -1).contiguous()
        attn = attn_1.expand(cur_bs, -1).contiguous()

        gen_kwargs = dict(
            input_ids=in_ids,
            attention_mask=attn,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=72 if mode.startswith("completion") else max_new_tokens,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        if mode.startswith("completion"):
            try:
                out_ids = model.generate(**gen_kwargs, stop_strings=["\n"], tokenizer=tok)
            except Exception:
                out_ids = model.generate(**gen_kwargs)
        else:
            out_ids = model.generate(**gen_kwargs)
        gen_only = out_ids[:, prompt_len:]
        texts = tok.batch_decode(gen_only, skip_special_tokens=True)

        added = 0
        for raw_txt in texts:
            total_samples += 1
            expr = normalize_expr(raw_txt)
            ok, reason = is_valid_dsl_expr(expr)
            if not ok:
                fail_reasons[reason] = fail_reasons.get(reason, 0) + 1
                if len(fail_samples) < 12:
                    fail_samples.append({"raw": raw_txt[:300], "reason": reason})
                continue
            syntax_valid_total += 1
            h = canonical_hash(expr)
            if h in FEWSHOT_HASHES:
                fewshot_copies += 1
                continue
            if h in seen:
                dup_count += 1
                continue
            seen.add(h)
            accepted.append({
                "id": f"{pool_name}_{len(accepted) + 1:03d}",
                "name": f"sig_{len(accepted) + 1:03d}",
                "family": role,
                "hypothesis": "",
                "expression": expr,
            })
            added += 1
            if len(accepted) >= target_valid:
                break

        print(
            f"[{pool_name}] round {rnd:2d}: +{added:2d} unique valid (total {len(accepted)}/{target_valid}), "
            f"syntax={syntax_valid_total}/{total_samples} ({100*syntax_valid_total/max(1,total_samples):.1f}%), "
            f"dups={dup_count}, fs_copy={fewshot_copies} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    state = {
        "pool": pool_name,
        "family": family,
        "role": role,
        "mode": mode,
        "model": repo_id,
        "seed": seed,
        "temperature": temperature,
        "top_p": top_p,
        "total_trials": total_samples,
        "syntax_valid_total": syntax_valid_total,
        "syntax_valid_rate": round(syntax_valid_total / max(1, total_samples), 4),
        "fewshot_copies": fewshot_copies,
        "duplicates": dup_count,
        "elapsed_sec": round(time.time() - t0, 1),
        "top_fail_reasons": sorted(fail_reasons.items(), key=lambda kv: -kv[1])[:8],
        "fail_samples": fail_samples,
        "accepted": accepted,
    }
    out_path.write_text(json.dumps(state, indent=2) + "\n")
    print(f"[saved] {out_path} ({len(accepted)} unique valid signals in {state['elapsed_sec']}s)", flush=True)
    return state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models",
        nargs="+",
        default=[
            "qwen3_8b_base", "qwen3_8b_inst",
            "llama31_8b_base", "llama31_8b_inst",
            "gemma4_12b_base", "gemma4_12b_inst",
        ],  # inkling2_mini needs >40 GB here; it was run on Tinker instead (interp/tinker_exp1.py)
    )
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 202])
    ap.add_argument("--target", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--out-dir", default="out_exp1")
    ap.add_argument("--max-rounds", type=int, default=25)
    ap.add_argument("--modes", nargs="+", default=None, help="restrict to these modes (completion/chat)")
    args = ap.parse_args()

    hf_token = os.environ.get("HF_TOKEN")
    out_dir = Path(args.out_dir)

    for key in args.models:
        family, role, repo_id, modes = MODEL_REGISTRY[key]
        # Skip loading weights if all seed×mode outputs already exist
        needed_runs = []
        for mode in [m for m in modes if args.modes is None or m in args.modes]:
            for si, seed in enumerate(args.seeds, start=1):
                pool_name = f"{key}_{mode}_r{si}"
                p = out_dir / f"{pool_name}.json"
                if not p.exists() or len(json.loads(p.read_text()).get("accepted", [])) < args.target:
                    needed_runs.append((pool_name, mode, seed))
        if not needed_runs:
            print(f"[skip model] {key}: all runs already complete", flush=True)
            continue

        try:
            model, tok = load_model_and_tokenizer(repo_id, hf_token=hf_token)
        except Exception as e:  # one model failing (e.g. NVFP4 kernels) must not block the rest
            print(f"[FAILED LOAD] {key}: {type(e).__name__}: {str(e)[:300]}", flush=True)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"FAILED_{key}.txt").write_text(f"{type(e).__name__}: {e}\n")
            continue
        try:
            for pool_name, mode, seed in needed_runs:
                bs = min(args.batch_size, 16) if "12b" in key or "inkling" in key else args.batch_size
                try:
                    generate_arm(
                        model, tok, pool_name, repo_id, family, role, mode, seed,
                        target_valid=args.target, batch_size=bs, out_dir=out_dir, max_rounds=args.max_rounds,
                    )
                except Exception as e:
                    print(f"[FAILED ARM] {pool_name}: {type(e).__name__}: {str(e)[:300]}", flush=True)
                    (out_dir / f"FAILED_{pool_name}.txt").write_text(f"{type(e).__name__}: {e}\n")
        finally:
            del model
            del tok
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
