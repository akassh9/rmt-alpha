"""RL pilot: teach Inkling 2 Mini (Tinker free tier) to write formulas that score well IN-SAMPLE.

Plain-language picture of one training step:
  1. Ask the current model for `batch` formulas from the same completion prompt used in Experiment 1.
  2. Backtest each one on 2021-24 only (train/scorer.py cuts the price panel at 2024-12-31) and give it
     a score ("reward"): its in-sample gross Sharpe, clipped to [-1.5, 1.5]; -1.5 for broken formulas
     and for verbatim copies of the prompt's 4 examples (those are rejected from pools at eval time too).
  3. "Advantage" = reward minus the batch average. Formulas better than average get their tokens made
     more likely, worse ones less likely (importance-sampling policy gradient, Tinker's built-in loss).
  4. One optimizer step on a small LoRA adapter; repeat.
All samples come from one fixed prompt, so the whole batch is a single "group" and the baseline is the
batch mean (the GRPO-style group mean with group size = batch).

Sampling for training uses temperature 1.0 / top_p 1.0 so the sampler's token log-probs are the
policy's own (the loss compares them with the trainer's). Evaluation (train/rl_eval.py) samples at
Experiment 1's 0.85 / 0.95.

Run (resumable: re-running the same --run picks up from the last saved state):
  ~/.local/bin/uv run --project ~/tinker-first-session --with scipy --with yfinance \
      python train/rl_pilot.py --run pilot_a --steps 30
Outputs in data/part3/<run>/: config.json, metrics.jsonl (one line per step), samples.jsonl (every
formula with its reward), checkpoints.jsonl (tinker:// paths).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import tinker
import torch
from tinker import types
from tinker.types.tensor_data import TensorData
from tinker_cookbook.hyperparam_utils import get_lr
from tinker_cookbook.tokenizer_utils import get_tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))

from interp.prompts import (  # noqa: E402
    FEWSHOT_COMPLETION_PROMPT,
    FEWSHOT_EXAMPLES,
    FEWSHOT_EXAMPLES_FLIP,
    canonical_hash,
    normalize_expr,
)
from scorer import INVALID, ISScorer  # noqa: E402

FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
HF_REPO = "thinkingmachines/Inkling-2-Mini"
FEWSHOT_HASHES = {canonical_hash(e) for _, e in FEWSHOT_EXAMPLES + FEWSHOT_EXAMPLES_FLIP}
CKPT_TTL = 30 * 24 * 3600


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", default=FREE_MODEL)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64, help="formulas sampled per step")
    ap.add_argument("--per-request", type=int, default=16, help="num_samples per sampling request (unseeded)")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lr-mult", type=float, default=0.2, help="RL LR = lr_mult * get_lr(model) (docs: 0.1-0.4x)")
    ap.add_argument("--crowd-lam", type=float, default=0.0, help="penalty weight on max |r| to batch-mates above 0.7")
    ap.add_argument("--max-tokens", type=int, default=72)
    ap.add_argument("--save-every", type=int, default=10)
    args = ap.parse_args()

    out = ROOT / "data" / "part3" / args.run
    out.mkdir(parents=True, exist_ok=True)
    metrics_path, samples_path, ckpt_path = out / "metrics.jsonl", out / "samples.jsonl", out / "checkpoints.jsonl"

    lr = args.lr_mult * get_lr(HF_REPO)
    config = {**vars(args), "lr": lr, "reward": "clip(IS gross Sharpe, -1.5, 1.5); -1.5 invalid/degenerate/few-shot copy",
              "loss_fn": "importance_sampling", "temperature": 1.0, "top_p": 1.0}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    scorer = ISScorer()
    tokenizer = get_tokenizer(HF_REPO)
    prompt_tokens = tokenizer.encode(FEWSHOT_COMPLETION_PROMPT)
    prompt = types.ModelInput.from_ints(prompt_tokens)
    sp = tinker.SamplingParams(max_tokens=args.max_tokens, temperature=1.0, top_p=1.0, stop=["\n"])
    adam = types.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8)

    states = [c for c in read_jsonl(ckpt_path) if c.get("kind") == "state"]
    with tinker.ServiceClient(display_name=f"rmt-rl-{args.run}") as svc:
        if states:
            last = states[-1]
            tc = svc.create_training_client_from_state_with_optimizer(last["path"]).result()
            start = last["step"]
            print(f"[resume] from {last['path']} at step {start}", flush=True)
        else:
            tc = svc.create_lora_training_client(base_model=args.model, rank=args.rank).result()
            start = 0
        print(f"[config] lr={lr:.2e} rank={args.rank} batch={args.batch} crowd_lam={args.crowd_lam}", flush=True)

        for step in range(start, args.steps):
            t0 = time.time()
            sc = tc.save_weights_and_get_sampling_client().result()
            n_req = args.batch // args.per_request
            futs = [sc.sample(prompt=prompt, num_samples=args.per_request, sampling_params=sp) for _ in range(n_req)]
            seqs = [s for f in futs for s in f.result().sequences]
            t_sample = time.time() - t0

            exprs, kinds = [], []
            for s in seqs:
                e = normalize_expr(tokenizer.decode(s.tokens))
                exprs.append(e)
                if s.stop_reason != "stop":
                    kinds.append("truncated")
                elif canonical_hash(e) in FEWSHOT_HASHES:
                    kinds.append("fewshot_copy")
                else:
                    kinds.append("candidate")
            cand = [i for i, k in enumerate(kinds) if k == "candidate"]
            scored = scorer.score_batch([exprs[i] for i in cand], crowd_lam=args.crowd_lam)
            res = [None] * len(seqs)
            for i, r in zip(cand, scored):
                res[i] = r
            for i, k in enumerate(kinds):
                if k == "fewshot_copy":
                    res[i] = {"reward": INVALID, "status": "fewshot_copy"}
                elif k == "truncated":
                    res[i] = {"reward": INVALID, "status": "truncated"}

            # Truncated samples are dropped from the update (they'd teach stopping mid-formula).
            train_idx = [i for i, k in enumerate(kinds) if k != "truncated"]
            rewards = np.array([res[i]["reward"] for i in train_idx])
            adv = rewards - rewards.mean()
            datums = []
            ob_len = prompt.length - 1
            for i, a in zip(train_idx, adv):
                if abs(a) < 1e-9:
                    continue
                toks, lps = seqs[i].tokens, seqs[i].logprobs
                mi = prompt.append(types.EncodedTextChunk(tokens=toks[:-1]))
                datums.append(types.Datum(model_input=mi, loss_fn_inputs={
                    "target_tokens": TensorData.from_torch(torch.tensor([0] * ob_len + list(toks))),
                    "logprobs": TensorData.from_torch(torch.tensor([0.0] * ob_len + list(lps))),
                    "advantages": TensorData.from_torch(torch.tensor([0.0] * ob_len + [float(a)] * len(toks))),
                }))
            fb_metrics = {}
            if datums:
                fb = tc.forward_backward(datums, loss_fn="importance_sampling")
                opt = tc.optim_step(adam)
                fb_metrics = fb.result().metrics or {}
                opt.result()

            ok = [r for r in res if r["status"] == "ok"]
            ok_hashes = {canonical_hash(exprs[i]) for i, r in enumerate(res) if r["status"] == "ok"}
            sh = np.array([r["is_sharpe_gross"] for r in ok]) if ok else np.array([np.nan])
            row = {
                "step": step,
                "reward_mean": round(float(np.mean([r["reward"] for r in res])), 4),
                "valid_rate": round(len(ok) / len(res), 4),
                "unique_rate": round(len(ok_hashes) / max(1, len(ok)), 4),
                "fewshot_copy_rate": round(kinds.count("fewshot_copy") / len(res), 4),
                "truncated_rate": round(kinds.count("truncated") / len(res), 4),
                "is_sharpe_mean_valid": round(float(np.mean(sh)), 4),
                "is_sharpe_median_valid": round(float(np.median(sh)), 4),
                "share_is_sharpe_pos": round(float(np.mean(sh > 0)), 4),
                "is_sharpe_max": round(float(np.max(sh)), 4),
                "mean_max_abs_corr_batch": round(float(np.mean([r.get("max_abs_corr_batch", np.nan) for r in ok])), 4) if len(ok) > 1 else None,
                "mean_tokens": round(float(np.mean([len(s.tokens) for s in seqs])), 1),
                "n_datums": len(datums),
                "fb_metrics": {k: round(float(v), 5) for k, v in fb_metrics.items()},
                "sec_sample": round(t_sample, 1),
                "sec_total": round(time.time() - t0, 1),
            }
            append_jsonl(metrics_path, row)
            for i, r in enumerate(res):
                append_jsonl(samples_path, {"step": step, "expr": exprs[i], **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}})
            top = sorted(((r.get("is_sharpe_gross", -9), exprs[i]) for i, r in enumerate(res)), reverse=True)[0]
            print(f"[step {step:3d}] reward {row['reward_mean']:+.3f} valid {row['valid_rate']:.2f} unique {row['unique_rate']:.2f} "
                  f"IS-Sharpe med {row['is_sharpe_median_valid']:+.2f} pos {row['share_is_sharpe_pos']:.2f} "
                  f"crowd {row['mean_max_abs_corr_batch']} copy {row['fewshot_copy_rate']:.2f} ({row['sec_total']}s) best {top[0]:+.2f} {top[1][:90]}",
                  flush=True)

            done = step + 1
            if done % args.save_every == 0 or done == args.steps:
                st = tc.save_state(name=f"{args.run}-s{done:03d}", ttl_seconds=CKPT_TTL).result()
                sw = tc.save_weights_for_sampler(name=f"{args.run}-s{done:03d}-sampler", ttl_seconds=CKPT_TTL).result()
                append_jsonl(ckpt_path, {"kind": "state", "step": done, "path": st.path})
                append_jsonl(ckpt_path, {"kind": "sampler", "step": done, "path": sw.path})
                print(f"[ckpt] step {done}: state {st.path} sampler {sw.path}", flush=True)


if __name__ == "__main__":
    main()
