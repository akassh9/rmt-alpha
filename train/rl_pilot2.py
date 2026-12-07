"""RL pilot 2: novelty-archive reward on a 2021-23 train window, independent seeded runs.

Same loop as train/rl_pilot.py (64 completions per step from the Experiment 1 prompt, batch-mean
baseline, importance_sampling loss, LoRA rank 32, lr = 0.2 x get_lr), with these changes:
  - Reward window 2021-23 only (train/scorer2.TrainScorer cuts the panel at 2023-12-31).
  - Reward = novelty vs a running archive of earlier high-reward formulas, shared within the batch
    (train/scorer2.score_batch, NoveltyArchive). -1.5 for invalid / degenerate / prompt-example copies /
    truncated, as before.
  - Independent runs: --seed sets the LoRA initialisation seed and every sample's sampling seed
    (one request per sample, seed = seed*10^7 + step*1000 + i; a seeded multi-sample request would
    return identical samples).
  - A state + sampler checkpoint every --save-every steps, for checkpoint selection on 2024
    (train/rl2_select.py). Nothing here touches 2024 or later.

  ~/.local/bin/uv run --project ~/tinker-first-session --with scipy --with yfinance \
      python train/rl_pilot2.py --run pilot2_s1 --seed 1 --steps 30
Resumable: re-running the same --run continues from the last saved state, with the archive rebuilt
from archive.jsonl as it stood at that step.
Outputs in data/part3/<run>/: config.json, metrics.jsonl, samples.jsonl, archive.jsonl, checkpoints.jsonl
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

from interp.prompts import FEWSHOT_COMPLETION_PROMPT, canonical_hash, normalize_expr  # noqa: E402
from rl_pilot import CKPT_TTL, FEWSHOT_HASHES, FREE_MODEL, HF_REPO, append_jsonl, read_jsonl  # noqa: E402
STATE_TTL = 2 * 24 * 3600  # optimizer states are only for resuming: expire after 2 days
from scorer2 import INVALID, NoveltyArchive, TrainScorer, score_batch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--model", default=FREE_MODEL)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lr-mult", type=float, default=0.2)
    ap.add_argument("--max-tokens", type=int, default=72)
    ap.add_argument("--save-every", type=int, default=5, help="sampler weights (1.5 GB) for 2024 checkpoint selection")
    ap.add_argument("--state-every", type=int, default=10, help="optimizer state (4.4 GB, for resuming); free tier caps storage at 100 GB")
    args = ap.parse_args()

    out = ROOT / "data" / "part3" / args.run
    out.mkdir(parents=True, exist_ok=True)
    metrics_path, samples_path = out / "metrics.jsonl", out / "samples.jsonl"
    ckpt_path, archive_path = out / "checkpoints.jsonl", out / "archive.jsonl"

    lr = args.lr_mult * get_lr(HF_REPO)
    config = {**vars(args), "lr": lr, "loss_fn": "importance_sampling", "temperature": 1.0, "top_p": 1.0,
              "reward": "clip(novelty Sharpe vs archive on 2021-23, shared within batch at |r|>=0.9, -1.5, 1.5); -1.5 invalid/degenerate/copy/truncated",
              "archive": {"add_threshold": NoveltyArchive.ADD_THRESHOLD, "add_per_step": NoveltyArchive.ADD_PER_STEP,
                          "cap": NoveltyArchive.CAP, "eviction": "oldest first"}}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    scorer = TrainScorer()
    tokenizer = get_tokenizer(HF_REPO)
    prompt = types.ModelInput.from_ints(tokenizer.encode(FEWSHOT_COMPLETION_PROMPT))
    adam = types.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8)

    states = [c for c in read_jsonl(ckpt_path) if c.get("kind") == "state"]
    start = states[-1]["step"] if states else 0
    archive = NoveltyArchive()
    for row in read_jsonl(archive_path):
        if row["added_step"] < start:
            archive.add(row["expr"], scorer.series(row["expr"])["g"])

    with tinker.ServiceClient(display_name=f"rmt-rl-{args.run}") as svc:
        if states:
            tc = svc.create_training_client_from_state_with_optimizer(states[-1]["path"]).result()
            print(f"[resume] from {states[-1]['path']} at step {start}, archive {len(archive.exprs)}", flush=True)
        else:
            tc = svc.create_lora_training_client(base_model=args.model, rank=args.rank, seed=args.seed).result()
        have_sampler = {c["step"] for c in read_jsonl(ckpt_path) if c.get("kind") == "sampler"}
        if start and start % args.save_every == 0 and start not in have_sampler:
            sw = tc.save_weights_for_sampler(name=f"{args.run}-s{start:03d}-sampler", ttl_seconds=CKPT_TTL).result()
            append_jsonl(ckpt_path, {"kind": "sampler", "step": start, "path": sw.path})
            print(f"[ckpt] {args.run} step {start} (on resume): {sw.path}", flush=True)
        print(f"[config] run={args.run} seed={args.seed} lr={lr:.2e} batch={args.batch}", flush=True)

        for step in range(start, args.steps):
            t0 = time.time()
            sc = tc.save_weights_and_get_sampling_client().result()
            futs = [sc.sample(prompt=prompt, num_samples=1, sampling_params=tinker.SamplingParams(
                        max_tokens=args.max_tokens, temperature=1.0, top_p=1.0, stop=["\n"],
                        seed=args.seed * 10_000_000 + step * 1000 + i))
                    for i in range(args.batch)]
            seqs = [f.result().sequences[0] for f in futs]
            t_sample = time.time() - t0

            exprs, kinds = [], []
            for s in seqs:
                e = normalize_expr(tokenizer.decode(s.tokens))
                exprs.append(e)
                kinds.append("truncated" if s.stop_reason != "stop" else
                             "fewshot_copy" if canonical_hash(e) in FEWSHOT_HASHES else "candidate")
            cand = [i for i, k in enumerate(kinds) if k == "candidate"]
            scored = score_batch(scorer, archive, [exprs[i] for i in cand])
            res = [{"reward": INVALID, "status": k} for k in kinds]
            for i, r in zip(cand, scored):
                res[i] = r

            train_idx = [i for i, k in enumerate(kinds) if k != "truncated"]
            rewards = np.array([res[i]["reward"] for i in train_idx])
            adv = rewards - rewards.mean()
            datums = []
            ob_len = prompt.length - 1
            for i, a in zip(train_idx, adv):
                if abs(a) < 1e-9:
                    continue
                toks, lps = seqs[i].tokens, seqs[i].logprobs
                datums.append(types.Datum(model_input=prompt.append(types.EncodedTextChunk(tokens=toks[:-1])), loss_fn_inputs={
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

            ok_idx = [i for i, r in enumerate(res) if r["status"] == "ok"]
            added = archive.update([(exprs[i], res[i]["g"]) for i in ok_idx])
            for a in added:
                append_jsonl(archive_path, {"added_step": step, **a})

            ok = [res[i] for i in ok_idx]
            sh = np.array([r["sharpe"] for r in ok]) if ok else np.array([np.nan])
            nv = np.array([r["novelty"] for r in ok]) if ok else np.array([np.nan])
            row = {
                "step": step,
                "reward_mean": round(float(np.mean([r["reward"] for r in res])), 4),
                "valid_rate": round(len(ok) / len(res), 4),
                "unique_rate": round(len({canonical_hash(exprs[i]) for i in ok_idx}) / max(1, len(ok)), 4),
                "fewshot_copy_rate": round(kinds.count("fewshot_copy") / len(res), 4),
                "truncated_rate": round(kinds.count("truncated") / len(res), 4),
                "train_sharpe_median": round(float(np.median(sh)), 4),
                "train_sharpe_max": round(float(np.max(sh)), 4),
                "share_train_sharpe_pos": round(float(np.mean(sh > 0)), 4),
                "novelty_median": round(float(np.median(nv)), 4),
                "novelty_max": round(float(np.max(nv)), 4),
                "mean_n_share": round(float(np.mean([r["n_share"] for r in ok])), 2) if ok else None,
                "mean_max_abs_corr_batch": round(float(np.mean([r["max_abs_corr_batch"] for r in ok])), 4) if ok else None,
                "archive_size": len(archive.exprs),
                "archive_added": len(added),
                "n_datums": len(datums),
                "fb_metrics": {k: round(float(v), 5) for k, v in fb_metrics.items()},
                "sec_sample": round(t_sample, 1),
                "sec_total": round(time.time() - t0, 1),
            }
            append_jsonl(metrics_path, row)
            for i, r in enumerate(res):
                append_jsonl(samples_path, {"step": step, "expr": exprs[i],
                                            **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "g"}})
            print(f"[{args.run} step {step:3d}] reward {row['reward_mean']:+.3f} valid {row['valid_rate']:.2f} uniq {row['unique_rate']:.2f} "
                  f"train-Sharpe med {row['train_sharpe_median']:+.2f} novelty med {row['novelty_median']:+.2f} max {row['novelty_max']:+.2f} "
                  f"share {row['mean_n_share']} crowd {row['mean_max_abs_corr_batch']} archive {row['archive_size']} (+{len(added)}) ({row['sec_total']}s)",
                  flush=True)

            done = step + 1
            if done % args.save_every == 0 or done == args.steps:
                sw = tc.save_weights_for_sampler(name=f"{args.run}-s{done:03d}-sampler", ttl_seconds=CKPT_TTL).result()
                append_jsonl(ckpt_path, {"kind": "sampler", "step": done, "path": sw.path})
                print(f"[ckpt] {args.run} step {done}: {sw.path}", flush=True)
            if done % args.state_every == 0 and done < args.steps:
                st = tc.save_state(name=f"{args.run}-s{done:03d}", ttl_seconds=STATE_TTL).result()
                append_jsonl(ckpt_path, {"kind": "state", "step": done, "path": st.path})
                print(f"[ckpt] {args.run} state step {done}: {st.path}", flush=True)


if __name__ == "__main__":
    main()
