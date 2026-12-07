"""Experiment 1 on Tinker: Inkling 2 Mini, same protocol as gpu_exp1.py.

Inkling 2 Mini didn't fit on the 40 GB A100 (see data/part2/exp1/FAILED_inkling2_mini*.txt), so this
runs its two arms on Thinking Machines' Tinker service instead (free tier, no local GPU):

  completion: the 4-example few-shot prompt as raw text, no chat template (same as the other models)
  chat:       CHAT_SYSTEM / CHAT_USER through Inkling's own renderer (tml_v0) at thinking effort 0.0,
              the closest counterpart of enable_thinking=False used for Qwen 3 and Gemma 4. Effort 0.0
              does not switch reasoning off: in a check, Inkling reasoned ~900-1,600 tokens before every
              answer, so chat samples get a 4,096-token budget and only the final answer is parsed. This
              is a difference from the other chat arms, which produced no reasoning.

Each sample is its own request with its own seed (seed * 100000 + sample index): Tinker gives every
sample in a seeded num_samples>1 request the same output.

Everything else matches gpu_exp1.generate_arm: temperature 0.85, top_p 0.95, batches of 16 (the
size gpu_exp1 used for Inkling), up to 25 rounds, 100 unique valid formulas per pool, few-shot copies
and duplicates rejected, same normalize_expr / is_valid_dsl_expr. Pools are written in the same JSON
format to data/part2/exp1/, so interp/analyze.py backtests them unchanged.

Inkling 2 Mini has no public base checkpoint, so there is no base arm or flip control for it.

Run from the repo root with an environment that has `tinker` and `tinker-cookbook`, e.g.:
  pip install tinker tinker-cookbook   # separate env is fine; only interp/prompts.py is imported
  python -m interp.tinker_exp1   # needs TINKER_API_KEY or `tinker auth login`
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import tinker
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from interp.prompts import (
    CHAT_SYSTEM,
    CHAT_USER,
    FEWSHOT_COMPLETION_PROMPT,
    FEWSHOT_EXAMPLES,
    FEWSHOT_EXAMPLES_FLIP,
    canonical_hash,
    is_valid_dsl_expr,
    normalize_expr,
)

FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
HF_REPO = "thinkingmachines/Inkling-2-Mini"
SEEDS = [101, 202, 303, 404, 505, 606, 707, 808]  # r1..r8, as in the GPU runs
FEWSHOT_HASHES = {canonical_hash(expr) for _, expr in FEWSHOT_EXAMPLES + FEWSHOT_EXAMPLES_FLIP}


def _thinking_parts(message) -> int:
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, list):
        return sum(1 for part in content if isinstance(part, dict) and part.get("type") == "thinking")
    return 0


def generate_arm(
    sampling_client,
    tokenizer,
    renderer,
    pool_name: str,
    mode: str,
    seed: int,
    model_id: str,
    effort: float,
    target_valid: int = 100,
    batch_size: int = 16,
    max_rounds: int = 25,
    temperature: float = 0.85,
    top_p: float = 0.95,
    completion_max_tokens: int = 72,
    chat_max_tokens: int = 4096,
    out_dir: Path = Path("data/part2/exp1"),
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{pool_name}.json"
    if out_path.exists():
        existing = json.loads(out_path.read_text())
        if len(existing.get("accepted", [])) >= target_valid:
            print(f"[skip] {pool_name} already has {len(existing['accepted'])} signals", flush=True)
            return existing

    if mode == "completion":
        prompt = tinker.ModelInput.from_ints(tokenizer.encode(FEWSHOT_COMPLETION_PROMPT))
        stop = ["\n"]
        max_tokens = completion_max_tokens
    elif mode == "chat":
        messages = [
            renderers.Message(role="system", content=CHAT_SYSTEM),
            renderers.Message(role="user", content=CHAT_USER),
        ]
        prompt = renderer.build_generation_prompt(messages, effort=effort)
        stop = renderer.get_stop_sequences()
        max_tokens = chat_max_tokens
    else:
        raise ValueError(f"unknown mode {mode}")

    accepted = []
    seen = set(FEWSHOT_HASHES)
    total_samples = syntax_valid_total = fewshot_copies = dup_count = 0
    truncated = thinking_samples = gen_tokens = 0
    fail_reasons: dict[str, int] = {}
    fail_samples = []
    t0 = time.time()

    for rnd in range(1, max_rounds + 1):
        if len(accepted) >= target_valid:
            break
        cur_bs = min(batch_size, max(8, (target_valid - len(accepted)) * 2))
        # One request per sample, each with its own seed. A seed on a num_samples>1 request makes every
        # sample in it identical (checked: 1 distinct of 8), which would fake collapse.
        futures = [
            sampling_client.sample(
                prompt=prompt,
                num_samples=1,
                sampling_params=tinker.SamplingParams(
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stop=stop,
                    seed=seed * 100_000 + total_samples + i,
                ),
            )
            for i in range(cur_bs)
        ]
        sequences = [f.result().sequences[0] for f in futures]

        added = 0
        for seq in sequences:
            total_samples += 1
            gen_tokens += len(seq.tokens)
            if seq.stop_reason != "stop":
                truncated += 1
            if mode == "chat":
                message, _ = renderer.parse_response(seq.tokens)
                thinking_samples += int(_thinking_parts(message) > 0)
                raw_txt = renderers.get_text_content(message)
            else:
                raw_txt = tokenizer.decode(seq.tokens)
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
                "family": "instruct",
                "hypothesis": "",
                "expression": expr,
            })
            added += 1
            if len(accepted) >= target_valid:
                break

        print(
            f"[{pool_name}] round {rnd:2d}: +{added:2d} unique valid (total {len(accepted)}/{target_valid}), "
            f"syntax={syntax_valid_total}/{total_samples} ({100 * syntax_valid_total / max(1, total_samples):.1f}%), "
            f"dups={dup_count}, fs_copy={fewshot_copies}, truncated={truncated} ({time.time() - t0:.1f}s)",
            flush=True,
        )

    state = {
        "pool": pool_name,
        "family": "inkling2_mini",
        "role": "instruct",
        "mode": mode,
        "model": HF_REPO,
        "backend": "tinker",
        "tinker_model_id": model_id,
        "thinking_effort": effort if mode == "chat" else None,
        "max_tokens": max_tokens,
        "seed": seed,
        "temperature": temperature,
        "top_p": top_p,
        "total_trials": total_samples,
        "syntax_valid_total": syntax_valid_total,
        "syntax_valid_rate": round(syntax_valid_total / max(1, total_samples), 4),
        "fewshot_copies": fewshot_copies,
        "duplicates": dup_count,
        "truncated": truncated,
        "samples_with_thinking": thinking_samples,
        "mean_generated_tokens": round(gen_tokens / max(1, total_samples), 1),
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
    ap.add_argument("--model", default=FREE_MODEL)
    ap.add_argument("--modes", nargs="+", default=["completion", "chat"])
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--target", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-rounds", type=int, default=25)
    ap.add_argument("--effort", type=float, default=0.0)
    ap.add_argument("--chat-max-tokens", type=int, default=4096)
    ap.add_argument("--workers", type=int, default=4, help="pools generated in parallel")
    ap.add_argument("--out-dir", default="data/part2/exp1")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    runs = [(mode, seed) for mode in args.modes for seed in args.seeds]

    with tinker.ServiceClient(display_name="rmt-exp1-inkling2-mini") as service_client:
        sampling_client = service_client.create_sampling_client(base_model=args.model).result()
        # Thinking Machines models don't serve a tokenizer through the sampling client; the cookbook's
        # tml-renderers adapter is the supported route. It has no BOS token, so the completion prompt is
        # encoded as raw text.
        tokenizer = get_tokenizer(HF_REPO)
        renderer = renderers.get_renderer("tml_v0", tokenizer, model_name=HF_REPO)

        def run(mode_seed):
            mode, seed = mode_seed
            r = SEEDS.index(seed) + 1 if seed in SEEDS else seed
            pool_name = f"inkling2_mini_{mode}_r{r}"
            try:
                return generate_arm(
                    sampling_client, tokenizer, renderer, pool_name, mode, seed, args.model, args.effort,
                    target_valid=args.target, batch_size=args.batch_size, max_rounds=args.max_rounds,
                    chat_max_tokens=args.chat_max_tokens, out_dir=out_dir,
                )
            except Exception as e:
                print(f"[FAILED ARM] {pool_name}: {type(e).__name__}: {str(e)[:300]}", flush=True)
                (out_dir / f"FAILED_{pool_name}_tinker.txt").write_text(f"{type(e).__name__}: {e}\n")
                return None

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(run, runs))


if __name__ == "__main__":
    main()
