"""Sample Experiment-1-style pools from a trained RL checkpoint (completion mode).

Same generator as the untrained baseline (interp.tinker_exp1.generate_arm, imported read-only):
temperature 0.85, top_p 0.95, one request per sample with its own seed, batches of 16, up to 25
rounds, 100 unique valid formulas per pool, few-shot copies and duplicates rejected. Seeds 101, 202,
303, 404 -> r1..r4, the same seeds as the untrained pools' r1..r4.

  ~/.local/bin/uv run --project ~/tinker-first-session python train/rl_eval.py --run pilot_a [--step 30]
Writes data/part3/pools/<run>_s<step>/inkling2_mini_rl_<run>_s<step>_completion_r<k>.json
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import tinker
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from interp.tinker_exp1 import HF_REPO, SEEDS, generate_arm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", type=int, default=None, help="checkpoint step (default: last sampler checkpoint)")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS[:4])
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    ckpts = [json.loads(l) for l in (ROOT / "data/part3" / args.run / "checkpoints.jsonl").read_text().splitlines() if l.strip()]
    samplers = [c for c in ckpts if c["kind"] == "sampler" and (args.step is None or c["step"] == args.step)]
    if not samplers:
        raise SystemExit(f"no sampler checkpoint for run {args.run} step {args.step}")
    ck = samplers[-1]
    tag = f"{args.run}_s{ck['step']:03d}"
    out_dir = ROOT / "data/part3/pools" / tag
    print(f"[eval] {tag}: {ck['path']}", flush=True)

    with tinker.ServiceClient(display_name=f"rmt-rl-eval-{tag}") as svc:
        sc = svc.create_sampling_client(model_path=ck["path"]).result()
        tok = get_tokenizer(HF_REPO)
        rend = renderers.get_renderer("tml_v0", tok, model_name=HF_REPO)

        def run(seed):
            r = SEEDS.index(seed) + 1
            pool = f"inkling2_mini_rl_{tag}_completion_r{r}"
            try:
                return generate_arm(sc, tok, rend, pool, "completion", seed, ck["path"], 0.0, out_dir=out_dir)
            except Exception as e:  # noqa: BLE001
                print(f"[FAILED] {pool}: {type(e).__name__}: {str(e)[:300]}", flush=True)

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            list(ex.map(run, args.seeds))


if __name__ == "__main__":
    main()
