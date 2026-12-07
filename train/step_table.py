"""Print a markdown per-step table from data/part3/<run>/metrics.jsonl.

  python3 train/step_table.py pilot_a [pilot_b ...]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

for run in sys.argv[1:]:
    rows = [json.loads(l) for l in (ROOT / "data/part3" / run / "metrics.jsonl").read_text().splitlines() if l.strip()]
    print(f"\n**{run}**\n")
    print("| Step | Reward | Valid | Unique | Median IS Sharpe | Share IS Sharpe > 0 | Best IS Sharpe | Batch crowding (mean max abs r) |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['step']} | {r['reward_mean']:+.3f} | {r['valid_rate']:.2f} | {r['unique_rate']:.2f} | "
              f"{r['is_sharpe_median_valid']:+.2f} | {r['share_is_sharpe_pos']:.2f} | {r['is_sharpe_max']:+.2f} | "
              f"{r['mean_max_abs_corr_batch']:.2f} |")
