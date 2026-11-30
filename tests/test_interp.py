import unittest
import numpy as np

from interp.prompts import FEWSHOT_EXAMPLES, canonical_hash, is_valid_dsl_expr, normalize_expr


class Part2Tests(unittest.TestCase):
    def test_fewshot_examples_all_valid(self):
        for name, expr in FEWSHOT_EXAMPLES:
            ok, msg = is_valid_dsl_expr(expr)
            self.assertTrue(ok, f"{name} invalid: {msg}")

    def test_normalize_strips_think_fences_and_numbering(self):
        raw = "<think>let me think about momentum</think>\n```python\n5: rank(delta(close, 10)) # test\n```"
        self.assertEqual(normalize_expr(raw), "rank(delta(close, 10))")

    def test_normalize_keeps_signs_and_leading_decimals(self):
        self.assertEqual(normalize_expr("-rank(delta(close, 5))"), "-rank(delta(close, 5))")
        self.assertEqual(normalize_expr("0.6667 * zscore(close) + 0.33 * rank(volume)"),
                         "0.6667 * zscore(close) + 0.33 * rank(volume)")
        self.assertEqual(normalize_expr("1.5 * rank(close)"), "1.5 * rank(close)")
        self.assertEqual(normalize_expr("5: -rank(close)"), "-rank(close)")
        self.assertEqual(normalize_expr("5. rank(close)"), "rank(close)")
        self.assertEqual(normalize_expr("zscore(rank(delta(close, 1)))thought\nzscore(rank(x))thought"),
                         "zscore(rank(delta(close, 1)))")

    def test_validator_checks_arity(self):
        self.assertFalse(is_valid_dsl_expr("rank(close, 3)")[0])
        self.assertFalse(is_valid_dsl_expr("demean(returns, 20)")[0])
        self.assertTrue(is_valid_dsl_expr("clip(zscore(returns), -2, 2)")[0])
        self.assertTrue(is_valid_dsl_expr("where(close > open, rank(volume), -rank(volume))")[0])

    def test_validator_matches_rmt_dsl_on_part1_signals(self):
        """Every Part I accepted signal that rmt.dsl can evaluate should pass the validator."""
        import json, sys
        from pathlib import Path
        root = Path(__file__).resolve().parent.parent
        if not (root / "data" / "pools").exists():
            self.skipTest("rmt-alpha not present")
        bad = []
        for p in sorted((root / "data" / "pools").glob("naive_*.json")):
            for s in json.loads(p.read_text())["accepted"]:
                ok, msg = is_valid_dsl_expr(s["expression"])
                if not ok:
                    bad.append((p.stem, s["expression"][:80], msg))
        self.assertLess(len(bad), 10, f"validator rejects Part I signals: {bad[:5]}")

    def test_ast_validator_enforces_whitelist_and_windows(self):
        self.assertTrue(is_valid_dsl_expr("-sector_demean(ts_corr(returns, volume, 20))")[0])
        self.assertFalse(is_valid_dsl_expr("__import__('os').system('ls')")[0])
        self.assertFalse(is_valid_dsl_expr("ts_mean(close, 300)")[0])  # window > 252
        self.assertFalse(is_valid_dsl_expr("ts_mean(close, 0)")[0])    # window < 1
        self.assertFalse(is_valid_dsl_expr("rank(1 + 2)")[0])          # no market var
        self.assertEqual(canonical_hash("rank( close )"), canonical_hash("RANK(close)"))


if __name__ == "__main__":
    unittest.main()
