import unittest
import numpy as np

from rmt.backtest import deflated_sharpe_ratio, evaluate_signal, signal_to_weights, smooth_weights
from rmt.dsl import evaluate, make_sector_demean
from rmt.random_dsl import sample_expression
from rmt.spectral import (
    block_bootstrap_rank_ci,
    correlation_spectrum,
    cross_pool_crowding,
    direction_hit_rate,
    empirical_noise_edge,
    marchenko_pastur_curve,
    matched_k_spectrum,
    noise_trimmed_pr,
    portfolio_strategies,
)


class RmtCoreTests(unittest.TestCase):
    def test_dsl_blocks_unsafe_syntax(self):
        env = {"close": np.ones((20, 10))}
        for bad in ("__import__('os').system('echo hi')", "(lambda x: x)(close)", "open_file('x')"):
            with self.assertRaises(ValueError):
                evaluate(bad, env)

    def test_dsl_causal_operators_and_sector_demean(self):
        rng = np.random.default_rng(0)
        close = 100.0 + np.cumsum(rng.normal(0, 1, size=(60, 40)), axis=0)
        vol = rng.uniform(1e5, 1e6, size=(60, 40))
        env = {"close": close, "volume": vol, "returns": np.diff(close, axis=0, prepend=close[:1]) / close}
        sectors = np.repeat(np.arange(4), 10)
        funcs = {"sector_demean": make_sector_demean(sectors)}
        sig = evaluate("sector_demean(rank(-ts_mean(returns, 5)) * log(volume))", env, funcs)
        self.assertEqual(sig.shape, (60, 40))
        for s in range(4):
            self.assertAlmostEqual(float(np.nanmean(sig[-1, sectors == s])), 0.0, places=6)

    def test_weights_and_smoothing_preserve_constraints_and_cut_turnover(self):
        rng = np.random.default_rng(1)
        sig = rng.normal(size=(80, 50))
        w = signal_to_weights(sig)
        self.assertTrue(np.allclose(w.sum(axis=1), 0.0, atol=1e-10))
        self.assertTrue(np.allclose(np.abs(w).sum(axis=1), 1.0, atol=1e-10))

        w_sm = smooth_weights(w, alpha=0.2)
        self.assertTrue(np.allclose(w_sm.sum(axis=1), 0.0, atol=1e-10))
        self.assertTrue(np.allclose(np.abs(w_sm).sum(axis=1), 1.0, atol=1e-10))
        to_daily = float(np.mean(np.sum(np.abs(np.diff(w, axis=0)), axis=1)))
        to_sm = float(np.mean(np.sum(np.abs(np.diff(w_sm, axis=0)), axis=1)))
        self.assertLess(to_sm, to_daily * 0.55)

    def test_portfolio_strategies_never_falls_back_silently_when_all_is_negative(self):
        # Reproduce the Alpha101 daily-net bug: every signal has strictly negative IS net return
        rng = np.random.default_rng(11)
        T_is, T_ho, P = 300, 100, 12
        gross_is = rng.normal(0.0005, 0.005, size=(T_is, P))
        net_is = gross_is - 0.005  # guarantees every signal has negative IS net Sharpe
        gross_ho = rng.normal(0.0002, 0.005, size=(T_ho, P))
        net_ho = gross_ho - 0.005

        # Selecting on net must explicitly report ineligible instead of silently copying equal_weight
        res_net = portfolio_strategies(gross_is, net_is, gross_ho, net_ho, selection_basis="net")
        self.assertTrue(res_net["equal_weight"]["eligible"])
        self.assertFalse(res_net["positive_is"]["eligible"])
        self.assertEqual(res_net["positive_is"]["eligible_count"], 0)
        self.assertIsNone(res_net["positive_is"]["held_out_net"])
        self.assertIn("no eligible signals", res_net["positive_is"]["reason"])
        self.assertFalse(res_net["rmt_de_crowded"]["eligible"])

        # Selecting on gross finds eligible signals even when daily net is negative
        res_gross = portfolio_strategies(gross_is, net_is, gross_ho, net_ho, selection_basis="gross")
        self.assertTrue(res_gross["positive_is"]["eligible"])
        self.assertTrue(res_gross["rmt_de_crowded"]["eligible"])
        self.assertNotEqual(
            res_gross["equal_weight"]["held_out_net"]["sharpe"],
            res_gross["rmt_de_crowded"]["held_out_net"]["sharpe"],
        )

    def test_marchenko_pastur_and_empirical_shuffle_edge_and_bootstrap_ci(self):
        rng = np.random.default_rng(42)
        T, P = 600, 30
        noise = rng.standard_normal((T, P))
        spec_noise = correlation_spectrum(noise)
        shuf = empirical_noise_edge(noise, reps=60, quantile=0.95, seed=7)
        ci = block_bootstrap_rank_ci(noise, block_size=10, reps=60, seed=7)

        self.assertLessEqual(spec_noise["n_above_mp"], 2)
        self.assertGreater(shuf["edge_95"], spec_noise["lam_plus"] * 0.9)
        self.assertLess(ci["n_eff_pr_ci95"][0], ci["n_eff_pr_ci95"][1])
        self.assertLess(ci["n_eff_ent_ci95"][0], ci["n_eff_ent_ci95"][1])

        # Cloned factor collapses effective rank cleanly below noise
        f = rng.standard_normal((T, 1))
        cloned = f + 0.1 * rng.standard_normal((T, P))
        spec_cloned = correlation_spectrum(cloned)
        self.assertLess(spec_cloned["n_eff_pr"], 1.5)
        self.assertGreater(spec_cloned["eigvals"][0], shuf["edge_95"])

        xs, pdf = marchenko_pastur_curve(P / T)
        self.assertAlmostEqual(float(np.trapezoid(pdf, xs)), 1.0, delta=0.05)

    def test_random_dsl_grammar_produces_valid_evaluable_expressions(self):
        rng = np.random.default_rng(123)
        T, N = 120, 40
        close = 100.0 + np.cumsum(rng.normal(0, 1, size=(T, N)), axis=0)
        high = close + rng.uniform(0.2, 2.0, size=(T, N))
        low = np.maximum(1.0, close - rng.uniform(0.2, 2.0, size=(T, N)))
        opn = low + rng.uniform(0.0, 1.0, size=(T, N)) * (high - low)
        vol = rng.uniform(1e5, 1e6, size=(T, N))
        env = {
            "open": opn, "high": high, "low": low, "close": close, "volume": vol,
            "vwap": (high + low + close) / 3.0,
            "returns": np.diff(close, axis=0, prepend=close[:1]) / close,
            "adv20": vol * close,
        }
        funcs = {"sector_demean": make_sector_demean(np.repeat(np.arange(4), 10))}
        valid = 0
        for _ in range(25):
            expr = sample_expression(rng, max_depth=3)
            out = evaluate(expr, env, funcs)
            self.assertEqual(out.shape, (T, N))
            if np.isfinite(out[-1]).sum() >= 30:
                valid += 1
        self.assertGreaterEqual(valid, 15)

    def test_cross_pool_crowding_detects_identical_vs_orthogonal_subspaces(self):
        rng = np.random.default_rng(3)
        T = 800
        f = rng.standard_normal((T, 3))
        A = f @ rng.standard_normal((3, 20)) + 0.1 * rng.standard_normal((T, 20))
        B = f @ rng.standard_normal((3, 20)) + 0.1 * rng.standard_normal((T, 20))
        C = rng.standard_normal((T, 20))
        same = cross_pool_crowding(A, B, top_k=3)
        orth = cross_pool_crowding(A, C, top_k=3)
        self.assertGreater(same["subspace_overlap_top5"], 0.85)
        self.assertLess(orth["subspace_overlap_top5"], 0.15)

    def test_deflated_sharpe_penalizes_multiple_testing(self):
        rng = np.random.default_rng(9)
        r = rng.normal(0.0005, 0.01, size=500)
        dsr_1 = deflated_sharpe_ratio(r, n_trials=1)
        dsr_1000 = deflated_sharpe_ratio(r, n_trials=1000)
        self.assertGreater(dsr_1, dsr_1000)

    def test_aligned_book_correlation_handles_sign_flipped_copy(self):
        rng = np.random.default_rng(21)
        T, P = 400, 20
        # Pool A has positive mean on every column; Pool B is its exact sign-flipped copy
        A = rng.normal(0.002, 0.01, size=(T, P))
        B = -A
        signs_a = np.ones(P)
        signs_b = -np.ones(P)
        res = cross_pool_crowding(A, B, signs_a=signs_a, signs_b=signs_b)
        self.assertAlmostEqual(res["book_corr_raw"], -1.0, places=6)
        self.assertAlmostEqual(res["book_corr_aligned"], 1.0, places=6)

    def test_ew_is_aligned_still_subtracts_costs_for_flipped_signals(self):
        rng = np.random.default_rng(22)
        T_is, T_ho, P = 200, 100, 10
        gross_is = rng.normal(-0.002, 0.01, size=(T_is, P))  # all negative IS -> all flipped (-1)
        cost = 0.001
        net_is = gross_is - cost
        gross_ho = rng.normal(-0.002, 0.01, size=(T_ho, P))
        net_ho = gross_ho - cost
        res = portfolio_strategies(gross_is, net_is, gross_ho, net_ho, selection_basis="gross")
        ew = res["ew_is_aligned"]
        # Flipping negative gross makes gross positive, and net MUST remain strictly below gross
        self.assertGreater(ew["held_out_gross"]["ann_ret"], 0.0)
        self.assertLess(ew["held_out_net"]["ann_ret"], ew["held_out_gross"]["ann_ret"] - 0.1)

    def test_direction_hit_rate_ci_and_random_comparison(self):
        rng = np.random.default_rng(23)
        # 40/50 strongly positive columns -> hit rate 0.80, CI above 0.50, significant vs 50/100 random
        pos_mat = rng.normal(0.01, 0.01, size=(200, 40))
        neg_mat = rng.normal(-0.01, 0.01, size=(200, 10))
        mat = np.column_stack([pos_mat, neg_mat])
        ics = np.array([0.02] * 40 + [-0.01] * 10)
        hr = direction_hit_rate(mat, ic_means=ics, ref_hits=50, ref_n=100)
        self.assertEqual(hr["hits"], 40)
        self.assertEqual(hr["n"], 50)
        self.assertAlmostEqual(hr["rate"], 0.80)
        self.assertGreater(hr["ci95"][0], 0.65)
        self.assertLess(hr["ci95"][1], 0.92)
        self.assertLess(hr["p_vs_0_50"], 0.001)
        self.assertLess(hr["p_vs_random_dsl"], 0.001)
        self.assertAlmostEqual(hr["mean_signed_ic"], 0.014, places=5)

    def test_noise_trimmed_pr_and_matched_k_spectrum(self):
        # Two equal signal eigenvalues (10, 10) above edge=2.0 -> trimmed PR = 2.0
        ev = np.array([10.0, 10.0, 1.5, 1.0, 0.5])
        self.assertAlmostEqual(noise_trimmed_pr(ev, edge=2.0), 2.0, places=6)
        self.assertEqual(noise_trimmed_pr(np.array([1.2, 1.0, 0.8]), edge=2.0), 0.0)

        rng = np.random.default_rng(24)
        mat = rng.standard_normal((81, 60))
        mk = matched_k_spectrum(mat, k=20, reps=30, shuffle_reps=40, seed=5)
        self.assertEqual(mk["k"], 20)
        self.assertEqual(mk["T"], 81)
        self.assertAlmostEqual(mk["q"], 20 / 81, places=5)
        self.assertLess(mk["n_eff_pr"]["p05"], mk["n_eff_pr"]["mean"])
        self.assertLess(mk["n_eff_pr"]["mean"], mk["n_eff_pr"]["p95"])
        self.assertIn("n_eff_pr_trimmed", mk)
        self.assertIn("n_above_empirical", mk)
        self.assertGreater(mk["empirical_edge_95_mean"], 1.5)

    def test_textbook_loadings_and_minimal_prompt_schema(self):
        from rmt.experiment import _textbook_loadings
        from rmt.generate import MINIMAL_SYSTEM, MinimalSignalBatch

        rng = np.random.default_rng(25)
        f = rng.normal(0.0, 0.01, size=200)
        ev = {
            "gross_is": np.column_stack([f + 0.001 * rng.normal(size=200) for _ in range(5)]),
            "gross_ho": np.column_stack([f[:100] + 0.001 * rng.normal(size=100) for _ in range(5)]),
            "gross_pc": np.column_stack([f[:50] + 0.001 * rng.normal(size=50) for _ in range(5)]),
        }
        bench = {"mom_60d": {"is": f, "held_out": f[:100], "post_cutoff": f[:50]}}
        ld = _textbook_loadings(ev, bench)
        self.assertGreater(ld["held_out"]["raw"]["mom_60d"], 0.99)
        self.assertIsNone(ld["is"]["aligned"])
        self.assertNotIn("momentum", MINIMAL_SYSTEM.lower())
        self.assertNotIn("reversal", MINIMAL_SYSTEM.lower())
        batch = MinimalSignalBatch.model_validate({"signals": [{"name": "s1", "hypothesis": "h", "expression": "rank(returns)"}]})
        self.assertEqual(len(batch.signals), 1)


if __name__ == "__main__":
    unittest.main()
