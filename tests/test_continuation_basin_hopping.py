import unittest

import numpy as np

from ldpc_protograph.ldpc_de_bsc._optimization import minimize
from ldpc_protograph.ldpc_de_bsc.density_evolution import GallagerB
from ldpc_protograph.ldpc_de_bsc.gallager_b.optimize_continuation_basin_hopping import (
    optimize_protograph,
)


class ContinuationBasinHoppingTest(unittest.TestCase):
    def test_continuation_basin_hopping_advances_tau_and_tracks_best_binary(self):
        initial = np.random.default_rng(7).random((4, 8))
        result = optimize_protograph(
            initial,
            tau_init=0.01,
            tau_step=0.005,
            tau_max=0.1,
            ber_threshold=1e-2,
            iterations=4,
            rounds=6,
            chains=2,
            workers=1,
            adam_steps=5,
            learning_rate=0.05,
            start_flips=4,
            end_flips=1,
            seed=7,
        )

        best = result.best
        self.assertGreaterEqual(result.best_tau, result.initial_tau)
        self.assertGreaterEqual(result.start_tau, result.initial_tau)
        np.testing.assert_array_equal(best.binary, best.weights >= 0.5)
        self.assertTrue(((best.binary == 0) | (best.binary == 1)).all())
        self.assertAlmostEqual(
            best.binary_ber,
            GallagerB(best.binary, result.best_tau, 4).de()[-1].item(),
        )
        self.assertAlmostEqual(
            best.relaxed_ber,
            GallagerB(best.weights, result.best_tau, 4).de()[-1].item(),
        )
        self.assertEqual(result.best_passed, best.relaxed_ber <= 1e-2)
        for chain in result.chains:
            self.assertEqual(len(chain.current_ber_history), len(chain.tau_history))
            self.assertEqual(len(chain.best_ber_history), len(chain.best_tau_history))
            self.assertGreaterEqual(chain.final_tau, result.start_tau)

    def test_spawn_multiprocessing_matches_seed_reproducibly(self):
        initial = np.random.default_rng(11).random((4, 8))
        opts = dict(
            tau_init=0.01,
            tau_step=0.005,
            tau_max=0.1,
            ber_threshold=1e-2,
            iterations=3,
            rounds=4,
            chains=2,
            adam_steps=3,
            learning_rate=0.05,
            start_flips=4,
            end_flips=1,
            seed=21,
        )
        r_single = optimize_protograph(initial, workers=1, **opts)
        r_multi = optimize_protograph(initial, workers=2, **opts)

        self.assertEqual(r_single.best_tau, r_multi.best_tau)
        self.assertEqual(r_single.best.binary_ber, r_multi.best.binary_ber)
        np.testing.assert_array_equal(r_single.best.binary, r_multi.best.binary)

    def test_logit_parameterization_and_zero_adam_steps(self):
        initial = np.random.default_rng(5).random((3, 6))
        r_logit = optimize_protograph(
            initial,
            tau_init=0.01,
            tau_step=0.005,
            tau_max=0.1,
            ber_threshold=1e-2,
            iterations=3,
            rounds=4,
            chains=2,
            adam_steps=3,
            learning_rate=0.05,
            start_flips=3,
            end_flips=1,
            parameterization="logit",
            seed=5,
        )
        self.assertTrue(((r_logit.best.weights >= 0) & (r_logit.best.weights <= 1)).all())

        r_anneal = optimize_protograph(
            initial,
            tau_init=0.01,
            tau_step=0.005,
            tau_max=0.1,
            ber_threshold=1e-2,
            iterations=3,
            rounds=4,
            chains=2,
            adam_steps=0,
            start_flips=3,
            end_flips=1,
            seed=5,
        )
        self.assertAlmostEqual(
            r_anneal.best.binary_ber,
            GallagerB(r_anneal.best.binary, r_anneal.best_tau, 3).de()[-1].item(),
        )

    def test_reaches_zero_ber_at_tau_max_cleanly(self):
        result = optimize_protograph(
            [[0.9]],
            tau_init=0.01,
            tau_step=0.01,
            tau_max=0.02,
            ber_threshold=2e-2,
            iterations=2,
            rounds=3,
            chains=2,
            adam_steps=2,
            start_flips=1,
            end_flips=1,
            seed=3,
        )
        self.assertAlmostEqual(result.best_tau, 0.02)
        self.assertAlmostEqual(
            result.best.relaxed_ber,
            GallagerB(result.best.weights, 0.02, 2).de()[-1].item(),
        )
        self.assertTrue(result.best_passed)

        bounded = optimize_protograph(
            [[0.9, 0.9, 0.9, 0.9]],
            tau_init=0.01,
            tau_step=0.01,
            tau_max=0.02,
            ber_threshold=1e-1,
            iterations=2,
            rounds=3,
            chains=2,
            adam_steps=2,
            start_flips=2,
            end_flips=1,
            seed=3,
        )
        self.assertAlmostEqual(bounded.best_tau, 0.02)
        self.assertTrue(bounded.best_passed)

    def test_minimize_stops_before_subnormal_log_gradient_overflow(self):
        initial = np.random.default_rng(40).random((10, 20))
        local = minimize(
            initial,
            decoder=GallagerB,
            tau=0.02,
            iterations=10,
            adam_steps=30,
            learning_rate=0.03,
        )
        self.assertLessEqual(local.best.relaxed_ber, 1e-300)

    def test_invalid_arguments_raise_value_error(self):
        with self.assertRaises(ValueError):
            optimize_protograph([[0.5]], tau_init=0.0, iterations=1, rounds=1)
        with self.assertRaises(ValueError):
            optimize_protograph([[0.5]], tau_init=0.05, tau_max=0.02, iterations=1, rounds=1)
        with self.assertRaises(ValueError):
            optimize_protograph([[0.5]], tau_init=0.02, tau_step=0.0, iterations=1, rounds=1)
        with self.assertRaises(ValueError):
            optimize_protograph([[0.5]], tau_init=0.02, ber_threshold=1.0, iterations=1, rounds=1)
        with self.assertRaises(ValueError):
            optimize_protograph([[0.5]], rounds=0, iterations=1)
        with self.assertRaises(ValueError):
            optimize_protograph([[0.5]], start_flips=1, end_flips=2, iterations=1, rounds=1)
        with self.assertRaises(ValueError):
            optimize_protograph(
                [[0.5]], start_temperature=0.1, end_temperature=1.0, iterations=1, rounds=1
            )
        with self.assertRaises(ValueError):
            optimize_protograph([[0.5]], parameterization="bad", iterations=1, rounds=1)
