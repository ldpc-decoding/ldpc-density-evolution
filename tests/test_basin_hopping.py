import unittest

import numpy as np
import torch

from ldpc_protograph.ldpc_de_bsc._optimization import Candidate, LocalResult, minimize
from ldpc_protograph.ldpc_de_bsc.density_evolution import GallagerA
from ldpc_protograph.ldpc_de_bsc.gallager_a.optimize_basin_hopping import (
    _mutate,
    _run_chain,
    optimize_protograph,
)


class BasinHoppingTest(unittest.TestCase):
    def test_local_adam_step_projects_weights(self):
        result = minimize(
            [[0.2]], decoder=GallagerA, tau=0.1, iterations=1, adam_steps=1, learning_rate=2.0,
        )

        np.testing.assert_array_equal(result.best.weights, [[1.0]])
        self.assertEqual(result.best.binary_ber, 0.0)
        self.assertEqual(result.best.adam_step, 1)

    def test_local_adam_step_can_update_logits_without_projection(self):
        result = minimize(
            [[0.2]], decoder=GallagerA, tau=0.1, iterations=1, adam_steps=1,
            learning_rate=2.0, use_logits=True,
        )

        # For a single edge, log(BER) has derivative -w with respect to its logit.
        initial = torch.tensor(0.2, dtype=torch.float64)
        step = 2.0 * initial / (initial + 1e-8)
        expected = (initial.logit() + step).sigmoid().item()
        np.testing.assert_allclose(result.best.weights, [[expected]])
        self.assertEqual(result.best.binary_ber, 0.0)
        self.assertEqual(result.best.adam_step, 1)

    def test_mutation_flips_exactly_the_requested_edges(self):
        weights = np.array([[0.5, 0.9, 0.1, 0.2]])
        binary = (weights >= 0.5).astype(int)
        original = Candidate(binary, weights, 0.1, 0.1, 0)

        mutated = _mutate(original, 4, np.random.default_rng(0))

        np.testing.assert_array_equal(mutated >= 0.5, 1 - binary)
        np.testing.assert_array_equal(original.weights, [[0.5, 0.9, 0.1, 0.2]])

    def test_uphill_move_keeps_the_best_candidate(self):
        binary = np.array([[1, 0]])
        start = Candidate(binary, binary.astype(float), 0.1, 0.1, 0)
        worse = Candidate(1 - binary, (1 - binary).astype(float), 0.2, 0.2, 0)
        result = _run_chain(
            0, start=start, temperatures=[100.0], flip_counts=[2],
            local_search=lambda weights: LocalResult(worse, 0.2, 0.2, 2),
        )

        self.assertEqual(result.uphill_moves, 1)
        self.assertEqual(result.current_ber_history, [0.1, 0.2])
        self.assertEqual(result.best_ber_history, [0.1, 0.1])
        self.assertIs(result.best, start)

    def test_local_adam_continues_when_only_binary_ber_is_zero(self):
        result = minimize(
            [[0.6]], decoder=GallagerA, tau=0.1, iterations=1, adam_steps=3, learning_rate=0.1,
        )

        self.assertEqual(result.initial_binary_ber, 0.0)
        self.assertGreater(result.initial_ber, 0.0)
        self.assertLess(result.best.relaxed_ber, result.initial_ber)
        self.assertEqual(result.best.adam_step, 3)

    def test_result_has_matching_matrices_and_ber(self):
        initial = np.random.default_rng(12).random((3, 5))
        result = optimize_protograph(
            initial, tau=0.042, iterations=3, rounds=4, chains=2, adam_steps=3, seed=7,
        )

        best = result.best
        np.testing.assert_array_equal(best.binary, best.weights >= 0.5)
        self.assertAlmostEqual(best.binary_ber, GallagerA(best.binary, 0.042, 3).de()[-1].item())
        self.assertAlmostEqual(best.relaxed_ber, GallagerA(best.weights, 0.042, 3).de()[-1].item())
        self.assertLessEqual(best.relaxed_ber, result.initial_ber)
