import unittest

import numpy as np
import torch

from ldpc_protograph.ldpc_de_bsc.density_evolution import GallagerA, GallagerB


class GallagerDensityEvolutionTest(unittest.TestCase):
    def test_binary_protograph_with_degree_one_check_and_isolated_variable(self):
        protograph = [[1, 1, 0], [1, 0, 0]]
        for decoder in (GallagerA, GallagerB):
            with self.subTest(decoder=decoder.__name__):
                np.testing.assert_allclose(
                    decoder(protograph, tau=0.1, iterations=1).de(), [0.1, 0.07]
                )

    def test_fractional_protograph_distinguishes_unanimity_from_threshold(self):
        protograph = np.full((2, 2), 0.5)
        np.testing.assert_allclose(
            GallagerA(protograph, tau=0.1, iterations=2).de(), [0.1, 0.053, 0.04590625]
        )
        np.testing.assert_allclose(
            GallagerB(protograph, tau=0.1, iterations=2).de(), [0.1, 0.072, 0.06034375]
        )

    def test_zero_weight_edges_do_not_increase_gallager_b_threshold_limit(self):
        protograph = [[1, 1, 1], [0.5, 0, 0]]
        np.testing.assert_allclose(
            GallagerB(protograph, tau=0.1, iterations=2).de(),
            [0.1, 0.13966666666666667, 0.113],
        )

    def test_empty_neighborhood_and_zero_iterations_keep_channel_error(self):
        for decoder in (GallagerA, GallagerB):
            with self.subTest(decoder=decoder.__name__):
                np.testing.assert_array_equal(
                    decoder([[0, 0]], tau=0.125, iterations=2).de(), [0.125] * 3
                )
                np.testing.assert_array_equal(
                    decoder([[1]], tau=0.125, iterations=0).de(), [0.125]
                )

    def test_final_ber_gradient_matches_finite_differences(self):
        weights = torch.tensor(
            [[0.2, 0.7, 0.4], [0.8, 0.5, 0.3], [0.6, 0.1, 0.9]],
            dtype=torch.float64,
            requires_grad=True,
        )
        for decoder in (GallagerA, GallagerB):
            with self.subTest(decoder=decoder.__name__):
                self.assertTrue(torch.autograd.gradcheck(
                    lambda graph: decoder(graph, tau=0.13, iterations=3).de()[-1],
                    (weights,),
                ))

    def test_gallager_a_gradient_at_zero_weight_matches_one_sided_limit(self):
        weights = torch.tensor([[0.0, 0.7]], dtype=torch.float64, requires_grad=True)
        ber = GallagerA(weights, tau=0.1, iterations=1).de()[-1]
        gradient, = torch.autograd.grad(ber, weights)
        torch.testing.assert_close(gradient, torch.tensor([[0.02, -0.05]], dtype=weights.dtype))

    def test_small_probabilities_survive_check_update(self):
        for decoder in (GallagerA, GallagerB):
            with self.subTest(decoder=decoder.__name__):
                ber = decoder([[1, 1], [1, 1]], tau=1e-20, iterations=1).de()
                torch.testing.assert_close(
                    ber[-1], torch.tensor(3e-40, dtype=torch.float64), atol=0, rtol=1e-12
                )
