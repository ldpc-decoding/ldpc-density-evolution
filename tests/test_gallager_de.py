import unittest

import numpy as np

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
