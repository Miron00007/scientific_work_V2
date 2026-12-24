import unittest

import numpy as np

from models import HypeDataset


class PricePathTest(unittest.TestCase):
    """Относительный масштаб цены."""
    def test_same_percentage_move_has_same_atr_features_on_a_cheap_coin(self):
        """Одинаковое изменение цены даёт сопоставимые признаки."""
        bars = np.array([[99, 101, 98, 100, .01],
                         [100, 103, 99, 102, .01]], dtype=np.float32)
        cheap = bars.copy()
        cheap[:, :4] *= 1e-5
        expected = np.log(bars[:, :4] / 102) / .01
        np.testing.assert_allclose(HypeDataset._path(cheap, 1, 2), expected, atol=2e-5)
