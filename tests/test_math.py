"""Numerical examples in ALGORITHM.md."""
import unittest

import numpy as np

from noterank.compare import Comparison, _cosine
from noterank.contours import _direction, _histogram


class AlgorithmMath(unittest.TestCase):
    def test_worked_example(self):
        c1, c2, l1, l2 = np.array([[3., 4.], [4., 3.], [1., 0.], [3., 4.]])
        pair = Comparison(_cosine(c1, c2), _cosine(l1, l2))
        self.assertAlmostEqual(pair.contour, 0.96)
        self.assertAlmostEqual(pair.local, 0.60)
        self.assertAlmostEqual(pair.similarity, 0.78)

        def embed(c, local):
            return np.r_[c / np.linalg.norm(c), local / np.linalg.norm(local)] / np.sqrt(2)

        self.assertAlmostEqual(embed(c1, l1) @ embed(c2, l2), pair.similarity)

    def test_turn_bins_and_normalization(self):
        right, down = _direction(np.array([[4, 0], [0, 4]]))
        self.assertEqual(16 * right + down, 4)
        mask = np.zeros((60, 60), np.uint8)
        mask[10:50, 15:45] = 1
        view = _histogram([mask])
        self.assertEqual(view.shape, (512,))
        np.testing.assert_allclose(np.sum(view.reshape(2, 256)**2, axis=1), 0.25)
        np.testing.assert_allclose(_histogram([mask, mask]), view)
