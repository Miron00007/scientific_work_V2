"""Синтетические проверки табличных моделей. Реальная история не нужна."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

import tabular as tab


class TabularTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.parts = dict(train=[], validation=[], calibration=[Path(temp.name)/'unused.npz'])
        self.cfg = dict(lookback=8, seed=228, epochs=2, patience=2, minDelta=.0001)
        self.meta = dict(columns=[dict(name=str(j), mean=0., std=1.) for j in range(3)],
                         horizons=[15, 30, 60, 120], samples=0)
        rng = np.random.default_rng(42)
        for i, stage in enumerate(('train', 'train', 'validation')):
            x = rng.standard_normal((1031, 3), dtype='f')
            y = np.digitize(x[7:, [0, 1, 2, 0]], [-.4, .4]).astype(np.int8)
            y[::3, 1:] = -1
            y[::5] = -1
            path = Path(temp.name)/f'{i}.npz'
            np.savez(path, x=x, y=y)
            self.parts[stage].append(path)
            if stage == 'train':
                self.meta['samples'] += int((y >= 0).any(1).sum())
        self.windows = np.lib.stride_tricks.sliding_window_view(x, 8, axis=0).transpose(0, 2, 1)

    def train(self, name, initial=None, **options):
        return tab.fit(self.parts, dict(self.cfg, architecture=name, **options), self.meta,
                       lambda *args: None, initial=initial)

    def test_slopes_and_all_channels_in_sparse_blocks(self):
        x = np.arange(60, dtype='f').reshape(20, 3)
        w = np.lib.stride_tricks.sliding_window_view(x, 8, axis=0).transpose(0, 2, 1)
        features = tab._features(w, np.array([3, 9]))
        np.testing.assert_array_equal(features[:, :3], x[[10, 16]])
        np.testing.assert_array_equal(features[:, 3:6], (x[[3, 9]]+x[[10, 16]])/2)
        np.testing.assert_array_equal(features[:, 6:], np.full((2, 3), 10.5))
        blocks = list(tab._blocks(self.parts['train'], self.meta, 8, True))
        self.assertEqual(sum(len(rows) for rows, _ in blocks), self.meta['samples'])
        self.assertTrue(all((y >= 0).any(1).all() for _, y in blocks))
        self.assertTrue(any((y == -1).any() for _, y in blocks))

    def test_tensor_only_roundtrip_with_strided_windows(self):
        for name in tab.NAMES:
            with self.subTest(name=name):
                weights, info = self.train(name)
                self.assertGreater(info['parameters'], 0)
                self.assertEqual(len(info['losses']), 2)
                self.assertLess(min(info['validationLosses']), np.log(3))
                buffer = BytesIO()
                torch.save(weights, buffer)
                buffer.seek(0)
                restored = torch.load(buffer, map_location='cpu', weights_only=True)
                scores = tab.predict(restored, self.windows[::2])
                self.assertEqual(scores.shape, (512, 4, 3))
                self.assertEqual(scores.dtype, np.float32)
                self.assertTrue(np.isfinite(scores).all())
                np.testing.assert_allclose(scores, tab.predict(weights, self.windows[::2].copy()))

    def test_early_stop_restores_best_reproducible_epoch(self):
        for name in tab.NAMES:
            with self.subTest(name=name):
                weights, info = self.train(name, epochs=7, minDelta=10)
                self.assertEqual(len(info['validationLosses']), 3)
                best = int(np.argmin(info['validationLosses'])) + 1
                self.assertEqual(info['bestEpoch'], best)
                replica, _ = self.train(name, epochs=best)
                np.testing.assert_array_equal(tab.predict(weights, self.windows),
                                              tab.predict(replica, self.windows))

    def test_adaptation_without_validation_does_not_mutate_shared_weights(self):
        for name in tab.NAMES:
            with self.subTest(name=name):
                base, _ = self.train(name, epochs=1)
                before = tab.predict(base, self.windows)
                validation = self.parts['validation']
                self.parts['validation'] = []
                tuned, details = self.train(name, initial=base)
                self.parts['validation'] = validation
                self.assertEqual(details['bestEpoch'], 2)
                self.assertFalse(details['validationLosses'])
                np.testing.assert_array_equal(before, tab.predict(base, self.windows))
                self.assertFalse(np.array_equal(before, tab.predict(tuned, self.windows)))

    def test_reject_incomplete_pass(self):
        self.meta['samples'] += 1
        for name in tab.NAMES:
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.train(name)

