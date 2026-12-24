import unittest

import numpy as np

from execution import ExecutionSpec, MIN, entry_ms, trade_paths


class TradePathsTest(unittest.TestCase):
    """Моделирование траекторий."""
    def setUp(self):
        """Подготавливает цены и объёмы."""
        self.spec = ExecutionSpec(horizon=3, feed_delay_ms=45000, latency_ms=2000)
        self.ts = np.arange(14, dtype=np.int64) * MIN
        self.open = np.full(14, 100.)
        self.high = self.open.copy()
        self.low = self.open.copy()
        self.close = self.open.copy()
        self.turnover = np.full(14, 20000.)

    def paths(self, spec=None, decisions=(5,), **kwargs):
        """Рассчитывает тестовые исходы."""
        return trade_paths(self.ts, self.open, self.high, self.low, self.close,
                           self.turnover, np.asarray(decisions, dtype=np.int64) * MIN,
                           self.spec if spec is None else spec, **kwargs)

    def test_delay_changes_label_and_fill(self):
        """Влияние задержки на исполнение."""
        self.open[7:] = self.high[7:] = self.low[7:] = self.close[7:] = 110.
        regular = self.paths()
        delayed = self.paths(ExecutionSpec(horizon=3, feed_delay_ms=45000,
                                          latency_ms=2000, extra_minutes=1))
        self.assertEqual(entry_ms(5*MIN+45000, self.spec), 6*MIN)
        self.assertEqual(entry_ms(6*MIN, self.spec), 7*MIN)
        self.assertEqual((regular.entry[0], delayed.entry[0]), (6*MIN, 7*MIN))
        self.assertAlmostEqual(regular.gross[0, 0], .10)
        self.assertAlmostEqual(delayed.gross[0, 0], 0.)
        self.assertGreater(regular.net[0, 0], 0.)
        self.assertLess(delayed.net[0, 0], 0.)

    def test_double_touch_charges_both_sides(self):
        """Убыток обеим сторонам при двойном касании."""
        self.high[6], self.low[6] = 110., 90.
        result = self.paths()
        self.assertEqual(result.reason[0], 'double_touch')
        self.assertEqual(result.direction[0], 0)
        np.testing.assert_allclose(result.gross[0], [-.02, -.02])
        self.assertTrue((result.net[0] < result.gross[0]).all())

    def test_timeout_keeps_the_close_to_entry_payoff(self):
        """Цена закрытия при выходе по времени."""
        self.close[8] = self.high[8] = 101.
        result = self.paths()
        self.assertEqual(result.reason[0], 'timeout')
        np.testing.assert_allclose(result.gross[0], [.01, -.01])
        self.assertGreater(result.net[0, 0], 0)

    def test_future_volume_constrains_fill_and_cannot_increase_requested_size(self):
        """Будущий оборот ограничивает исполнение без изменения заявки."""
        self.turnover[6] = 800.
        partial = self.paths()
        self.assertEqual(partial.requested[0], 1000.)
        self.assertEqual(partial.notional[0], 80.)
        self.turnover[6] = 0.
        empty = self.paths()
        self.assertEqual(empty.reason[0], 'no_fill')
        np.testing.assert_array_equal(empty.net[0], (0., 0.))

    def test_missing_data_stay_distinct_from_no_fill(self):
        """Различие пропуска данных и неисполнения."""
        result = self.paths(decisions=(5, 12))
        self.assertEqual(result.reason.tolist(), ['timeout', 'missing_path'])
        self.assertTrue(np.isnan(result.net[1]).all())

    def test_sizing_is_based_on_minutes_closed_by_decision(self):
        """Размер заявки учитывает только прошлые минуты."""
        self.turnover[:5] = 3000.
        trial = self.paths()
        self.assertEqual(trial.requested[0], 300.)
        self.turnover[5:] *= 10000.
        np.testing.assert_array_equal(self.paths().requested, trial.requested)
