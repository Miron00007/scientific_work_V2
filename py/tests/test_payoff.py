from dataclasses import replace
import unittest

import numpy as np

from execution import DAY, ExecutionSpec, MIN, trade_paths
from experiments.payoff import PortfolioSpec, action, first_events, paired_block_interval, replay


class PayoffTest(unittest.TestCase):
    """Портфель чистых выплат."""
    def test_skip_both_negative_and_equal(self):
        """Отказ при равенстве или убытке."""
        self.assertEqual(action(-.003, -.001), 0)
        self.assertEqual(action(.002, .002), 0)
        self.assertEqual(action(.002, -.001, hurdle=.003), 0)
        self.assertEqual(action(.002, .004), -1)

    def test_first_signal_in_each_episode_is_causal(self):
        """Первый доступный сигнал эпизода."""
        active = np.array([True, True, True, False, True, True])
        signal = np.array([False, True, True, True, True, True])
        marked = first_events(active, signal)
        self.assertEqual(marked.tolist(), [False, True, False, False, True, False])
        np.testing.assert_array_equal(marked[:3], first_events(active[:3], signal[:3]))

    def test_block_intervals_keep_their_own_calendar_windows(self):
        """Границы календарных блоков."""
        result = paired_block_interval([np.full(7, -4.), np.full(7, 6.)], 7)
        self.assertEqual(result, [1., 1., 1.])
        with self.assertRaises(ValueError):
            paired_block_interval([np.arange(6), np.arange(7)], 7)

    def test_walk_forward_uses_only_complete_windows_before_the_cutoff(self):
        """Только полные окна до границы."""
        from experiments.payoff_study import walk_forward_windows

        result = walk_forward_windows(MIN, 333 * DAY + MIN)
        self.assertEqual([(r.fit_end // DAY, r.begin // DAY, r.end // DAY) for r in result],
                         [(271, 271, 299), (299, 299, 327)])

    def test_same_symbol_uses_one_slot_and_daily_marks_reconcile(self):
        """Одна позиция на контракт и переоценка."""
        ts = np.arange(DAY // MIN - 10, DAY // MIN + 10) * MIN
        close = ts[[7, 8, 8]]
        spec = ExecutionSpec(5)
        prices = np.full(len(ts), 100.)
        prices[9:12] = 101.
        prices[12:] = 101.5
        paths = trade_paths(ts, prices, prices, prices, prices, np.full(len(ts), 20000.),
                            close, spec)
        result = replay(close, ['A', 'A', 'B'], [1, 1, 1], [1., 1., 1.], paths,
                        0, 2*DAY, spec, PortfolioSpec())
        self.assertEqual(result.status.tolist(), ['filled', 'busy', 'filled'])
        self.assertGreater(result.daily[0], 0.)
        wins = paths.net[[0, 2], 0].sum() * 1000.
        self.assertAlmostEqual(result.daily.sum(), wins)
        self.assertAlmostEqual(result.trades['net_usdt'].sum(), wins)

    def test_deterministic_cap_and_missing_alternative_are_reported(self):
        """Детерминированный лимит и отсутствующая альтернатива."""
        ts = np.arange(20) * MIN
        price = np.full(len(ts), 100.)
        close = np.array([5, 5, 15, 17]) * MIN
        spec = ExecutionSpec(3)
        paths = trade_paths(ts, price, price, price, price, np.full(len(ts), 2e4), close, spec)
        result = replay(close, ['B', 'A', 'C', 'D'], [1, -1, 1, 1], np.ones(4),
                        paths, 0, DAY, spec, PortfolioSpec(attempts_per_day=2))
        self.assertEqual(result.status.tolist(), ['filled', 'filled', 'daily_limit', 'daily_limit'])
        self.assertEqual(result.trades['symbol'].tolist(), ['A', 'B'])
        again = replay(close, ['B', 'A', 'C', 'D'], [1, -1, 1, 1], np.ones(4), paths, 0, DAY,
                       spec, PortfolioSpec(attempts_per_day=4, gross_limit=.01))
        self.assertEqual(again.status.tolist(), ['capital', 'filled', 'filled', 'capital'])
        # При большем лимите видно позднее решение, для которого исход неизвестен.
        roomy = replay(close, ['B', 'A', 'C', 'D'], [1, -1, 1, 1], np.ones(4), paths, 0, DAY,
                       spec, PortfolioSpec())
        self.assertEqual(roomy.status[3], 'missing_path')
        self.assertEqual(replace(spec, extra_minutes=1).extra_minutes, 1)
