import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import datasets as ds

from execution import DAY, FUNDING, MIN, SPREAD, TAKER, Execution, _paths
from features import _cusum


class ExecutionTest(unittest.TestCase):
    """Исполнение на минутных данных."""
    def test_partial_utc_days(self):
        begin = DAY // 2
        ret = np.array([[.2], [.01], [-.02], [.3]])
        ex = Execution(np.arange(4) * DAY + [begin, MIN, MIN, MIN], np.array(list('ABCD')),
                       ret, -ret, np.ones_like(ret, int), np.zeros_like(ret, bool), begin,
                       begin + 3 * DAY, np.ones(4, bool), np.zeros_like(ret))
        result, = ex.evaluate(np.ones_like(ret), [1], 1)
        self.assertEqual((result['days'], result['calendar_dates'], result['sharpe_days']), (3, 4, 2))
        daily = result['equity']
        self.assertAlmostEqual(result['pnl'], daily.sum())
        self.assertAlmostEqual(result['sharpe'], np.sqrt(365) * daily[1:3].mean() / daily[1:3].std(ddof=1))

    def test_norm_uses_only_closed_training_bars(self):
        """Граница нормировки."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'data.h5'
            for future in (100., 1.e7):
                df = pd.DataFrame({'timestamp': np.arange(4)*5*MIN, 'x': [1.,3.,future,future]})
                ds.create_dataset(path, 'A', '5min', df)
                self.assertEqual(ds.fold_norm_stats(path, ['A'], '5min', ['x'], 10*MIN)['x'], (2., 1.))

    def test_prefix_invariance_for_threshold_and_selection(self):
        """Неизменность порога и отбора в прошлом."""
        logp = np.array([1., 1.01, 1.05, 1.06, .5])
        threshold = np.array([.02, .03, .01, .5, .001])
        np.testing.assert_array_equal(_cusum(logp, threshold)[:4], _cusum(logp[:4], threshold[:4]))
        t = np.array([MIN, 2*MIN, 3*MIN])
        ret = np.array([[.01], [.04], [-.02]])
        ex = Execution(t, np.array(['A','B','C']), ret, -ret, np.ones((3,1), int),
                       np.zeros((3,1), bool), 0, DAY, np.ones(3,bool), np.zeros((3,1)))
        for future in (.2, .99):
            e, = ex.evaluate(np.array([[.3],[future],[future]]), [1], 1)
            self.assertEqual(e['rows'].tolist(), [0])
            self.assertAlmostEqual(e['per_trade'], .01-.00055*2.01-.0006)
            self.assertEqual(e['always_long'], e['per_trade'])
        ex.entry_traded[0] = False
        e, = ex.evaluate(np.ones((3,1)), [1], 1)
        self.assertEqual((e['trades'], e['no_fill']), (0,1))

    def test_gap_entry_and_ambiguous_minute(self):
        """Ценовой разрыв и двойное касание."""
        o = np.array([100., 110., 110.])
        hi, lo = o.copy(), o.copy()
        hi[1], lo[1] = 115., 105.
        lng, sht, held, ties, _ = _paths(np.array([1]), np.array([1]), o, hi, lo, o,
                                      np.array([.001, .5, .5]))
        self.assertTrue(ties[0,0])
        self.assertEqual(held[0,0], 1)
        self.assertAlmostEqual(lng[0,0], -.02)
        self.assertAlmostEqual(sht[0,0], -.02)

    def test_execution_rejects_missing_minute(self):
        """Отказ при отсутствии минуты."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'data.h5'
            minutes = pd.DataFrame({'timestamp': np.array([0, 1, 3, 4, 5]) * MIN,
                                    'open': 100., 'high': 100., 'low': 100.,
                                    'close': 100., 'volume': 1.})
            ds.create_dataset(path, 'A', '1min', minutes)
            ds.create_dataset(path, 'A', '5min', pd.DataFrame({'timestamp': [0]}))
            ds.save_schema_version(path)
            with self.assertRaisesRegex(ValueError, 'Minute grid'):
                Execution.from_bars(path, np.array(['A']), np.array([0]), '5min', [1], 0, DAY)

    def test_funding_at_gap_exit_and_dataset_cache_isolation(self):
        """Финансирование при разрыве и изоляция кеша."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'data_v2.h5'
            prices = np.array([100., 101., 100., 101., 100., 100., 110., 110.])
            minutes = pd.DataFrame({'timestamp': np.arange(len(prices)) * MIN,
                                    'open': prices, 'high': prices, 'low': prices,
                                    'close': prices, 'volume': 1.})
            ds.create_dataset(path, 'A', '1min', minutes)
            ds.create_dataset(path, 'A', '5min', pd.DataFrame({'timestamp': [0]}))
            ds.save_schema_version(path)
            source = dict(begin=0, end=DAY, rates={'A': [[6 * MIN, .01]]})
            path.with_name('funding_fold_4.json').write_text(json.dumps(source), encoding='utf8')

            args = (path, np.array(['A']), np.array([0]), '5min', [2], 0, DAY)
            self.assertTrue(np.isnan(Execution.from_bars(*args).funding[0, 0]))
            path.with_name('data_v2.funding_fold_4.json').write_text(json.dumps(source), encoding='utf8')
            ex = Execution.from_bars(*args)
            self.assertAlmostEqual(ex.long[0, 0], .10)
            self.assertEqual(ex.funding[0, 0], 0.)

            minutes.loc[6, ['open', 'low', 'high', 'close']] = 100., 100., 110., 110.
            ds.create_dataset(path, 'A', '1min', minutes)
            self.assertAlmostEqual(Execution.from_bars(*args).funding[0, 0], .01)

            source['rates']['A'][0][0] += 1
            path.with_name('data_v2.funding_fold_4.json').write_text(json.dumps(source), encoding='utf8')
            self.assertTrue(np.isnan(Execution.from_bars(*args).funding[0, 0]))

    def test_open_gap_releases_position_and_realizes_on_that_utc_day(self):
        """Освобождение позиции при выходе на открытии."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'data.h5'
            prices = np.r_[100., 101., 99., np.full(17, 100.), np.full(20, 110.)]
            minutes = pd.DataFrame({'timestamp': DAY + np.arange(-20, 20) * MIN,
                                    'open': prices, 'high': prices, 'low': prices,
                                    'close': prices, 'volume': 1.})
            ds.create_dataset(path, 'A', '1min', minutes)
            ds.create_dataset(path, 'A', '5min', pd.DataFrame({'timestamp': DAY - np.array([10, 5]) * MIN}))
            ds.save_schema_version(path)
            args = (path, np.array(['A', 'A']), np.array([0, 1]), '5min', [5, 10], DAY - 10 * MIN, DAY + 15 * MIN)
            ex = Execution.from_bars(*args)
            timeout, gap = ex.evaluate(np.ones((2, 2)), [5, 10], 1)

            self.assertEqual(gap['rows'].tolist(), [0, 1])
            self.assertAlmostEqual(gap['held_min'], 7.5)
            expected_gap = .1 - TAKER * 2.1 - SPREAD - FUNDING * 5 / 480
            expected_flat = -TAKER * 2 - SPREAD - FUNDING * 10 / 480
            np.testing.assert_allclose(gap['equity'], [0., expected_gap + expected_flat])
            self.assertLess(timeout['equity'][0], 0.)
            self.assertLess(timeout['equity'][1], 0.)
            with self.assertRaisesRegex(ValueError, 'Invalid signals'):
                ex.evaluate(np.ones((2, 2)), [10, 5], 1)

            # Движение внутри полуночной минуты освобождает тикер только после выхода.
            minutes.loc[20, ['open', 'low']] = 100.
            ds.create_dataset(path, 'A', '1min', minutes)
            _, intraminute = Execution.from_bars(*args).evaluate(np.ones((2, 2)), [5, 10], 1)
            self.assertEqual(intraminute['rows'].tolist(), [0])
            self.assertEqual(intraminute['held_min'], 6.)
            np.testing.assert_allclose(intraminute['equity'], [0., intraminute['pnl']])

    def test_identifies_invalid_signal_shape_and_event_ids(self):
        """Контроль формы сигнала и индекса."""
        ex = Execution(np.array([MIN]), np.array(['A']), np.zeros((1, 1)), np.zeros((1, 1)),
                       np.ones((1, 1), int), np.zeros((1, 1), bool), 0, DAY,
                       np.ones(1, bool), np.zeros((1, 1)))
        with self.assertRaisesRegex(ValueError, 'Invalid signals'):
            ex.evaluate(np.ones((1, 2)), [1], 1)
        with self.assertRaisesRegex(ValueError, 'Invalid signals'):
            ex.evaluate(np.ones((1, 1)), [1], 1, ids=np.array([-1]))
