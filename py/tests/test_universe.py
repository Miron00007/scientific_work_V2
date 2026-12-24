import tempfile
import unittest
from pathlib import Path

import pandas as pd

import datasets as ds
from features import rebuild_universe


class UniverseTest(unittest.TestCase):
    """Дневной отбор."""
    def test_daily_ranks_include_cached_and_new_symbols_on_the_next_day(self):
        """Общий рейтинг старых и новых инструментов."""
        day_ms = 86_400_000
        timestamps = [day_ms - 600_000, day_ms - 300_000, 2 * day_ms - 300_000]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'data.h5'
            symbols = []
            for sym, scores in [('OLD', [90, 1, 8]), ('NEW', [0, 7, 2])]:
                frame = pd.DataFrame(dict(timestamp=timestamps, hype_score=scores,
                                          hype_to=1., hype_ret=.1))
                ds.create_dataset(path, sym, '5min', frame)
                symbols.append(sym)
                rebuild_universe(path, symbols, '5min')
            for _ in range(2):
                result = ds.load_universe(path, top_n=1)
                self.assertEqual(result['day'].tolist(), [1, 2])
                self.assertEqual(result['sym'].tolist(), ['NEW', 'OLD'])
                rebuild_universe(path, symbols, '5min')

    def test_intraday_snapshot_does_not_rank_a_symbol_for_tomorrow(self):
        """Незакрытые сутки не формируют рейтинг."""
        day_ms = 86_400_000
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'data.h5'
            partial = pd.DataFrame(dict(timestamp=[day_ms - 600_000], hype_score=[500.],
                                        hype_to=[1.], hype_ret=[.1]))
            closed = partial.assign(timestamp=[day_ms - 300_000], hype_score=[1.])
            ds.create_dataset(path, 'PARTIAL', '5min', partial)
            ds.create_dataset(path, 'CLOSED', '5min', closed)
            rebuild_universe(path, ['PARTIAL', 'CLOSED'], '5min')
            result = ds.load_universe(path, top_n=15)
            self.assertEqual(result['day'].tolist(), [1])
            self.assertEqual(result['sym'].tolist(), ['CLOSED'])
