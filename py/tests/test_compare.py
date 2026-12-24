from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from datasets import SCHEMA_VERSION
from features import REQUIRED_PRICE_CYCLES

from experiments.compare import diagnostics, rank_key, read_batch, render


def result(usd, trades=4, control=0):
    """Пример результата."""
    e = dict(trades=trades, pnl=usd / 1000, days=1, per_trade=usd / 1000 / trades if trades else None,
             funding_proxy=trades, always_long=0, always_short=0, random_sign=0)
    return dict(econ=[e], validation=dict(econ=[e]),
                direction_control=dict(daily_pnl=None if control is None else control / 1000))


class CompareTest(unittest.TestCase):
    """Сравнение настроек."""
    def test_median_cannot_hide_loss_or_single_trade(self):
        """Медиана не скрывает убыток или единственную сделку."""
        loss = diagnostics([result(-40), result(15), result(16)])
        thin = diagnostics([result(3), result(1, 1), result(5)])
        ok = diagnostics([result(-1), result(1), result(2)])
        self.assertEqual(loss['median_usd'], 15)
        self.assertAlmostEqual(loss['mean_usd'], -3)
        self.assertEqual(thin['trades_by_fold'], [4, 1, 4])
        self.assertFalse(ok['warnings'])
        for row in (loss, thin):
            self.assertTrue(row['warnings'])
            self.assertGreater(rank_key(ok), rank_key(row))

    def test_missing_control_is_not_zero_and_abstention_is_not_profit(self):
        """Отсутствие контроля и пропуск сделки учитываются отдельно."""
        missing = diagnostics([result(1, control=None), result(1), result(1)])
        self.assertIsNone(missing['control_delta_usd'])
        self.assertTrue(missing['warnings'])
        self.assertTrue(diagnostics([result(1, control=2)] * 3)['warnings'])
        self.assertTrue(diagnostics([result(0, 0)] * 3)['warnings'])

    def test_only_compatible_folds_are_compared(self):
        """Сопоставимы только одинаковые окна."""
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for n, snapshot in [('a', 'old'), ('b', 'new'), ('c', 'new')]:
                d = root / n
                d.mkdir()
                settings = dict(model=n, dataset_id=snapshot, dataset_schema=SCHEMA_VERSION, grid=[{}], horizons=[30],
                                required_price_cycles=list(REQUIRED_PRICE_CYCLES),
                                splits=[dict(fold=i) for i in range(3)])
                raw = json.dumps(settings).encode()
                (d / 'settings.json').write_bytes(raw)
                summary = dict(settings_id=sha256(raw).hexdigest(), model=n, folds=[0, 1, 2], horizons=[30])
                (d / 'summary.json').write_text(json.dumps(summary))
                for i in range(3):
                    data = dict(result(0, 0), name=n, config={}, horizons=[30], fold=i)
                    (d / f'fold{i}-config1.json').write_text(json.dumps(data))
            batch = read_batch(root)
            self.assertEqual(batch[2], ['c', 'b'])
            self.assertIn('проверок 6', render(*batch))
            with self.assertRaisesRegex(ValueError, 'разные условия'):
                read_batch(root, 'a')
            (root / 'c' / 'fold1-config1.json').write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'результат'):
                read_batch(root)


if __name__ == '__main__':
    unittest.main()
