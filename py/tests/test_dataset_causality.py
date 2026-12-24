import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import datasets as ds
import features as u
from models import HypeDataset
from experiments.window_preview import count_windows, scan
import workflow as p


MIN = 60_000
DAY = 1440 * MIN


def candles(n, step=5 * MIN):
    """Создаёт пример свечей."""
    t = np.arange(n)
    close = 100 * np.exp(.0005 * t + .02 * np.sin(.27 * t))
    return pd.DataFrame(dict(timestamp=t * step, open=close, high=close * 1.01,
                             low=close * .99, close=close, volume=10 + np.cos(t),
                             turnover=close * (10 + np.cos(t)), oi=1000 + t,
                             pi=t / 1e5, lsp=1 + .1 * np.sin(t)))


class DatasetCausalityTest(unittest.TestCase):
    """Причинность входов и отбора."""
    def test_features_and_event_selection_do_not_revise_the_past(self):
        """Дополнение истории не меняет прошлые признаки."""
        alt = candles(670)
        btc = candles(670)
        boundary = 620
        alt.loc[boundary:, ['open', 'high', 'low', 'close', 'turnover']] *= 10
        btc.loc[boundary:, ['open', 'high', 'low', 'close']] *= 2

        def features(alt_frame, btc_frame):
            """Подготавливает тестовые признаки."""
            context = u.align_btc(btc_frame, u.make_btc_context(btc_frame, 5),
                                  alt_frame['timestamp'].to_numpy(), step=5 * MIN)
            return u.mark_events(u.add_indicators(alt_frame.copy(), 5, context), 5)

        columns = list(dict.fromkeys([*u.FAST_FEATURES, *u.STATIC_FEATURES, *u.EVENT_COLS]))
        prefix = features(alt.iloc[:boundary], btc.iloc[:boundary])
        full = features(alt, btc).iloc[:boundary]
        pd.testing.assert_frame_equal(prefix[columns], full[columns])

    def test_fallback_event_clock_is_anchored_to_the_utc_decision(self):
        """Сетка решений привязана к UTC."""
        bars = pd.DataFrame(dict(timestamp=np.arange(700) * 5 * MIN,
                                 close=100., turnover=10., sigma=.01))
        original = u.mark_events(bars, 5, min_move=0., min_to_ratio=1.)
        trimmed = u.mark_events(bars.iloc[1:].reset_index(drop=True), 5, min_move=0., min_to_ratio=1.)
        chosen = original.loc[original['event_causal'], 'timestamp'].to_numpy()
        self.assertGreater(len(chosen), 0)
        self.assertTrue(np.all((chosen + 5 * MIN) % (30 * MIN) == 0))
        np.testing.assert_array_equal(original['event_causal'].to_numpy()[600:],
                                      trimmed['event_causal'].to_numpy()[599:])

    def test_training_normalization_uses_only_bars_closed_by_its_cutoff(self):
        """Нормировка видит только завершённые свечи."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'data.h5'
            frame = pd.DataFrame(dict(timestamp=np.arange(4) * 5 * MIN, feature=[10, 20, 900, 999]))
            ds.create_dataset(path, 'BTC', '5min', frame)
            stats = ds.fold_norm_stats(path, ['BTC'], '5min', ['feature', 'missing'], 10 * MIN)
            self.assertEqual(stats, {'feature': (15., 5.), 'missing': (0., 1.)})
            later = ds.fold_norm_stats(path, ['BTC'], '5min', ['feature'], 10 * MIN, begin=5 * MIN)
            self.assertEqual(later, {'feature': (20., 1.)})

    def test_walk_forward_orders_windows_and_fails_if_folds_are_missing(self):
        """Порядок окон и проверка их числа."""
        gap = 780
        rows = ds.make_splits(0, 100 * DAY, folds=2, embargo_min=gap)
        self.assertEqual(rows['fold'].tolist(), [0, 1])
        self.assertTrue(np.all(rows['va_beg'] - rows['tr_end'] == gap * MIN))
        self.assertTrue(np.all(rows['te_beg'] - rows['va_end'] == gap * MIN))
        self.assertLessEqual(rows[0]['te_end'], rows[1]['te_beg'])
        with self.assertRaisesRegex(ValueError, '1 из 2'):
            ds.make_splits(0, 80 * DAY, folds=2, embargo_min=gap)

    def test_fold_bounds_respect_joint_market_and_altcoin_history(self):
        """Общие границы рынка и монет."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'data.h5'
            spans = {'BTC': (5 * MIN, 100 * MIN), 'OLD': (0, 70 * MIN), 'NEW': (45 * MIN, 120 * MIN)}
            for symbol, (start, end) in spans.items():
                ds.create_dataset(path, symbol, '5min', pd.DataFrame(dict(timestamp=[start, end])))
            self.assertEqual(ds.bar_bounds(path, spans, '5min'), (5 * MIN, 105 * MIN))

    def test_build_keeps_symbol_with_short_history(self):
        """Сохранение короткой истории при сборке."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            sample = candles(2 * 1440, MIN).to_records(index=False)
            for symbol in ('BTC', 'NEW'):
                (path / f'{symbol}.txt').touch()
            # Для проверки включения события достаточно небольшого искусственного ряда.
            with patch.object(u, 'sym_path', side_effect=lambda s: path / f'{s}.txt'), \
                    patch.object(u, 'parseSym', return_value=sample), \
                    patch.object(ds, 'make_splits', return_value=np.empty(0, dtype=ds.SPLIT_DTYPE)):
                result = u.build_dataset(path / 'panel', symbols=['BTC', 'NEW'])
            self.assertEqual(ds.load_symbols(result), ['BTC', 'NEW'])
            self.assertEqual(len(ds.read_data(result, 'NEW', '5min', ['timestamp'])), 576)

    def test_preview_matches_built_indices_with_custom_event_rules(self):
        """Сверка индексов с предварительным подсчётом."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            bars = candles(17 * 1440, MIN)
            bars.loc[::360, 'volume'] = 0.
            raw = bars.to_records(index=False)
            for symbol in ('BTC', 'ALT'):
                (path / f'{symbol}.txt').touch()
            options = dict(min_move=0., min_to_ratio=0., sampler='grid', min_gap_min=100)
            splits = ds.make_splits(0, 17 * DAY, folds=2, val_days=2, test_days=2)
            with patch.object(u, 'sym_path', side_effect=lambda s: path / f'{s}.txt'), \
                    patch.object(u, 'parseSym', return_value=raw), \
                    patch.object(ds, 'make_splits', return_value=splits):
                result = u.build_dataset(path / 'panel', move=12, symbols=['BTC', 'ALT'], hype=options)
                spans, starts, samples, ranking, eligible, events, skipped = scan(['BTC', 'ALT'], 12, options)
                counts = count_windows(spans, starts, samples, ranking)
            self.assertFalse(skipped)
            self.assertGreater(eligible, events)
            self.assertGreater(events, 0)
            chosen = ds.read_data(result, 'ALT', '5min', ['timestamp', 'event_causal'])
            event_times = chosen['timestamp'][chosen['event_causal'].astype(bool)] + 5 * MIN
            self.assertTrue(np.all(event_times % (60 * MIN) == 0))
            self.assertTrue(np.all(np.diff(event_times) >= 100 * MIN))
            for i, row in enumerate(counts):
                mode = 'tab' if i % 3 == 0 else 'seq'
                ctx = i % 3 == 2
                expected = [len(HypeDataset(result, fold=row[0], split=split, mode=mode, use_context=ctx,
                                            horizons=p.HORIZONS, fold_norms=({}, {})))
                            for split in ('train', 'val', 'test')]
                self.assertEqual(row[2:5], expected)

    def test_labels_use_next_open_and_keep_nonfills_as_hypothetical_outcomes(self):
        """Метка начинается со следующего открытия."""
        minute = candles(16, MIN)
        minute.loc[5, 'volume'] = 0.
        bars = pd.DataFrame(dict(timestamp=[0, 5 * MIN, 10 * MIN, 15 * MIN]))
        labels = u.make_execution_labels(minute, bars, (2,), 5)
        self.assertEqual(labels['entry_traded'].tolist(), [False, True, True, False])
        self.assertAlmostEqual(labels['ret_2'].iloc[0],
                               np.log(minute['close'].iloc[6] / minute['open'].iloc[5]), places=6)
        self.assertTrue(np.isnan(labels['ret_2'].iloc[2:]).all())

    def test_tabular_index_uses_decision_time_and_keeps_nonfill_only_for_evaluation(self):
        """Пропуск исполнения учитывается только в оценке."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'data.h5'
            ds.save_schema_version(path)
            frame = candles(3 * 288)
            ds.create_dataset(path, 'BTC', '5min', frame[['timestamp']])
            step = 5 * MIN
            data = frame.assign(event_causal=0, label_sigma_1m=.005, entry_traded=1, feature=1.,
                                atr_rel=.01, y_30=1., ret_30=.01, mfe_30=1., mae_30=0.)
            train_time = DAY + 6 * 60 * MIN
            decisions = [train_time, train_time + step, 2 * DAY, 2 * DAY + step]
            data.loc[data['timestamp'].isin(np.asarray(decisions) - step), 'event_causal'] = 1
            data.loc[data['timestamp'].isin([train_time - step, 2 * DAY - step]), 'entry_traded'] = 0
            ds.create_dataset(path, 'ALT', '5min', data)
            ds.save_symbols(path, ['BTC', 'ALT'])
            ds.save_universe(path, [(day, 'ALT', 0, 1., 1., 1.) for day in (1, 2)])
            ds.save_splits(path, np.array([(0, 2 * DAY - 2 * step, 2 * DAY - step, 2 * DAY,
                                          2 * DAY, 2 * DAY + 30 * MIN)], dtype=ds.SPLIT_DTYPE))
            options = dict(filename=path, fold=0, mode='tab', horizons=(30,), columns=['feature'],
                           ctx_columns=[], static_columns=[], fold_norms=({'feature': (0., 1.)}, {}))
            train = HypeDataset(split='train', **options)
            test = HypeDataset(split='test', **options)
            self.assertEqual((data['timestamp'].iloc[train.idx] + step).tolist(), [train_time + step])
            self.assertEqual((data['timestamp'].iloc[test.idx] + step).tolist(), [2 * DAY])
            self.assertEqual(test[0][-1], 0)

            options.pop('fold')
            later = 2 * DAY + step
            refit = HypeDataset(**options, training_window=(later, later + 30 * MIN))
            self.assertEqual((data['timestamp'].iloc[refit.idx] + step).tolist(), [later])
            purged = HypeDataset(**options, training_window=(later, later + 29 * MIN))
            self.assertEqual(len(purged), 0)

    def test_concurrency_weight_accounts_for_both_sides_of_an_overlap(self):
        """Веса обеих сторон перекрытия."""
        np.testing.assert_allclose(HypeDataset._uniqueness(np.array([0, 5, 20]), 10), [.75, .75, 1.])

    def test_hourly_context_stops_at_the_last_closed_bar(self):
        """Часовая свеча должна закрыться."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'data.h5'
            ds.save_schema_version(path)
            fast = candles(3 * 288).assign(feature=1., atr_rel=.01, event_causal=1.,
                                          label_sigma_1m=.005, entry_traded=1.,
                                          y_30=1., ret_30=.01, mfe_30=1., mae_30=0.)
            slow = candles(3 * 24, 60 * MIN).assign(feature=1., atr_rel=.01)
            slow.loc[47:48, 'feature'] = [2., 7.]
            for timeframe, frame in [('5min', fast), ('60min', slow)]:
                ds.create_dataset(path, 'BTC', timeframe, frame[['timestamp']])
                ds.create_dataset(path, 'ALT', timeframe, frame)
            ds.save_symbols(path, ['BTC', 'ALT'])
            ds.save_universe(path, [(2, 'ALT', 0, 1., 1., 1.)])
            begin = 2 * DAY + 5 * MIN
            ds.save_splits(path, np.array([(0, DAY, DAY, 2 * DAY, begin, begin + 30 * MIN)],
                                          dtype=ds.SPLIT_DTYPE))
            scale = {'feature': (0., 1.)}
            dataset = HypeDataset(filename=path, fold=0, split='test', horizons=(30,),
                                  lookback=2, ctx_lookback=2, columns=['feature'],
                                  ctx_columns=['feature'], static_columns=[], fold_norms=(scale, scale))
            self.assertEqual(len(dataset), 1)
            self.assertEqual(dataset[0][1][:, 0].tolist(), [1., 2.])

    def test_txt_reader_rejects_offset_minutes_and_out_of_range_prices(self):
        """Проверка времён и цен TXT."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'fixture.txt'
            with patch.object(u, 'sym_path', return_value=path):
                path.write_text('2026.01.01 03:00:00 10 11 9 10 V: 1 T: 10 OI: NaN PI: NaN L/SRatio P: NaN\n'
                                '2026.01.01 03:01:00 10 11 9 10 V: 1 T: 10 OI: 3 PI: -0.01 L/SRatio P: 1\n'
                                '2026.01.01 03:02:00 10 11 9 10 V: 1 T: 10 OI: 3 PI: -0.01 L/SRatio P: 1\n')
                bars = u.parseSym('ALT')
                self.assertEqual(np.diff(bars['timestamp']).tolist(), [MIN, MIN])
                self.assertTrue(np.isnan(bars['lsp'][0]))
                path.write_text('2026.01.01 03:00:03 10 11 9 10 V: 1 T: 10 OI: 3 PI: -0.01 L/SRatio P: 1\n')
                with self.assertRaisesRegex(ValueError, 'минутная сетка'):
                    u.parseSym('ALT')
                path.write_text('2026.01.01 03:00:00 10 9 8 10 V: 1 T: 10 OI: 3 PI: -0.01 L/SRatio P: 1\n')
                with self.assertRaisesRegex(ValueError, 'OHLC'):
                    u.parseSym('ALT')
                short = '2026.01.01 03:00:00 10 11 9 10 V: 1 T: 10'
                incomplete = short + ' OI: 3 PI: -0.01 L/SRatio P:'
                for row in (short, incomplete, incomplete + ' 1 V: 2'):
                    with self.subTest(row=row), self.assertRaises(ValueError):
                        path.write_text(row + '\n')
                        u.parseSym('ALT')
