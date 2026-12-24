"""Синтетические проверки дат, закрытых свечей и общей модели нескольких горизонтов."""
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import backtest
import learning
import trading as tr
from execution import DAY, MIN
from models import ARCHITECTURES, NETWORKS, TABLES


SYMBOLS = [dict(name=name, first='2024-12-05', last='2026-10-20') for name in ('LINK', 'BTC')]


def minutes():
    x = np.arange(2*1440, dtype=np.float32) + 10.
    data = {k: x.copy() for k in ('open', 'high', 'low', 'close', 'volume', 'turnover', 'oi', 'pi', 'lsp')}
    data['timestamp'] = np.arange(len(x)) * MIN
    return data


class StudioTest(unittest.TestCase):
    def setUp(self):
        config, test = tr.defaults(SYMBOLS)
        self.config = dict(config, start='2026-01-01', end='2026-01-14', features=['ret_1', 'pi'])
        self.test = dict(test, start='2026-01-16', end='2026-01-16', entry=.45, exit=.35)

    @torch.inference_mode()
    def test_roundtrip_multi_horizon_prototypes(self):
        expected = {'Linear', 'Logit', 'MLP', 'CNN', 'TCN', 'GRU', 'ConvGRU', 'LSTM',
                    'Mixer', 'PatchTST', 'ContextGRU', 'HypeNet', 'ExtraTrees',
                    'RandomForest', 'Boosting', 'LogReg'}
        self.assertTrue(expected.issubset(ARCHITECTURES))
        self.assertEqual(set(ARCHITECTURES), set(NETWORKS) | set(TABLES))
        self.assertEqual(tr.HORIZONS, [30, 120, 360, 720])
        for tf in (1, 5):
            x = torch.linspace(-1, 1, 2*(60//tf)*2).reshape(2, 60//tf, 2)
            for name in NETWORKS:
                with self.subTest(model=name, tf=tf), TemporaryDirectory() as temp:
                    cfg = tr.settings(dict(self.config, architecture=name), tf)
                    model = learning.build(cfg).eval()
                    scores, _ = learning.prediction(model, x, cfg)
                    self.assertEqual(scores.shape, (2, 4, 3))
                    self.assertTrue(torch.isfinite(scores).all())
                    record = learning.save(Path(temp), cfg, self.test, model.state_dict(), {})
                    package = torch.load(Path(temp) / (record['id']+'.pt'), weights_only=True)
                    loaded = learning.build(package['record']['config']).eval()
                    loaded.load_state_dict(package['weights'])
                    torch.testing.assert_close(learning.prediction(loaded, x, cfg)[0], scores)

    def test_calendar_and_bad_inputs(self):
        tr.validate(self.config, self.test, SYMBOLS)
        tr.validate(dict(self.config, timeframe=1, adapt='LINK'), self.test, SYMBOLS)
        for edit in (dict(end='2026-01-13'), dict(lookback=0), dict(lr=np.nan), dict(adapt='UNKNOWN'),
                     dict(features=[]), dict(features=['ret_120']), dict(timeframe=15), dict(calibration=0),
                     dict(history=33), dict(validation=0), dict(step=3), dict(patience=0)):
            with self.subTest(config=edit), self.assertRaises(ValueError):
                tr.validate(self.config | edit, self.test, SYMBOLS)
        for edit in (dict(start='2026-01-15'), dict(start='2026-10-21', end='2026-10-21'),
                     dict(exit=.45), dict(entry=1.1), dict(amount=0), dict(fee=-1), dict(spread=np.inf),
                     dict(symbol='UNKNOWN'), dict(slots=0), dict(sizing='unknown'), dict(stop=-1),
                     dict(minimum=1001), dict(minimum=-1)):
            with self.subTest(test=edit), self.assertRaises(ValueError):
                tr.validate(self.config, self.test | edit, SYMBOLS)

    def test_lifetimes_and_symbol_filter(self):
        symbols = [dict(SYMBOLS[0], last='2026-01-05'), dict(SYMBOLS[1], first='2026-01-07')]
        windows = list(tr.periods(symbols, self.config, tr.settings(self.config, 1)))
        self.assertEqual(windows[0][2], tr.midnight('2026-01-06'))
        self.assertEqual(windows[1][1], tr.midnight('2026-01-07'))
        self.assertEqual(list(tr.periods(symbols, self.test)), [('BTC', tr.midnight('2026-01-16'),
                                                               tr.midnight('2026-01-17'))])
        self.assertFalse(list(tr.periods(symbols, dict(self.test, symbol='LINK'))))

    def test_closed_bars_delayed_premium_and_minute_execution(self):
        for tf in (1, 5):
            with self.subTest(timeframe=tf):
                data = minutes()
                store = {'LINK/1min': data}
                cfg = tr.settings(self.config, tf)
                n = cfg['lookback']
                self.assertEqual((n*tf, cfg['step']), (60, tf))
                p, ok, x = tr.market(store, 'LINK', cfg, DAY, 2*DAY)
                np.testing.assert_array_equal(p, data['open'][1441::tf])
                self.assertTrue(ok.all())
                self.assertEqual(x[n-1, 1], data['pi'][1424]*1000.)
                data['close'][1440:] *= 2
                data['pi'][1425:] = 0
                revised = tr.market(store, 'LINK', cfg, DAY, 2*DAY)[2]
                np.testing.assert_array_equal(revised[:n], x[:n])
                data['timestamp'][1450] += MIN
                with self.assertRaises(ValueError):
                    tr.market(store, 'LINK', cfg, DAY, 2*DAY)

    def test_regression_and_excursion_targets_are_causal_within_the_label(self):
        for tf in (1, 5):
            p = np.full(120//tf, 100., 'f')
            p[1], p[2], p[30//tf], p[30//tf+1] = 110, 97, 105, 150
            target = learning.path_targets(p, tf)
            np.testing.assert_allclose(target[0, 0], [5., 10., -3.])
            self.assertTrue((target[:, 1:] == 0).all())

    def test_neutral_inclusive_boundaries_and_liquidity(self):
        for dtype in (np.float32, np.float64):
            p = np.array([100., 100., 100., 100.2, 99.8, 101., 99.], dtype=dtype)
            ok = np.ones(len(p), dtype=bool)
            np.testing.assert_array_equal(tr.labels(p, ok, 15, 20), [1, 1, 2, 0, -1, -1, -1])
            ok[3] = False
            np.testing.assert_array_equal(tr.labels(p, ok, 15, 20), [-1, 1, 2, -1, -1, -1, -1])

    def test_common_cutoff_masks_each_training_horizon_and_separates_tickers(self):
        cfg = dict(self.config, validation=10, calibration=5, features=['ret_1'], step=5)
        cut = 14*288*85//100*5
        cal = 14*288*95//100*5
        total = 14*1440

        def market(_, name, config, left, right):
            tf = config['timeframe']
            index = np.arange(0, total-1, tf)
            price = (100 + 5*np.sin(index/43)).astype('f')
            n = config['lookback']
            raw = np.full((len(index)+n-1, 1), -1. if name == 'LINK' else 1., dtype='f')
            raw[cut//tf+n-1:] = 1000  # Маркер будущего, не должен попасть в нормировку.
            return price, np.ones(len(index), bool), raw

        for tf in (1, 5):
            settings = tr.settings(cfg, tf)
            with self.subTest(tf=tf), TemporaryDirectory() as temp, \
                    patch('learning.h5py.File', return_value=nullcontext({})), \
                    patch('learning.tr.market', side_effect=market):
                parts, meta = learning.prepare(None, SYMBOLS, settings, temp, lambda *_: None)
                self.assertEqual(meta['columns'][0]['mean'], 0.)
                self.assertEqual(meta['columns'][0]['std'], 1.)
                self.assertLess(meta['trainLast'] + 31*MIN, meta['validationFirst'])
                self.assertLess(meta['validationLast'] + 31*MIN, meta['calibrationFirst'])
                stages = [('train', cut), ('validation', cal-cut), ('calibration', total-cal)]
                for stage, length in stages:
                    batches = learning.batches(parts[stage], settings, meta, 'cpu', shuffle=False)
                    counts = torch.zeros(len(tr.HORIZONS), dtype=torch.long)
                    for x, y, _ in batches:
                        if stage == 'train':
                            self.assertTrue((x == x[:, :1]).all())
                        counts += (y >= 0).sum(0)
                    self.assertEqual(counts.tolist(), [2*((length-h)//5) for h in tr.HORIZONS])

    def test_network_stops_and_restores_the_best_validation_epoch(self):
        cfg = tr.settings(dict(self.config, architecture='Logit', patience=2, epochs=6), 5)
        meta = dict(samples=8, labelCounts=[[8, 0, 0]]*4)
        x = torch.linspace(-1., 1., 8*12*2).reshape(8, 12, 2)
        y = torch.zeros((8, 4), dtype=torch.long)
        snapshots = []

        def measure(model, *args, **kwargs):
            snapshots.append({k: v.detach().clone() for k, v in model.state_dict().items()})
            return [1., .9, .91, .92][len(snapshots)-1]

        with patch('learning.batches', return_value=[(x, y, None)]), patch('learning.measure', side_effect=measure):
            _, weights, info = learning._network(dict(train=[1], validation=[2]), cfg, meta, 'cpu',
                                                  lambda *_: None, None)
        self.assertEqual((info['bestEpoch'], len(info['losses'])), (2, 4))
        for k, value in weights.items():
            torch.testing.assert_close(value, snapshots[1][k])

    def test_adapted_weights_only_apply_to_selected_ticker(self):
        cfg = tr.settings(dict(self.config, architecture='Logit', adapt='LINK'), 5)
        model = learning.build(cfg)
        hs = tr.HORIZONS
        columns = [dict(name=k, mean=0., std=1.) for k in cfg['features']]
        meta = dict(horizons=hs, columns=columns, temperature=[1.]*len(hs),
                    adaptation=dict(temperature=[1.]*len(hs)))
        weights = {k: torch.zeros_like(v) for k, v in model.state_dict().items()}
        adapted = {k: v.clone() for k, v in weights.items()}
        adapted['1.net.1.bias'][::3] = 4.
        package = dict(record=dict(config=cfg, meta=meta), weights=weights, adapted=adapted)
        block = np.ones(288, 'f'), np.ones(288, bool), np.ones((299, 2), 'f')
        with patch('backtest.h5py.File', return_value=nullcontext({})), patch('backtest.tr.market', return_value=block), \
                patch('torch.cuda.is_available', return_value=False):
            data = backtest.predict(None, SYMBOLS, self.test, package, None)
        self.assertTrue((data['prob'][:, :, 0, 0] > .95).all())
        np.testing.assert_allclose(data['prob'][:, :, 1], 1/3)

    def test_selected_horizon_thresholds_ties_and_limit(self):
        prices = np.full((9, 1), 100., 'f')
        scores = np.array([[.45, .4, .15]] + [[.35, .45, .2]]*6 + [[.45, .1, .45], [.1, .2, .7]], 'f')
        flat = np.broadcast_to(np.array([.2, .6, .2], 'f'), scores.shape)
        data = dict(times=(1+np.arange(9)*5)*MIN, symbols=['LINK'], prices=prices,
                    liquid=prices > 0, prob=np.stack([flat, scores])[:, :, None, :],
                    horizons=[120, 30], margin=20)
        self.assertEqual(backtest.replay(data, 120, self.test)['trades'], [])
        trade, = backtest.replay(data, 30, self.test)['trades']
        self.assertEqual((trade['entry'], trade['exit'], trade['reason']), (MIN, 31*MIN, 'Лимит времени'))
        self.assertAlmostEqual(trade['confidence'], .45)
        for invalid in (30., True, '30', 15):
            with self.assertRaises(ValueError):
                backtest.replay(data, invalid, self.test)
