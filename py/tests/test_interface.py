"""Синтетические проверки сохранения версий, матрицы и календаря V2."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from io import StringIO
from csv import DictReader

from checks.paired import collect, write_csv

import numpy as np

from execution import MIN, DAY
from learning import save
from studio import Studio
from trading import defaults, settings, HORIZONS


class InterfaceTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.source = self.folder / 'example.h5'
        self.source.touch()
        symbols = [dict(name='AAA', first='2025-01-01', last='2026-10-20')]
        self.cfg, self.test = defaults(symbols)
        for obj in [patch('studio.tr.catalog', return_value=(symbols, 'demo')),
                    patch('studio.protected_start', return_value=(30000*DAY, [])),
                    patch.object(Studio, 'observe')]:
            obj.start()
            self.addCleanup(obj.stop)
        self.cfg = settings(self.cfg, 5)
        self.meta = dict(fingerprint='demo', horizons=HORIZONS)
        self.key = save(self.folder, self.cfg, self.test, {}, self.meta)['id']
        (self.folder / 'market-broken.pt').write_bytes(b'')
        self.app = Studio(self.source, self.folder)

    @patch('studio.backtest.predict')
    def test_matrix_reopens_and_keeps_detail_in_sync(self, predict):
        state = self.app.state()
        self.assertEqual(state['matrix'], {})
        self.assertEqual([m['id'] for m in state['models']], [self.key])
        self.assertEqual(state['skipped'], ['market-broken.pt'])
        predict.return_value = dict(times=np.arange(1,36,5)*MIN, symbols=['AAA'], margin=20,
                                    prices=np.arange(100,107, dtype='f')[:,None],
                                    liquid=np.ones((7,1), bool), horizons=HORIZONS,
                                    prob=np.tile(np.array([.1,.2,.7], 'f'), (4,7,1,1)))
        summary = self.app.evaluate(self.key, self.test)['results'][30]
        detail = self.app.evaluate(self.key, self.test, 30)
        self.assertEqual(summary, detail['stats'])
        self.assertEqual(summary['count'], 1)
        self.assertEqual(summary['bestSymbol'], 'AAA')
        self.assertAlmostEqual(summary['withoutSymbol'], 0.)
        strict = self.app.evaluate(self.key, dict(self.test, entry=.8))
        self.assertEqual(strict['results'][30]['count'], 0)
        self.assertEqual(predict.call_count, 1)
        reload = Studio(self.source, self.folder)
        self.assertEqual(reload.evaluate(self.key, self.test)['results']['30'], summary)
        self.assertEqual(predict.call_count, 1)
        reload.evaluate(self.key, dict(self.test, end='2026-10-18'))
        self.assertEqual(predict.call_count, 2)
        self.source.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            reload.evaluate(self.key, self.test)

    def test_protected_dates_and_adaptation(self):
        with patch('studio.protected_start', return_value=(0, [])), self.assertRaises(ValueError):
            self.app.evaluate(self.key, self.test)
        with self.assertRaises(ValueError):
            self.app.evaluate(self.key, dict(self.test, start=self.cfg['end']))
        tuned = save(self.folder, dict(self.cfg, adapt='AAA'), self.test, {},
                     dict(self.meta, adaptation=dict(end=self.test['start'])))
        self.app.refresh()
        with self.assertRaisesRegex(ValueError, 'дообучением'):
            self.app.evaluate(tuned['id'], self.test)
        with self.assertRaises(ValueError):
            self.app.evaluate('../outside', self.test)
        with self.assertRaises(ValueError):
            self.app.candles('AAA', 0, MIN)


    def test_favorite_round_trip(self):
        conditions = dict(self.test, entry=.55)
        self.app.favorite(self.key, 'Вариант', conditions)
        other = Studio(self.source, self.folder)
        self.assertEqual(other.state()['favorites'][self.key], dict(name='Вариант', test=conditions))
        other.favorite(self.key, '', conditions)
        self.assertEqual(Studio(self.source, self.folder).state()['favorites'], {})
        self.assertIn(self.key, other.records)

    @patch('studio.Thread')
    def test_training_grid(self, worker):
        sets = [dict(name='A', features=['ret_1']), dict(name='B', features=['ret_1','clv'])]
        cfg = dict(self.cfg, step=1)
        self.app.train(cfg, self.test, ['MLP','Boosting'], [1,5], sets)
        groups = worker.call_args.kwargs['args'][0]
        self.assertEqual(self.app.job['total'], 8)
        self.assertEqual([(g[0]['step'], g[0]['lookback']) for g in groups], [(1,60), (5,12)]*2)
        self.assertTrue(all(len(g) == 2 for g in groups))


    def test_published_rows_have_one_horizon_each(self):
        record = self.app.records[self.key]
        record['series'] = 'trial'
        record['meta'].update(samples=120, validation=40, calibration=15,
                              losses=[1., .9], bestEpoch=2, temperature=[1.] * 4)
        scores = {str(h): dict(count=1, net=h/10) for h in HORIZONS}
        state = self.app.state()
        state['matrix'] = {self.key:scores}
        stream = StringIO()
        write_csv(collect(state, {'trial'}, lambda _: self.fail('unexpected evaluation')), stream)
        stream.seek(0)
        rows = list(DictReader(stream))
        self.assertEqual([int(r['horizon']) for r in rows], HORIZONS)
        self.assertEqual([float(r['net']) for r in rows], [h/10 for h in HORIZONS])
        with self.assertRaises(ValueError):
            collect(state, {'other'}, None)
