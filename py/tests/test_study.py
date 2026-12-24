"""Регрессии для сравнения моделей на одной временной сетке."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from execution import DAY, MIN
from study.benchmark import errors, masks, score, select, summarize
from study.estimators import NEURAL, Trial, grid, network, normalize
from study.panel import COLUMNS, EXTRA, sequences, windows
from study.report import compact, effects


class StudyTest(unittest.TestCase):
    """Проверяет доступность данных, выбор кандидатов и размерности регрессоров."""

    def test_calendar(self):
        """Отделяет будущие решения от обучения и оставляет сутки после метки."""
        periods = windows(800 * DAY + MIN)
        self.assertEqual(len(periods), 8)
        self.assertEqual(periods[-1].end, 800 * DAY)
        for left, right in zip(periods, periods[1:]):
            self.assertEqual(left.end, right.begin)
        w = periods[0]
        last = np.array([w.fit_end, w.fit_end + 1, w.begin + 122 * MIN, w.end + 1])
        train, test = masks(last - 122 * MIN, last, w, 180)
        np.testing.assert_array_equal(train, [True, False, False, False])
        np.testing.assert_array_equal(test, [False, False, True, False])

    def test_closed_bars_and_delay(self):
        """Будущие свечи не влияют на входы, позиционирование отстаёт на три бара."""
        values = np.arange(1., 401.)
        group = {c: values.copy() for c in (*COLUMNS, 'close', 'volume')}
        group['timestamp'] = np.arange(400) * 5 * MIN
        decision = np.array([350 * 5 * MIN])
        original = sequences(group, decision)
        for name in EXTRA:
            self.assertEqual(original[0, -1, COLUMNS.index(name)], 347)
        for key in group:
            if key != 'timestamp':
                group[key][350:] *= 100
        np.testing.assert_allclose(sequences(group, decision), original)

    def test_normalization(self):
        """Заменяет пропуск центром обучения и не масштабирует по проверке."""
        x = np.array([[[1., 1.], [3., 3.]], [[20., np.nan], [3., 1.]]], dtype='f')
        scaled = normalize(x, np.array([True, False]))
        np.testing.assert_allclose(scaled, [[[-1, -1], [1, 1]], [[8, 0], [1, -1]]])

    def test_shapes(self):
        """Любая сеть выдаёт одно число на событие даже для короткого окна."""
        self.assertEqual(len(set(grid())), len(list(grid())))
        for family in NEURAL:
            x = torch.zeros((2, 48) if family == 'MLP' else (2, 12, 12))
            for regularized in (False, True):
                t = Trial(family, bars=12, size=12, regularized=regularized)
                with self.subTest(family=family, regularized=regularized):
                    self.assertEqual(tuple(network(t, x.shape).eval()(x).shape), (2, 1))

    def test_selection(self):
        """Редкие сделки не дают допуска, ничью решает стресс."""
        rows = [dict(id=i, family='Ridge', total=dict(daily=daily, stress=i),
                     folds=[dict(count=count)]) for i, (daily, count) in enumerate([(10, 29), (1, 40), (1, 30)])]
        self.assertEqual(select(rows), [2])

    def test_errors(self):
        """Ошибки направления исключают нулевые движения и неоднозначные метки."""
        r = errors(np.array([-1., 0., 4., 1.]), np.array([1., 0., np.nan, 2.]))
        self.assertEqual(r, dict(n=3, absolute=3., squared=5., moving=2, wrong=1))
        with self.assertRaises(ValueError):
            errors(np.ones((3, 1)), np.ones(3))

    def test_pooled_errors_and_empty_denominators(self):
        def part(pred, target):
            return dict(days=[0.], count=0, gross=0., long=0, wins=0, stress=0., base=0.,
                        **errors(pred, target))
        blank = part([1.], [np.nan])
        flat = part([1.], [0.])
        stats = summarize([blank])
        self.assertIsNone(stats['mae'])
        self.assertIsNone(stats['rmse'])
        self.assertIsNone(summarize([flat])['wrong'])
        self.assertIsNone(compact(dict(total=stats, folds=[blank]), False)['folds'][0]['wrong'])
        stats = summarize([blank, flat, part([0., 4.], [2., 4.])])
        self.assertEqual(stats['mae'], 1.)
        self.assertAlmostEqual(stats['rmse'], np.sqrt(5/3))
        self.assertEqual(stats['wrong'], 50.)

    def test_cost_reconciliation(self):
        events = dict(time=np.array([0]), symbol=np.array(['X']))
        trades = pd.DataFrame([dict(gross_usdt=3., fee_usdt=.2, spread_impact_usdt=.3,
                                    funding_usdt=.1, net_usdt=2.4, side=1, symbol='X')])
        run = SimpleNamespace(status=np.array(['filled']), trades=trades, daily=np.array([2.4]))
        args = (windows(800 * DAY)[0], events, dict(base=None, stress=None), [1], [1.])
        with patch('study.benchmark.replay', return_value=run):
            self.assertEqual(score(*args)['stress'], 2.4)
            for fee in (np.nan, .1):
                trades.loc[0, 'fee_usdt'] = fee
                with self.assertRaises(ArithmeticError):
                    score(*args)

    def test_regularization_is_a_separate_paired_change(self):
        rows = [dict(**vars(t), threshold=20, total=dict(daily=float(t.regularized), mae=10.))
                for t in grid()]
        by_axis = effects(rows)
        matched, = [e for e in by_axis if e['axis'] == 'regularized']
        self.assertEqual(matched['pairs'], sum(t.regularized for t in grid()))
        self.assertEqual(matched['daily'], 1.)
        self.assertTrue(all(e['daily'] == 0 for e in by_axis if e is not matched))

    def test_matched_effect(self):
        """При сравнении длины все остальные настройки должны совпадать."""
        rows = [dict(**vars(Trial('Ridge', bars=b)), threshold=20,
                     total=dict(daily=p, mae=5.)) for b, p in [(12, 4.), (48, 1.)]]
        self.assertEqual(effects(rows)[0]['daily'], 3.)

