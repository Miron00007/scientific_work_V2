"""Синтетические проверки многомонетного счёта, без биржевых данных."""
import json
import math
import unittest

import numpy as np

from execution import MIN
from portfolio import evaluate


LONG, SHORT, FLAT = [.1, .2, .7], [.7, .2, .1], [.2, .6, .2]
STRONG = [.06, .04, .9]


class PortfolioTest(unittest.TestCase):
    def simulate(self, prices, prob, *, liquid=None, horizon=15, tf=5, **changes):
        p = np.array(prices, np.float32)
        times = (1 + tf*np.arange(len(p)))*MIN
        symbols = list('ABC'[:p.shape[1]])
        test = dict(entry=.45, exit=.35, amount=1000, fee=0, spread=0, funding=0,
                    slots=1, take=0, stop=0, side='both', sizing='fixed', minimum=200)
        prob = np.array(prob, np.float32)
        liquid = np.isfinite(p) if liquid is None else np.array(liquid, bool)
        result = evaluate(times, symbols, p, liquid, prob, horizon, test | changes, 10)
        json.dumps(result, allow_nan=False)
        return result

    def test_excluding_leader_reallocates_vacant_slot(self):
        result = self.simulate([[100,100], [120,90]], [[STRONG,LONG], [FLAT,FLAT]])
        stats = result['stats']
        self.assertEqual(stats['bestSymbol'], 'A')
        self.assertAlmostEqual(stats['net'], 200.)
        self.assertAlmostEqual(stats['withoutBest'], 0.)
        self.assertAlmostEqual(stats['withoutSymbol'], -100.)

    def test_strongest_signals_share_one_account(self):
        result = self.simulate([[100, 100, 100], [100, 95, 105], [100, 104, 100]],
                               [[LONG, SHORT, STRONG]]*3, slots=2)
        self.assertEqual([t['symbol'] for t in result['trades']], ['A', 'C'])
        self.assertAlmostEqual(result['points'][1][1], 50.)
        self.assertAlmostEqual(result['stats']['drawdown'], 50.)
        self.assertEqual(result['stats']['symbols'], 3)
        self.assertEqual(result['stats']['long'], 2)

    def test_no_reversal_or_same_step_slot_reuse(self):
        r = self.simulate([[100, 100]]*5, [[SHORT, FLAT], [LONG, STRONG], [FLAT, LONG],
                                           [LONG, FLAT], [STRONG, LONG]])
        a, b = r['trades']
        self.assertEqual((a['symbol'], a['side'], a['exit'], a['reason']),
                         ('A', 'short', 6*MIN, 'Смена направления'))
        self.assertEqual((b['symbol'], b['entry'], b['exit'], b['reason']),
                         ('B', 11*MIN, 16*MIN, 'Снижение уверенности'))

    def test_turnover_does_not_change_ranking_or_allow_substitution(self):
        r = self.simulate([[100, 100]]*3, [[LONG, STRONG], [FLAT, FLAT], [FLAT, FLAT]],
                          liquid=[[1, 0], [1, 1], [1, 1]])
        self.assertEqual(r['stats']['noFill'], 1)
        self.assertEqual(r['trades'], [])
        self.assertIsNone(r['stats']['win'])

    def test_future_price_and_prediction_do_not_change_actions(self):
        a = self.simulate([[100], [102], [101], [102]], [[LONG], [LONG], [SHORT], [SHORT]])
        b = self.simulate([[100], [102], [101], [70]], [[LONG], [LONG], [SHORT], [LONG]])
        self.assertEqual(a['trades'], b['trades'])
        self.assertEqual(a['points'], b['points'])

    def test_fees_short_long_baseline_and_horizon(self):
        r = self.simulate([[100], [102], [98], [96], [99]], [[SHORT]]*5,
                          fee=5.5, spread=6, funding=2)
        s = r['stats']
        costs = .00055 * (1000+960) + .0006 * 1000 + .0002 * 1000 * 15/480
        self.assertAlmostEqual(s['costs'], costs)
        self.assertAlmostEqual(s['net'], 40-costs)
        self.assertAlmostEqual(s['baseline'], -40-costs)
        self.assertAlmostEqual(s['drawdown'], 20 + .85 + .2 * 5/480)
        self.assertAlmostEqual(s['withoutBest'], 0.)
        self.assertEqual(s['win'], 1.)
        self.assertEqual(r['trades'][0]['reason'], 'Лимит времени')
        self.assertEqual(r['points'][-1][1], s['net'])

    def test_unavailable_symbol_and_unfilled_final_exit_are_explicit(self):
        r = self.simulate([[100, np.nan], [98, 102], [99, 101], [np.nan, 100]],
                          [[LONG, FLAT], [FLAT, LONG], [FLAT, LONG], [FLAT, LONG]],
                          liquid=[[1, 0], [0, 1], [0, 1], [0, 1]], slots=2)
        a, b = r['trades']
        self.assertEqual((a['reason'], a['close']), ('Оценка без оборота', 99.))
        self.assertEqual(b['reason'], 'Конец проверки')
        self.assertEqual(r['stats']['forced'], 1)
        self.assertEqual(r['stats']['noFill'], 2)
        self.assertEqual(r['stats']['signals'], 6)

    def test_direction_and_threshold(self):
        p = [[100], [101], [102], [103], [104]]
        scores = np.array([[[.3, .26, .44]], [[.25, .3, .45]], [[.29, .36, .35]], [SHORT], [LONG]])
        for values, direction in [(scores, 'long'), (scores[:, :, ::-1], 'short')]:
            r = self.simulate(p, values)
            trade, = r['trades']
            self.assertEqual((trade['side'], trade['open'], trade['close']), (direction, 101., 103.))
            self.assertEqual(trade['amount'], 1000)
            self.assertAlmostEqual(trade['confidence'], .45)
            self.assertAlmostEqual(trade['exitConfidence'], .1)
            self.assertEqual(r['stats']['scored'], 2)
        self.assertEqual(self.simulate(p, scores, side='short')['trades'][0]['open'], 103.)

    def test_confidence_scale_and_zero_size(self):
        p = [[100], [110]]
        for conf, amount in [(.5, 200.), (.625, 400.), (.75, 600.), (1., 1000.)]:
            other = (1-conf)/2
            r = self.simulate(p, [[[other, other, conf]], [FLAT]], entry=.5, sizing='confidence')
            self.assertEqual(r['trades'][0]['amount'], amount)
            self.assertAlmostEqual(r['stats']['net'], .1*amount)
        r = self.simulate(p, [[[.2, .3, .5]], [FLAT]], entry=.5, sizing='confidence', minimum=0)
        self.assertEqual(r['trades'], [])
        self.assertEqual(r['stats']['noFill'], 0)
        r = self.simulate(p, [[[0., 0., 1.]], [FLAT]], entry=1., sizing='confidence', minimum=0)
        self.assertEqual(r['trades'][0]['amount'], 1000)
        self.assertEqual(self.simulate(p, [[[0., .5, .5]], [FLAT]], entry=.5)['trades'], [])

    def test_entry_notional_survives_new_estimates_and_sizes_all_costs(self):
        r = self.simulate([[100], [102], [98], [96]], [[[.75, .1, .15]], [STRONG[::-1]], [SHORT], [LONG]],
                          sizing='confidence', entry=.5, fee=5.5, spread=6, funding=2)
        s = r['stats']
        self.assertEqual(r['trades'][0]['amount'], 600)
        costs = .00055*(600+576) + .0006*600 + .0002*600*15/480
        self.assertAlmostEqual(s['costs'], costs)
        self.assertAlmostEqual(s['net'], 24-costs)
        self.assertAlmostEqual(s['baseline'], -24-costs)
        self.assertAlmostEqual(s['drawdown'], 12 + .51 + .12*5/480)
        self.assertAlmostEqual(r['points'][0][1], -.51)

    def test_different_sizes_and_replay_without_leader(self):
        first = [[0., 0., 1.], [.1, .15, .75], [.25, .25, .5]]
        r = self.simulate([[100]*3, [120,90,110]], [first, [FLAT]*3],
                          sizing='confidence', entry=.5, slots=2)
        self.assertEqual([t['amount'] for t in r['trades']], [1000, 600])
        self.assertAlmostEqual(r['stats']['net'], 140.)
        self.assertEqual(r['stats']['bestSymbol'], 'A')
        self.assertAlmostEqual(r['stats']['withoutSymbol'], -40.)

    def test_take_and_stop_on_observed_prices(self):
        for scores, target in [(LONG, 'Тейк-профит'), (SHORT, 'Стоп-лосс')]:
            r = self.simulate([[100], [100.1], [104]], [[scores]]*3, take=10, stop=10)
            trade, = r['trades']
            self.assertEqual((trade['exit'], trade['reason']), (6*MIN, target))

    def test_only_complete_liquid_labels_including_boundaries(self):
        r = self.simulate([[100], [100.1], [102], [99], [97]], [[FLAT], [LONG], [SHORT], [SHORT], [FLAT]],
                          liquid=[[1], [1], [1], [0], [1]], horizon=1, tf=1, entry=.8)
        s = r['stats']
        self.assertEqual((s['signals'], s['scored'], s['accuracy']), (5, 2, 1.))
        self.assertAlmostEqual(s['loss'], -math.log(.6*.7)/2)

    def test_bad_values_and_inconsistent_time(self):
        with self.assertRaises(ValueError):
            self.simulate([[100], [101]], [[LONG], [[0., np.nan, 1.]]])
        with self.assertRaises(ValueError):
            self.simulate([[100], [101]], [[LONG], [LONG]], tf=5, horizon=7)
        for bad in (-1, 1500, np.nan):
            with self.assertRaises(ValueError):
                self.simulate([[100], [110]], [[LONG], [LONG]], sizing='confidence', minimum=bad)
        with self.assertRaises(ValueError):
            self.simulate([[100], [110]], [[LONG], [LONG]], sizing='unknown')

