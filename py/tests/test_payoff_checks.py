from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from checks.payoff_checks import (DAY, MIN, Ledger, MatchSpec, compare_timing, direction_control, read_ledger, verify)

BEGIN = 1_800_000_000_000


def ledger():
    """Один день, две сопоставимые альтернативы и одна выбранная сделка."""
    begin = BEGIN // DAY * DAY
    close = begin + np.array([10, 15, 20]) * MIN
    event = pd.DataFrame(dict(fold=0, event_id=[1, 2, 3], symbol='H', close_ms=close,
                              sigma=.01, to_24h_log=7., features_ready=True, hype_ret=.12))
    rules = dict(horizon=3, feed_delay_ms=45_000, latency_ms=2_000, extra_minutes=0,
                 max_notional=1_000.)
    for scenario, delay in [('base', 1), ('stress', 2)]:
        event = event.assign(**{f'{scenario}_entry_ms': close + delay * MIN,
                                f'{scenario}_exit_ms': close + (delay + 3) * MIN,
                                f'{scenario}_outcome': 'timeout', f'{scenario}_requested_usdt': 1000.,
                                f'{scenario}_possible_fill_usdt': [1000., 0., 1000.],
                                f'{scenario}_net_long_bps': [25., 0., 15.],
                                f'{scenario}_net_short_bps': [-55., 0., -45.]})
    decision = event[['fold', 'event_id']].assign(policy='logreg', direction=[0, 0, -1],
                                                status=['abstain', 'abstain', 'filled'])
    trade = dict(symbol='H', fold=0, event_id=3, policy='logreg', decision_ms=int(close[-1]),
                 side=-1, requested_usdt=1000., notional_usdt=1000., gross_usdt=-3.,
                 fee_usdt=1., spread_impact_usdt=.4, funding_usdt=.1, net_usdt=-4.5,
                 exit_reason='timeout')
    trades = pd.DataFrame([dict(trade, scenario=s, entry_ms=int(close[-1]+d*MIN),
                                exit_ms=int(close[-1]+(d+3)*MIN))
                           for s, d in [('base', 1), ('stress', 2)]])
    daily = pd.DataFrame([dict(fold=0, policy='logreg', scenario=s, day_ms=begin, net_usdt=-4.5)
                          for s in ('base', 'stress')])
    summary = daily.drop(columns='day_ms').assign(fills=1, days=1, bps_per_day=-.45, same_entries_long_usdt=1.5)
    meta = dict(windows=[dict(fold=0, fit_end=begin, begin=begin, end=begin+DAY)],
                portfolio=dict(starting_capital=100_000., gross_limit=.25, attempts_per_day=15),
                baseline=rules, stress=dict(rules, extra_minutes=1), snapshot_sha256='a'*64)
    return Ledger(meta, event, pd.concat([decision.assign(scenario=s) for s in ('base', 'stress')]),
                  trades, daily, summary)


class PayoffChecksTest(unittest.TestCase):
    """Сверка журналов."""
    def test_exact_direction_control_and_low_liquidity_alternative(self):
        """Контроль направления и нехватки оборота."""
        data = ledger()
        direction = direction_control(data, 'logreg', 'base')
        self.assertAlmostEqual(direction['model_usdt'].sum(), -4.5)
        self.assertAlmostEqual(direction['long_usdt'].sum(), 1.5)
        self.assertAlmostEqual(direction['short_usdt'].sum(), -4.5)

        pairs = compare_timing(data, 'logreg', 'base', MatchSpec())
        self.assertEqual(pairs[['event_id', 'control_id']].to_numpy().tolist(), [[3, 2]])
        self.assertEqual(pairs['control_notional_usdt'].tolist(), [0.])
        self.assertAlmostEqual(pairs['entry_long_bps'].iloc[0], 15.)
        self.assertEqual(pairs['control_long_bps'].tolist(), [0.])

    def test_matching_ignores_outcomes_and_never_uses_a_later_event(self):
        """Сопоставление без знания исходов."""
        data = ledger()
        data.events.loc[data.events.event_id == 2, 'base_net_long_bps'] = np.nan
        control = data.events.iloc[[0]].assign(event_id=4, close_ms=int(data.events.close_ms.max()) + MIN)
        data.events.loc[len(data.events)] = control.iloc[0]
        data.decisions.loc[len(data.decisions)] = dict(fold=0, event_id=4, policy='logreg',
                                                      scenario='base', direction=0, status='abstain')
        pairs = compare_timing(data, 'logreg', 'base', MatchSpec())
        self.assertEqual(pairs.control_id.tolist(), [2])
        self.assertTrue(np.isnan(pairs.control_long_bps.iloc[0]))

    def test_ledger_verifies_the_same_trade_and_rejects_a_shifted_entry(self):
        """Обнаружение смещённого входа."""
        data = ledger()
        self.assertEqual(verify(data)['сделок'], 2)
        data.trades.loc[0, 'entry_ms'] += MIN
        with self.assertRaisesRegex(ValueError, 'вход'):
            verify(data)

    def test_ledger_rejects_a_missing_utc_day(self):
        """Обнаружение пропуска суток."""
        data = ledger()
        data = replace(data, daily=data.daily.drop(index=0))
        with self.assertRaisesRegex(ValueError, 'календар'):
            verify(data)

    def test_existing_run_with_no_fills_is_valid(self):
        """Серия без сделок остаётся валидной."""
        data = ledger()
        with TemporaryDirectory() as folder:
            path = Path(folder)
            (path / 'manifest.json').write_text(json.dumps(data.manifest), encoding='utf8')
            data.events.to_csv(path / 'events.csv.gz', index=False)
            data.decisions.assign(direction=0, status='abstain').to_csv(path / 'decisions.csv.gz', index=False)
            pd.DataFrame(columns=['policy', 'scenario', 'symbol', 'net_usdt']).to_csv(
                path / 'trades.csv.gz', index=False)
            data.daily.assign(net_usdt=0.).to_csv(path / 'daily.csv.gz', index=False)
            data.summary.assign(fills=0, net_usdt=0., bps_per_day=0., same_entries_long_usdt=0.).to_json(
                path / 'summary.json', orient='records')
            self.assertEqual(verify(read_ledger(path))['сделок'], 0)
