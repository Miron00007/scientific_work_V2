import json
from io import BytesIO
from pathlib import Path
from contextlib import closing
from datetime import datetime, timezone
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from prospective import cli, live
from prospective import model as fit
from prospective import portfolio as sim
from models import tabular_window


DAY, MIN, STEP = sim.DAY, sim.MIN, sim.STEP


def minutes(ts, prices=None):
    """Создаёт минутную историю."""
    p = np.full(len(ts), 100.) if prices is None else np.array(prices, dtype=float)
    return dict(timestamp=ts, open=p.copy(), high=p.copy(), low=p.copy(), close=p.copy(),
                volume=np.ones(len(ts)))


class PaperExecutionTest(unittest.TestCase):
    """Виртуальное исполнение."""
    def test_strict_delay_shared_position_limits_and_double_touch(self):
        """Задержка, лимит позиций и двойное касание."""
        begin = 20 * DAY
        first = begin + 5 * MIN
        self.assertEqual(sim.entry_at(first + 58_000), first + 2 * MIN)
        self.assertEqual(sim.entry_at(first + 58_000, stress=True), first + 3 * MIN)
        candles = minutes(begin + np.arange(-3, 750) * MIN)
        candles['high'][10], candles['low'][10] = 105., 95.
        candles['high'][30], candles['low'][30] = 105., 95.
        asset = sim.MinuteBars('ALT', candles)
        signals = [
            sim.Signal(first, first + 58_000, 'ALT', 0., (1., 1., 1., 1.)),
            sim.Signal(first + STEP, first + STEP + 10_000, 'ALT', 0., (-1., -1., -1., -1.)),
            sim.Signal(first + 2 * STEP, first + 2 * STEP + 10_000, 'ALT', 0., (1., 1., 1., 1.)),
        ]
        daily, horizon, fills, skips = sim.replay(signals, lambda _: asset, begin, begin + 2 * DAY)
        self.assertEqual(len(fills), 8)
        self.assertEqual(skips, dict(risk=4, no_fill=0))
        self.assertTrue(all(f['double_touch'] for f in fills))
        self.assertEqual([f['entry'] for f in fills[:4]], [first + 2 * MIN] * 4)
        self.assertLess(daily[0, 1], 0.)
        self.assertLess(daily[0, 2], 0.)
        np.testing.assert_allclose(daily[:, 0], horizon.sum(axis=1))
        np.testing.assert_array_equal(daily[1], 0.)

    def test_gaps_do_not_erase_early_exit_or_allow_open_trade_to_disappear(self):
        """Ранний выход и пробелы истории."""
        start = 10 * MIN
        ts = np.r_[np.arange(12), np.arange(13, 30)] * MIN
        data = minutes(ts)
        with self.assertRaisesRegex(sim.MarketGap, 'interrupted path'):
            sim.MinuteBars('A', data).path(start, start, 30)
        data['open'][11] = data['high'][11] = data['close'][11] = 110.
        result = sim.MinuteBars('A', data).path(start, start, 30)
        self.assertEqual(result[2:], (11 * MIN, True, False))
        self.assertAlmostEqual(result[1], .1)

    def test_midnight_gap_mark_and_full_carry(self):
        """Переоценка через полночь."""
        ts = DAY + np.arange(-5, 5) * MIN
        raw = minutes(ts, [100, 100, 100, 100, 101, 105, 105, 105, 105, 105])
        asset = sim.MinuteBars('ALT', raw)
        daily = np.zeros(2)
        sim.book(daily, 0, asset, DAY - 2 * MIN, DAY, True, 100., 105., sim.SIZE, sim.SPREAD)
        before = .01 - sim.TAKER - sim.SPREAD / 2 - sim.FUNDING * 2 / 480
        after = .04 - sim.TAKER * 1.05 - sim.SPREAD / 2
        np.testing.assert_allclose(daily, sim.SIZE * np.array([before, after]), atol=1e-14)


class InferenceTest(unittest.TestCase):
    """Прогнозы зарегистрированной модели."""
    def test_final_fit_requires_two_calendar_years_of_history(self):
        """Два полных года для обучения."""
        begin = int(datetime(2024, 12, 3, 20, 20, tzinfo=timezone.utc).timestamp() * 1000)
        end = int(datetime(2026, 12, 3, 20, 20, tzinfo=timezone.utc).timestamp() * 1000)
        with patch.object(fit.ds, 'bar_bounds', return_value=(begin - STEP, end)):
            self.assertEqual(fit.final_training_window('fixture', ['BTC', 'ALT']), (begin, end))
        with patch.object(fit.ds, 'bar_bounds', return_value=(begin + STEP, end)):
            with self.assertRaisesRegex(ValueError, 'двух календарных лет'):
                fit.final_training_window('fixture', ['BTC', 'ALT'])

    def test_existing_tabular_arithmetic_remains_exact(self):
        """Точность табличных расчётов."""
        x = np.random.default_rng(42).standard_normal((48, 9)).astype(np.float32)
        mask = np.array([0, 3, 5, 6])
        current = x[:, mask]
        expected = np.concatenate((x[-1], current[-12:].mean(0), current.mean(0), current.std(0)))
        np.testing.assert_array_equal(tabular_window(x, mask), expected)

    def test_common_block_draws_and_joint_decisions(self):
        """Общие блоки для совместной оценки."""
        series = np.linspace(-.001, .001, 60)
        values = np.column_stack((series, series, -series, series * 0))
        result = sim.joint_interval(values, 7, draws=2048)
        self.assertEqual(result['net'], result['vs_long'])
        np.testing.assert_allclose(result['vs_short'], [-v for v in reversed(result['net'])], atol=1e-14)
        self.assertEqual(result['vs_btc'], [0., 0., 0.])
        days, plan = sim.plan_days([.25 * values[:20], .25 * values[20:40], .25 * values[40:]])
        self.assertGreaterEqual(days, 180)
        self.assertGreaterEqual(plan['power_at_design_margin'], sim.POWER)
        days, plan = sim.plan_days([10 * values[:20], 10 * values[20:40], 10 * values[40:]])
        self.assertEqual(days, sim.MAX_TEST_DAYS)
        self.assertGreater(plan['required_days'], days)
        self.assertGreater(plan['detectable_margin'], sim.POWER_MARGIN)
        self.assertLess(plan['power_at_design_margin'], sim.POWER)
        strong = {k: [.001, .002, .003] for k in sim.PRIMARY}
        self.assertEqual(sim.decision(strong, .001, 0., True), 'next_test')
        self.assertEqual(sim.decision(strong, -.001, 0., True), 'open')
        self.assertEqual(sim.decision(strong, .001, .2, True), 'open')
        weak = dict(strong, vs_short=[-.003, -.002, -.001])
        self.assertEqual(sim.decision(weak, .001, 0., True), 'reject')
        self.assertEqual(sim.decision(weak, .001, 0., False), 'open')


class FakeModel:
    """Подмена модели."""
    def predict(self, x):
        """Возвращает фиксированный прогноз."""
        return np.tile([.1, .2, .7], (len(x), len(sim.HORIZONS), 1))


class FakeMarket:
    """Подмена рынка."""
    def __init__(self, close):
        """Создаёт тестовый рынок."""
        self.close = close

    def check_clock(self):
        """Имитирует сверку часов."""
        pass

    def active_symbols(self, whitelist):
        """Возвращает список контрактов."""
        return {name: 0 for name in whitelist}, self.close - 1

    def klines(self, symbol, begin, end):
        """Возвращает заданные свечи."""
        data = np.zeros((end - begin) // STEP, dtype=live.KLINE_DTYPE)
        ts = np.arange(begin, end, STEP)
        k = (ts - self.close) / STEP
        p = 100 * np.exp(.00002 * k + .0005 * np.maximum(k + 288, 0)) + .005 * np.sin(k)
        data['timestamp'] = ts
        for key in ('open', 'high', 'low', 'close'):
            data[key] = p
        data['volume'] = 1.
        data['turnover'] = np.where(k >= -288, 20., 1.)
        for key in ('oi', 'pi', 'lsp'):
            data[key] = np.nan
        return data, self.close + 1_000


class JournalTest(unittest.TestCase):
    """Журнал решений."""
    def test_public_api_retries_transient_failures(self):
        """Повтор временно недоступного запроса."""
        limited = BytesIO(b'{"retCode":10006,"retMsg":"Too many visits"}')
        ok = BytesIO(b'{"retCode":0,"result":{"list":[]}}')
        with patch.object(live, 'urlopen', side_effect=[TimeoutError(), limited, ok]) as opened, \
                patch.object(live.time, 'sleep'):
            response, received = live.Bybit().get('kline')
        self.assertEqual(opened.call_count, 3)
        self.assertEqual(response['retCode'], 0)
        self.assertGreater(received, 0)

    def test_collect_scores_using_only_closed_bars_and_check_timestamps(self):
        """Только закрытые свечи и контроль времени."""
        close = 20 * DAY
        source = FakeMarket(close)
        norm = {key: (0., 1.) for key in fit.FAST + fit.STATIC}
        collector = live.Collector(source, FakeModel(), norm, {'BTC', 'ALT'}, clock=lambda: close + 2_000)
        collector.refresh_pool(close)
        collector.update(close, warm=True)
        row = collector.observe(close)
        self.assertEqual(row['errors'], {})
        self.assertEqual(row['rank'], ['ALT'])
        self.assertEqual(row['first_entry'], close + MIN)
        self.assertEqual(row['rows'][0]['decision'], 'scored')
        self.assertEqual(row['rows'][0]['sides'], [1, 1, 1, 1])
        self.assertTrue(fit.EXCLUDED.isdisjoint(fit.FAST + fit.STATIC))
        self.assertEqual(collector.history['ALT']['timestamp'][-1], close - STEP)
        late = live.Collector(source, FakeModel(), norm, {'BTC', 'ALT'},
                              clock=lambda: close + sim.DEADLINE + 1)
        self.assertIn('deadline', late.observe(close)['errors'])
        self.assertEqual(late.observe(close)['rows'], [])

    def test_registration_is_immutable_and_report_waits_for_fixed_end(self):
        """Неизменность регистрации и срок отчёта."""
        clock = 20 * DAY
        with TemporaryDirectory() as folder, patch.object(live, 'now_ms', return_value=clock), \
                patch.object(fit, 'provenance', return_value='research'), \
                patch.object(fit, 'train_and_plan', return_value=({'model': 'mock'}, 180, {})), \
                patch.object(cli.u, 'read_symbols', return_value=['ALT']):
            run = Path(folder) / 'registered'
            path = Path(folder) / 'source.h5'
            with self.assertRaisesRegex(ValueError, 'будущей полуночью'):
                cli.register(run, path, path, start=clock)
            spec = cli.register(run, path, path)
            self.assertEqual(spec['begin'], clock + DAY)
            self.assertEqual(spec['end'], clock + 181 * DAY)
            self.assertEqual(cli.load(run)['checkpoint'], spec['checkpoint'])
            with self.assertRaises(FileExistsError):
                cli.register(run, path, path)
            self.assertEqual(cli.report(run, spec)['decision'], 'pending')
            self.assertFalse((run / 'report.json').exists())

            expected = spec['begin']
            batch = dict(close=expected, ready=expected + 2_000,
                         first_entry=expected + MIN, universe_received=expected,
                         pool={'BTC': 0, 'ALT': 0}, rank=['ALT'], errors={},
                         received={'BTC': expected + 1, 'ALT': expected + 2},
                         rows=[dict(symbol='ALT', decision='no_event')])
            with closing(cli.connect(run)) as db:
                self.assertTrue(cli.append(db, batch))
                self.assertFalse(cli.append(db, dict(batch, ready=expected + 90_000)))
            with patch.object(live, 'now_ms', return_value=spec['end']):
                result = cli.report(run, spec)
                self.assertEqual(result['decision'], 'open')
                self.assertEqual(result['quality']['valid'], 1)
                self.assertNotIn('intervals', result)
            path = run / 'manifest.json'
            path.write_text(json.dumps(dict(spec, begin=17)), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'другому манифесту'):
                cli.load(run)

    def test_closed_window_reaches_portfolio_and_final_report(self):
        """Прохождение окна до итогового отчёта."""
        begin = 20 * DAY
        end = begin + 16 * DAY
        signal = sim.Signal(begin, begin + 10_000, 'ALT', .5, (1., 0., 0., 0.))
        data = minutes(begin + np.arange(-3, 780) * MIN)
        market = {name: sim.MinuteBars(name, data) for name in ('ALT', 'BTC')}

        class FixtureMarket:
            """Рынок из тестовых данных."""
            sources = {'ALT': 'fixture'}

            def __init__(self, _begin, _end):
                """Задаёт границы периода."""
                pass

            def __call__(self, name):
                """Читает данные инструмента."""
                return market[name]

            def check_versions(self):
                """Имитирует проверку версий."""
                pass

        with TemporaryDirectory() as folder, patch.object(live, 'now_ms', return_value=end), \
                patch.object(cli, 'quality', return_value=({'coverage': 1.}, [signal])), \
                patch.object(cli, 'TxtMarket', FixtureMarket):
            run = Path(folder)
            (run / 'manifest.json').write_text('{}', encoding='utf-8')
            result = cli.report(run, dict(begin=begin, end=end))
            self.assertEqual(len(result['daily']), 16)
            self.assertEqual(len(result['trades']), 1)
            self.assertEqual(result['trades'][0]['entry'], begin + MIN)
            self.assertEqual(result['stress_fills'], 1)
            self.assertEqual(result['random_entries']['fills'], 1)
            self.assertEqual(set(result['intervals']), set(sim.BLOCK_DAYS))
            self.assertEqual(result['decision'], 'reject')
            self.assertEqual(json.loads((run / 'report.json').read_bytes())['decision'], 'reject')


if __name__ == '__main__':
    unittest.main()
