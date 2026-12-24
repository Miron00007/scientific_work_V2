"""Синтетические проверки причинности и временны́х масштабов входов."""
import unittest

import numpy as np
import pandas as pd

import inputs
from features import PRICE_CYCLE


def bars(tf=1, minutes=3000, log_price=None):
    t = np.arange(tf, minutes+1, tf)
    if log_price is None:
        log_price = lambda x: 2 + .01*np.cos(x/27) + .002*np.sin(x/11)
    close = np.exp(log_price(t))
    return pd.DataFrame(dict(timestamp=(t-tf)*60_000, open=np.r_[close[0], close[:-1]],
                             high=1.01*close, low=.99*close, close=close,
                             volume=np.ones(len(t)), turnover=close, oi=100.+t, pi=t/10000, lsp=1.1))


class InputsTest(unittest.TestCase):
    def test_groups_and_feature_order(self):
        codes = [k for group in inputs.GROUPS.values() for k in group]
        self.assertEqual(len(set(codes)), len(codes))
        self.assertEqual(set(codes), set(inputs.HELP))
        self.assertEqual(set(codes), set(inputs.FEATURES))
        self.assertTrue(set(inputs.BASE + list(PRICE_CYCLE)).issubset(inputs.CORE))
        frame = bars()
        matrix = inputs.compute(frame, 1, inputs.CORE)
        self.assertEqual(matrix.dtype, np.float32)
        subset = inputs.CORE[::-3]
        check = matrix[:, [inputs.CORE.index(k) for k in subset]]
        np.testing.assert_array_equal(inputs.compute(frame, 1, subset), check)

    def test_future_changes_never_revise_inputs(self):
        for tf in (1, 5):
            with self.subTest(tf=tf):
                frame = bars(tf)
                initial = frame.copy()
                btc = frame.close.to_numpy().copy() + .5
                cols = list(inputs.FEATURES)
                expected = inputs.compute(frame, tf, cols, btc)
                pd.testing.assert_frame_equal(frame, initial)
                n = len(frame) - 25
                frame.loc[n:, frame.columns != 'timestamp'] *= 1.7
                btc[n:] *= 2.
                actual = inputs.compute(frame, tf, cols, btc)
                np.testing.assert_array_equal(expected[:n], actual[:n])

    def test_harmonic_phase_and_amplitude_against_known_price(self):
        for period in (30, 60, 120, 360):
            cols = [f'cycle_{period}_{k}' for k in ('sin', 'cos', 'amp')]
            for tf in (1, 5):
                with self.subTest(period=period, tf=tf):
                    def angle(t):
                        return 2*np.pi*t/period + .37

                    frame = bars(tf, log_price=lambda t: 1.2 + t*.00003 + .02*np.cos(angle(t)))
                    values = inputs.compute(frame, tf, cols)
                    warmup = 2*period//tf
                    self.assertTrue(np.isnan(values[:warmup]).all())
                    t = np.arange(tf, 3001, tf)[warmup:]
                    np.testing.assert_allclose(values[warmup:, 0], np.sin(angle(t)), atol=1e-6)
                    np.testing.assert_allclose(values[warmup:, 1], np.cos(angle(t)), atol=1e-6)
                    np.testing.assert_allclose(values[warmup:, 2], 200, atol=1e-5)

    def test_price_levels_and_calendar_match_at_identical_closes(self):
        cols = list(PRICE_CYCLE) + ['day_sin', 'day_cos', 'week_sin', 'week_cos']
        one = inputs.compute(bars(), 1, cols)[4::5]
        five = inputs.compute(bars(5), 5, cols)
        np.testing.assert_array_equal(one, five)
        frame = bars()
        frame.loc[0, 'close'] = .24229
        levels = inputs.compute(frame, 1, list(PRICE_CYCLE))[0]
        angle = 2*np.pi*np.array([.2, .22, .422, .2422])
        np.testing.assert_allclose(levels[::2], np.sin(angle), atol=1e-6)
        np.testing.assert_allclose(levels[1::2], np.cos(angle), atol=1e-6)

    def test_trend_and_flat_regimes(self):
        cols = ['slope_60', 'efficiency_60', 'cycle_60_sin', 'cycle_60_cos', 'cycle_60_amp']
        for tf in (1, 5):
            trend = bars(tf, log_price=lambda t: 2-.0001*t)
            x = inputs.compute(trend, tf, cols)[120//tf:]
            np.testing.assert_allclose(x[:, 0], -60, atol=.0001)
            np.testing.assert_allclose(x[:, 1], 1)
            np.testing.assert_allclose(x[:, 2:], 0, atol=1e-6)
            flat = bars(tf, log_price=lambda t: np.zeros_like(t))
            y = inputs.compute(flat, tf, cols)[120//tf:]
            np.testing.assert_array_equal(y, 0)

    def test_rejects_bad_grid_or_missing_context(self):
        frame = bars()
        for codes in (['beta'], [], ['unknown'], ['pi', 'pi']):
            with self.assertRaises(ValueError):
                inputs.compute(frame, 1, codes)
        with self.assertRaises(ValueError):
            inputs.compute(frame.drop(20), 1, inputs.BASE)
        with self.assertRaises(ValueError):
            inputs.compute(frame, 5, inputs.BASE)
        with self.assertRaises(ValueError):
            inputs.compute(frame, 1, ['rs_24h'], btc=np.ones(3))

    def test_missing_positioning_and_chunk_alignment(self):
        frame = bars(1, minutes=15*1440)
        frame.loc[len(frame)-1, ['oi', 'pi', 'lsp']] = np.nan
        cols = inputs.CORE + ['oi_miss', 'pi_miss', 'lsp_miss', 'oi_chg_24h', 'pi', 'lsp_log']
        whole = inputs.compute(frame, 1, cols)
        chunk = inputs.compute(frame.iloc[477:], 1, cols)
        np.testing.assert_array_equal(whole[-1, -6:-3], 1)
        self.assertTrue(np.isnan(whole[-1, -3:]).all())
        np.testing.assert_allclose(whole[-1440:], chunk[-1440:], atol=1e-5, equal_nan=True)
