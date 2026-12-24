"""Правила минутного исполнения для линейных бессрочных контрактов. Старый симулятор считает горизонты отдельно."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

import h5py
import numba
import numpy as np
import pandas as pd
from datasets import check_schema
from funding import cache_files
from presentation import progress

MIN = 60_000
EXECUTION_REVISION = 3
SIGNAL_THRESHOLD = .15
DAY = 1440 * MIN
TAKER = 0.00055
SPREAD = 0.0006       # сценарный спред и влияние на цену за полный оборот
FUNDING = 0.0002      # сценарный расход на funding за 8 часов в обе стороны


@dataclass(frozen=True)
class ExecutionSpec:
    """Сценарий исполнения на минутках с заданной задержкой и ограничением размера."""
    horizon: int
    feed_delay_ms: int = 45_000
    latency_ms: int = 2_000
    extra_minutes: int = 0
    taker: float = TAKER
    spread: float = SPREAD
    funding_per_8h: float = FUNDING
    max_notional: float = 1_000.
    participation: float = .10
    liquidity_lookback: int = 30

    def __post_init__(self):
        """Проверяет допустимость параметров при создании."""
        minutes = (self.horizon, self.liquidity_lookback)
        delays = (self.feed_delay_ms, self.latency_ms, self.extra_minutes)
        if (any(type(x) is not int or x <= 0 for x in minutes)
                or any(type(x) is not int or x < 0 for x in delays)
                or self.horizon > 1440 or not 0 < self.participation <= 1
                or not math.isfinite(self.max_notional) or self.max_notional <= 0
                or any(not math.isfinite(x) or x < 0 for x in (self.taker, self.spread, self.funding_per_8h))):
            raise ValueError('Некорректные параметры исполнения.')


def entry_ms(ready_ms, spec):
    """Начало первой минуты строго после готовности решения с учётом задержки."""
    return ((ready_ms + spec.latency_ms) // MIN + 1 + spec.extra_minutes) * MIN


@dataclass(frozen=True)
class TradePaths:
    """Хранит возможные исполнения и выплаты обеих сторон по каждому решению."""
    entry: np.ndarray
    exit: np.ndarray
    exit_at_open: np.ndarray
    reason: np.ndarray
    direction: np.ndarray
    requested: np.ndarray
    notional: np.ndarray
    entry_price: np.ndarray
    exit_price: np.ndarray
    midnight_mark: np.ndarray
    gross: np.ndarray
    fee: np.ndarray
    spread_impact: np.ndarray
    funding: np.ndarray
    net: np.ndarray

    def select(self, mask):
        """Отбирает одни и те же события во всех массивах исполнения."""
        return TradePaths(*(value[mask] for value in vars(self).values()))


@numba.njit
def _barrier_path(start, horizon, o, hi, lo, close, sigma, available_end=-1):
    """Находит первое касание барьера или цену закрытия по времени."""
    entry = o[start]
    b = min(.15, max(.02, 1.5 * sigma * np.sqrt(horizon)))
    upper, lower = entry * (1 + b), entry * (1 - b)
    mfe, mae = 0., 0.
    stop = start + horizon if available_end < 0 else min(start + horizon, available_end)
    for j in range(start, stop):
        held = j - start + 1
        if o[j] >= upper or o[j] <= lower:
            r = o[j] / entry - 1
            return r, held, 1 if r > 0 else -1, False, max(mfe, r), min(mae, r), held - 1
        if hi[j] >= upper and lo[j] <= lower:
            return -b, held, 0, True, b, -b, held
        if lo[j] <= lower:
            return -b, held, -1, False, mfe, -b, held
        if hi[j] >= upper:
            return b, held, 1, False, b, mae, held
        mfe = max(mfe, hi[j] / entry - 1)
        mae = min(mae, lo[j] / entry - 1)
    if stop < start + horizon:
        return np.nan, 0, 0, False, mfe, mae, 0
    return close[start+horizon-1] / entry - 1, horizon, 0, False, mfe, mae, horizon


def minute_sigma(close):
    """Оценивает волатильность минутных логарифмических доходностей."""
    return pd.Series(np.log(np.asarray(close, dtype=np.float64))).diff().ewm(
        span=1440, adjust=False).std().to_numpy()


@numba.njit
def _priced_paths(past, starts, breaks, o, h, l, c, turnover, sigma, options):
    """Ограничивает заявку прошлым оборотом и моделирует частичное исполнение."""
    horizon, lookback, participation, max_notional = options
    n = len(starts)
    request, fill = np.zeros(n), np.zeros(n)
    # Номера статусов соответствуют порядку названий в trade_paths.
    status, direction = np.zeros(n, np.int8), np.zeros(n, np.int8)
    elapsed, gap_exit = np.zeros(n, np.int64), np.zeros(n, np.bool_)
    moves, entries = np.full((n, 2), np.nan), np.full(n, np.nan)
    for i, decision_bar in enumerate(past):
        if decision_bar < 0:
            continue
        last_gap = np.searchsorted(breaks, decision_bar, side='right') - 1
        begin = max(0 if last_gap < 0 else breaks[last_gap], decision_bar + 1 - int(lookback))
        request[i] = min(max_notional, participation * np.median(turnover[begin:decision_bar + 1]))
        if request[i] <= 0:
            status[i] = 1
            continue
        start = starts[i]
        past_gap = np.searchsorted(breaks, decision_bar, side='right')
        if start < 0 or (past_gap < len(breaks) and breaks[past_gap] <= start):
            continue
        if turnover[start] <= 0:
            status[i] = 2
            continue
        if not np.isfinite(sigma[decision_bar]):
            continue
        stop = breaks[past_gap] if past_gap < len(breaks) else len(o)
        move, held, side, tied, _, _, end = _barrier_path(
            start, int(horizon), o, h, l, c, sigma[decision_bar], stop)
        if not np.isfinite(move):
            continue
        status[i] = 3 if tied else (4 if side == 0 else (5 if end < held else 6))
        elapsed[i], gap_exit[i], direction[i] = end, end < held, side
        fill[i], entries[i] = min(request[i], participation * turnover[start]), o[start]
        moves[i, 0], moves[i, 1] = move, move if tied else -move
    return request, fill, status, direction, elapsed, gap_exit, moves, entries


def trade_paths(timestamps, opens, highs, lows, closes, turnover, decisions, spec):
    """Рассчитывает выплаты обеих сторон на одном входе. Пропущенный исход сохраняется как NaN."""
    ts = np.asarray(timestamps, dtype=np.int64)
    decisions = np.asarray(decisions, dtype=np.int64)
    o, h, l, c, turnover = (np.asarray(column, dtype=np.float64)
                            for column in (opens, highs, lows, closes, turnover))
    if (ts.ndim != 1 or decisions.ndim != 1 or not len(ts) or np.any(ts % MIN)
            or np.any(np.diff(ts) <= 0) or np.any(decisions % MIN)
            or any(v.shape != ts.shape or not np.isfinite(v).all() for v in (o, h, l, c, turnover))
            or (o <= 0).any() or (c <= 0).any() or (l <= 0).any()
            or (h < np.maximum(o, c)).any() or (l > np.minimum(o, c)).any() or (turnover < 0).any()):
        raise ValueError('Некорректная минутная история для исполнения.')

    def locate(times):
        """Находит точные индексы минут или возвращает −1 для пропусков."""
        indices = np.searchsorted(ts, times)
        return np.where((indices < len(ts)) & (ts[np.minimum(indices, len(ts) - 1)] == times), indices, -1)

    entry = entry_ms(decisions + spec.feed_delay_ms, spec)
    request, fill, status, direction, elapsed, at_open, gross, price = _priced_paths(
        locate(decisions - MIN), locate(entry), np.flatnonzero(np.diff(ts) != MIN) + 1,
        o, h, l, c, turnover, minute_sigma(c),
        (spec.horizon, spec.liquidity_lookback, spec.participation, spec.max_notional))
    exit_time = np.where(fill > 0, entry + elapsed * MIN, -1)
    exit_price = price[:, None] * (1. + gross * np.array([1., -1.]))
    fee = spec.taker * (1. + exit_price / price[:, None])
    spread = np.broadcast_to(np.where(fill > 0, spec.spread, np.nan)[:, None], gross.shape).copy()
    funding = np.broadcast_to(np.where(fill > 0, spec.funding_per_8h * elapsed / 480., np.nan)[:, None],
                              gross.shape).copy()
    for column in (gross, fee, spread, funding):
        column[np.isin(status, [1, 2])] = 0.
    net = gross - fee - spread - funding
    boundary = (entry // DAY + 1) * DAY
    midnight = locate(boundary - MIN)
    crosses_day = (fill > 0) & (boundary <= exit_time - 1 + at_open)
    mark = np.where(crosses_day & (midnight >= 0), c[np.maximum(midnight, 0)], np.nan)
    reasons = np.array(['missing_path', 'no_capacity', 'no_fill', 'double_touch', 'timeout', 'gap', 'barrier'])
    return TradePaths(entry, exit_time, at_open, reasons[status], direction, request, fill,
                      price, exit_price, mark, gross, fee, spread, funding, net)


@numba.njit
def _paths(indices, horizons, o, hi, lo, close, sigma):
    """Вычисляет движения цены на нескольких горизонтах."""
    shape = (len(indices), len(horizons))
    long = np.full(shape, np.nan)
    short = np.full(shape, np.nan)
    held = np.zeros(shape, np.int32)
    ties = np.zeros(shape, np.bool_)
    elapsed = np.zeros(shape, np.int32)
    for i, start in enumerate(indices):
        if start < 1 or start >= len(o) or not np.isfinite(sigma[start - 1]):
            continue
        entry = o[start]
        for k, h in enumerate(horizons):
            if start + h > len(o) or entry <= 0:
                continue
            r, duration, _, tie, _, _, end = _barrier_path(start, h, o, hi, lo, close, sigma[start-1])
            long[i,k], short[i,k] = r, r if tie else -r
            held[i,k], ties[i,k] = duration, tie
            elapsed[i,k] = end
    return long, short, held, ties, elapsed


def _funding_cash(history, sym, ts, opens, starts, entry, held):
    """Считает выплаты по ставкам финансирования за время позиции."""
    ft, rates = np.asarray(history['rates'][sym], dtype=float).reshape(-1, 2).T
    if not np.all(np.isfinite(ft)) or not np.all(np.isfinite(rates)):
        raise ValueError(f'Invalid historical funding series for {sym}')
    times = ft.astype(np.int64)
    if np.any(ft != times) or np.any(np.diff(times) <= 0):
        raise ValueError(f'Invalid historical funding series for {sym}')
    loc = np.searchsorted(ts, times)
    valid = (loc < len(ts)) & (ts[np.minimum(loc, len(ts) - 1)] == times)
    prices = opens[np.minimum(loc, len(ts) - 1)]
    valid &= np.isfinite(prices) & (prices > 0)
    ends = entry[:, None] + held * MIN
    left = np.searchsorted(times, entry, 'right')[:, None]
    right = np.searchsorted(times, ends, 'left')
    cumulative = np.r_[0., np.cumsum(np.where(valid, rates * prices, 0.))]
    missing = np.r_[0, np.cumsum(~valid)]
    known = ((entry[:, None] >= history['begin']) & (ends <= history['end']) & (held > 0) &
             (missing[right] == missing[left]))
    cash = (cumulative[right] - cumulative[left]) / opens[np.maximum(starts, 0), None]
    return known, cash


@dataclass
class Execution:
    """Сопоставляет сигналы с минутными траекториями по отдельным горизонтам."""
    time: np.ndarray
    symbol: np.ndarray
    long: np.ndarray
    short: np.ndarray
    held: np.ndarray
    ties: np.ndarray
    begin: int
    end: int
    entry_traded: np.ndarray
    funding: np.ndarray
    exit_at_open: np.ndarray | None = None
    horizons: tuple[int, ...] | None = None

    @classmethod
    def from_bars(cls, path, symbols, indices, timeframe, horizons, begin, end, *, entry_delay_min=0):
        """Восстанавливает траектории из минутных свечей снимка."""
        path = Path(path)
        symbols, indices, horizons = map(np.asarray, (symbols, indices, horizons))
        if (symbols.ndim != 1 or indices.shape != symbols.shape or indices.dtype.kind not in 'iu' or
                np.any(indices < 0) or horizons.ndim != 1 or horizons.dtype.kind not in 'iu' or
                not len(horizons) or np.any(horizons <= 0)
                or not isinstance(entry_delay_min, int) or entry_delay_min < 0):
            raise ValueError('Invalid symbols, bar indices or execution horizons')
        shape = (len(indices), len(horizons))
        times = np.zeros(len(indices), np.int64)
        traded = np.zeros(len(indices), bool)
        funding = np.full(shape, np.nan)
        columns = [np.full(shape, np.nan), np.full(shape, np.nan),
                   np.zeros(shape, np.int32), np.zeros(shape, bool)]
        with h5py.File(path, 'r') as f:
            check_schema(f)
            exit_at_open = np.zeros(shape, dtype=bool)
            histories = [json.loads(file.read_text(encoding='utf8')) for file in cache_files(path)]
            for sym in progress(np.unique(symbols), desc='Минутные пути исполнения', unit='монет'):
                rows = np.flatnonzero(symbols == sym)
                times[rows] = (f[sym][timeframe + '/timestamp'][:][indices[rows]]
                               + (int(timeframe[:-3]) + entry_delay_min) * MIN)
                g = f[sym]['1min']
                ts = g['timestamp'][:]
                if not len(ts) or ts[0] % MIN or np.any(np.diff(ts) != MIN):
                    raise ValueError(f'Minute grid is empty or non-contiguous for {sym}')
                starts = np.searchsorted(ts, times[rows])
                starts[ts[np.minimum(starts, len(ts)-1)] != times[rows]] = -1
                traded[rows] = (starts >= 0) & (g['volume'][:][np.maximum(starts, 0)] > 0)
                o, hi, lo, c = (g[k][:].astype('f8') for k in ('open','high','low','close'))
                sigma = minute_sigma(c)
                long, short, hit_minute, ties, held = _paths(starts, horizons, o, hi, lo, c, sigma)
                exit_at_open[rows] = held < hit_minute
                for dest, v in zip(columns, (long, short, held, ties)):
                    dest[rows] = v
                for history in histories:
                    if sym in history['rates']:
                        known, cash = _funding_cash(history, sym, ts, o, starts, times[rows], held)
                        funding[rows] = np.where(known, cash, funding[rows])
        return cls(times, symbols, *columns, begin, end, traded, funding,
                   exit_at_open=exit_at_open, horizons=tuple(map(int, horizons)))

    def net_sides(self, ix, k):
        """Возвращает чистый результат лонга и шорта с расходами."""
        carry = FUNDING * self.held[ix,k] / 480
        rates = self.funding[ix,k]
        lng = self.long[ix,k] - TAKER * (2 + self.long[ix,k]) - SPREAD - np.where(np.isfinite(rates), rates, carry)
        sht = self.short[ix,k] - TAKER * (2 - self.short[ix,k]) - SPREAD - np.where(np.isfinite(rates), -rates, carry)
        return lng, sht

    def evaluate(self, signals, horizons, cap, ids=None, threshold=SIGNAL_THRESHOLD):
        """Сопоставляет прогнозы с исходами и считает метрики."""
        ids = np.arange(len(self.time)) if ids is None else np.asarray(ids)
        signals, horizons = np.asarray(signals), np.asarray(horizons)
        if (ids.ndim != 1 or ids.dtype.kind not in 'iu' or np.any(ids < 0) or np.any(ids >= len(self.time)) or
                len(np.unique(ids)) != len(ids) or signals.shape != (len(ids), self.held.shape[1]) or
                horizons.shape != (self.held.shape[1],) or horizons.dtype.kind not in 'iu' or
                (self.horizons is not None and not np.array_equal(horizons, self.horizons)) or
                np.any(horizons <= 0) or not np.isfinite(signals).all()):
            raise ValueError('Invalid signals, horizons or event IDs for execution')
        calendar = np.arange(self.begin // DAY, (self.end - 1) // DAY + 1)
        if self.end <= self.begin:
            raise ValueError('Пустой интервал оценки')
        # Учитываем весь PnL, длительность неполных дат входит в знаменатель долями суток.
        elapsed_days = (self.end - self.begin) / DAY
        full_days = (calendar * DAY >= self.begin) & ((calendar + 1) * DAY <= self.end)
        result = []
        for k, horizon in enumerate(horizons):
            strength = np.abs(signals[:, k])
            # Сначала сортируем по времени. Сила решает порядок только для одновременных сигналов.
            order = np.lexsort((self.symbol[ids], -strength, self.time[ids]))
            busy, count, fills = {}, {}, []
            no_fill = 0
            in_window = (self.time[ids] >= self.begin) & (self.time[ids] + horizon * MIN <= self.end)
            passed = int(np.count_nonzero(in_window & (strength > threshold)))
            for row in order:
                i = ids[row]
                t, sym = self.time[i], self.symbol[i]
                day = t // DAY
                if (t < self.begin or t + horizon * MIN > self.end or strength[row] <= threshold
                        or busy.get(sym, 0) > t or count.get(day, 0) >= cap):
                    continue
                count[day] = count.get(day, 0) + 1
                if not self.entry_traded[i] or not self.held[i,k]:
                    busy[sym] = t + MIN
                    no_fill += 1
                    continue
                busy[sym] = t + self.held[i,k]*MIN
                fills.append(row)
            rows = np.asarray(fills, dtype=int)
            ix = ids[rows]
            longs = signals[rows,k] > 0
            rates = self.funding[ix,k]
            lng, sht = self.net_sides(ix, k)
            pnl = np.where(longs, lng, sht)
            daily = np.zeros(len(calendar))
            # Выход при скачке цены происходит на открытии. Остальные выходы учитываются в последней занятой минуте.
            exit_time = self.time[ix] + self.held[ix,k]*MIN - 1
            if self.exit_at_open is not None:
                exit_time += self.exit_at_open[ix,k]
            exit_days = exit_time // DAY
            np.add.at(daily, exit_days - calendar[0], pnl)
            avg = lambda v: float(v.mean()) if len(v) else np.nan
            complete = daily[full_days]
            sd = complete.std(ddof=1) if len(complete) > 1 else 0.
            result.append(dict(trades=len(ix), no_fill=no_fill, days=elapsed_days,
                               calendar_dates=len(calendar), sharpe_days=len(complete),
                               threshold_passed=passed, signal_candidates=int(in_window.sum()),
                               entry_days=int(np.unique(self.time[ix] // DAY).size),
                               symbols=int(np.unique(self.symbol[ix]).size), longs=avg(longs), hit=avg(pnl>0),
                               per_trade=avg(pnl), pnl=float(pnl.sum()), equity=daily,
                               sharpe=float(np.sqrt(365)*complete.mean()/sd) if sd else np.nan,
                               always_long=avg(lng), always_short=avg(sht), random_sign=avg((lng+sht)/2),
                               ties=int(self.ties[ix,k].sum()), held_min=avg(self.held[ix,k]),
                               funding_proxy=int(np.isnan(rates).sum()), rows=rows))
        return result
