"""Выбор действия и расчёт портфеля в эксперименте с чистой выплатой."""
from collections import Counter
from dataclasses import dataclass
from heapq import heappop, heappush
import math

import numpy as np
import pandas as pd

from execution import DAY, MIN


def action(ev_long, ev_short, hurdle=0.):
    """Выбирает сторону с большей положительной выплатой на единицу планового номинала."""
    if not math.isfinite(hurdle) or hurdle < 0:
        raise ValueError('Запас доходности должен быть конечным и неотрицательным.')
    long = np.asarray(ev_long)
    short = np.asarray(ev_short)
    if long.shape != short.shape or not np.isfinite(long).all() or not np.isfinite(short).all():
        raise ValueError('Нужны сопоставимые конечные оценки long и short.')
    selected = np.where((long > hurdle) & (long > short), 1,
                        np.where((short > hurdle) & (short > long), -1, 0))
    return int(selected) if selected.ndim == 0 else selected


def first_events(active, signals):
    """Оставляет первый доступный сигнал в каждом непрерывном эпизоде."""
    active, signals = np.asarray(active, dtype=bool), np.asarray(signals, dtype=bool)
    if active.ndim != 1 or active.shape != signals.shape:
        raise ValueError('Ожидались две маски одинаковой длины.')
    result = np.zeros(len(active), dtype=bool)
    if np.any(active & signals):
        indices = np.flatnonzero(active & signals)
        episode = np.maximum.accumulate(np.where(active, -1, np.arange(len(active))))[indices]
        result[indices[np.r_[True, episode[1:] != episode[:-1]]]] = True
    return result


@dataclass(frozen=True)
class PortfolioSpec:
    """Задаёт стартовый капитал и ограничения входов."""
    starting_capital: float = 100_000.
    gross_limit: float = .25
    attempts_per_day: int = 15

    def __post_init__(self):
        """Проверяет допустимость параметров при создании."""
        if (not math.isfinite(self.starting_capital) or self.starting_capital <= 0
                or not 0 < self.gross_limit <= 1
                or type(self.attempts_per_day) is not int or self.attempts_per_day <= 0):
            raise ValueError('Некорректные лимиты портфеля.')


@dataclass(frozen=True)
class Replay:
    """Объединяет статусы решений, сделки и дневные изменения капитала."""
    status: np.ndarray
    trades: pd.DataFrame
    daily: np.ndarray


TRADE_COLUMNS = ['event', 'symbol', 'decision_ms', 'entry_ms', 'exit_ms', 'side', 'requested_usdt',
                 'notional_usdt', 'entry_price', 'exit_price', 'exit_reason', 'gross_usdt', 'fee_usdt',
                 'spread_impact_usdt', 'funding_usdt', 'net_usdt', 'turnover_usdt']


def replay(decisions, symbols, directions, priority, paths, begin, end, execution, portfolio):
    """Оценивает одну политику на отдельном счёте, сохраняя дневную переоценку и каждую попытку."""
    decisions, symbols, directions, priority = map(np.asarray, (decisions, symbols, directions, priority))
    n = len(decisions)
    if (begin >= end or begin % DAY or end % DAY
            or any(v.shape != (n,) for v in (decisions, symbols, directions, priority, paths.entry))
            or not np.isin(directions, [-1, 0, 1]).all() or not np.isfinite(priority).all()):
        raise ValueError('Некорректные решения или календарь портфеля.')
    status = np.full(n, 'abstain', dtype='U24')
    daily = np.zeros((end - begin) // DAY)
    cash, gross_open = portfolio.starting_capital, 0.
    positions, attempts, active, trades = [], Counter(), set(), []
    order = np.lexsort((symbols, -priority, paths.entry))
    for i in order[directions[order] != 0]:
        when, sym = int(paths.entry[i]), str(symbols[i])
        if decisions[i] < begin or when + execution.horizon * MIN > end:
            status[i] = 'outside_window'
            continue
        while positions and positions[0][0] <= when:
            _, symbol, notional, net = heappop(positions)
            active.remove(symbol)
            gross_open -= notional
            cash += net

        day = (when - begin) // DAY
        requested = paths.requested[i]
        if sym in active:
            status[i] = 'busy'
        elif attempts[day] >= portfolio.attempts_per_day:
            status[i] = 'daily_limit'
        elif gross_open + requested > min(cash, portfolio.starting_capital * portfolio.gross_limit) + 1e-8:
            status[i] = 'capital'
        elif paths.reason[i] == 'no_capacity':
            status[i] = 'no_capacity'
        else:
            attempts[day] += 1
            if paths.notional[i] <= 0:
                status[i] = paths.reason[i]
                continue
            qty, exit_time = paths.notional[i], int(paths.exit[i])
            side = int(directions[i])
            column = 0 if side == 1 else 1
            enter_price, exit_price = paths.entry_price[i], paths.exit_price[i, column]
            gross, fee, spread, funding, net = (
                values[i, column] * qty for values in (paths.gross, paths.fee, paths.spread_impact,
                                                      paths.funding, paths.net))
            status[i] = 'partial' if qty < requested else 'filled'
            active.add(sym)
            gross_open += qty
            heappush(positions, (exit_time, sym, qty, net))
            settlement = exit_time - 1 + paths.exit_at_open[i]
            last_day = (settlement - begin) // DAY
            if last_day == day:
                daily[day] += net
            else:
                boundary = begin + (day + 1) * DAY
                mark = paths.midnight_mark[i]
                if not np.isfinite(mark) or last_day != day + 1:
                    raise ValueError(f'Нет цены переоценки на границе суток · {sym}')
                first_day = qty * (side * (mark / enter_price - 1) - execution.taker
                                   - execution.spread / 2
                                   - execution.funding_per_8h * (boundary - when) / (480 * MIN))
                daily[day] += first_day
                daily[last_day] += net - first_day
            trades.append((int(i), sym, int(decisions[i]), when, exit_time, side, requested, qty,
                           enter_price, exit_price, paths.reason[i], gross, fee, spread, funding, net,
                           qty * (1. + exit_price / enter_price)))
    return Replay(status, pd.DataFrame.from_records(trades, columns=TRADE_COLUMNS), daily)


def paired_block_interval(differences, block_days, *, draws=5000, seed=228):
    """Парный интервал по дневным разностям. Каждый блок остаётся внутри своего окна."""
    windows = [np.asarray(window, dtype=float) for window in differences]
    if (type(block_days) is not int or block_days < 1 or type(draws) is not int or draws < 2
            or not windows or any(x.ndim != 1 or len(x) < block_days or not np.isfinite(x).all()
                                  for x in windows)):
        raise ValueError('Недостаточно непрерывных дней для оценки интервала.')
    rng = np.random.default_rng(seed)
    sample = np.zeros(draws)
    for window in windows:
        blocks = (len(window) + block_days - 1) // block_days
        start = rng.integers(len(window) - block_days + 1, size=(draws, blocks))
        take = (start[..., None] + np.arange(block_days)).reshape(draws, -1)[:, :len(window)]
        sample += window[take].sum(axis=1)
    total_days = sum(map(len, windows))
    mean = sum(x.sum() for x in windows) / total_days
    low, high = mean + np.quantile((sample - sample.mean()) / total_days, [.025, .975])
    return [float(low), float(mean), float(high)]
