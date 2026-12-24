"""Расчёт портфеля и статистики зарегистрированной бумажной проверки."""
from dataclasses import dataclass
from heapq import heappop, heappush

import numpy as np

from execution import DAY, FUNDING, MIN, SIGNAL_THRESHOLD, SPREAD, TAKER, _barrier_path, minute_sigma


HORIZONS = (30, 120, 360, 720)
STEP = 5 * MIN
DEADLINE = 90_000
LATENCY = 2_000
STARTING_CAPITAL_USDT = 100_000
SIZE = .01
SLEEVE_LIMIT = .25
SYMBOL_LIMIT = .04
GROSS_LIMIT = 1.
DAILY_ATTEMPTS = 15
DELTA = .0002
POWER_MARGIN = .0002
MAX_DRAWDOWN = .10
MIN_COVERAGE = .99
BLOCK_DAYS = (7, 3, 14)
ALPHA = .05
POWER = .80
DRAWS = 20_000
SEED = 228
PRIMARY = ('net', 'vs_long', 'vs_short', 'vs_btc')
MIN_TEST_DAYS = 180
MAX_TEST_DAYS = 365


@dataclass(frozen=True)
class Signal:
    """Хранит решение модели и время его готовности."""
    close: int
    ready: int
    symbol: str
    beta: float
    scores: tuple


def entry_at(ready, stress=False):
    """Определяет первую доступную минуту входа."""
    return (ready + LATENCY) // MIN * MIN + MIN * (1 + stress)


def last_signal(end):
    # Оставляем время на самую долгую позицию и наибольшую задержку из двух сценариев.
    """Определяет последнее решение с полным горизонтом."""
    cutoff = end - max(HORIZONS) * MIN - entry_at(DEADLINE, stress=True)
    return cutoff // STEP * STEP


class MarketGap(ValueError):
    """Сообщает о разрыве в минутной истории."""
    pass


class MinuteBars:
    """Проверяет сетку минутных свечей одного инструмента."""
    def __init__(self, symbol, data):
        """Проверяет порядок и непрерывность минут."""
        self.symbol = symbol
        self.ts, self.o, self.h, self.l, self.c, self.v = (
            np.asarray(data[k]) for k in ('timestamp', 'open', 'high', 'low', 'close', 'volume'))
        if np.any(np.diff(self.ts) <= 0):
            raise MarketGap(f'{symbol}: unordered minute history')
        self.sigma = minute_sigma(self.c)
        self.gaps = np.flatnonzero(np.diff(self.ts) != MIN) + 1

    def index(self, time):
        """Находит минуту по точному времени открытия."""
        i = int(np.searchsorted(self.ts, time))
        if i >= len(self.ts) or self.ts[i] != time:
            raise MarketGap(f'{self.symbol}: no minute at UTC ms {time}')
        return i

    def path(self, close, entry, horizon):
        """Восстанавливает движение цены от входа до выхода."""
        i = self.index(entry)
        if self.v[i] <= 0:
            return None
        past = self.index(close - MIN)
        next_gap = int(np.searchsorted(self.gaps, i, side='right'))
        stop = int(self.gaps[next_gap]) if next_gap < len(self.gaps) else len(self.ts)
        if not np.isfinite(self.sigma[past]):
            raise MarketGap(f'{self.symbol}: insufficient volatility history at {close}')
        r, held, _, tied, _, _, elapsed = _barrier_path(
            i, horizon, self.o, self.h, self.l, self.c, self.sigma[past], stop)
        if not np.isfinite(r):
            raise MarketGap(f'{self.symbol}: interrupted path after entry at {entry}')
        exit_time = entry + elapsed * MIN
        return self.o[i], r, exit_time, elapsed < held, tied


def book(daily, begin, market, start, exit_time, at_open, price_in, price_out, exposure, spread):
    """Переоценивает каждую позицию в полночь UTC с учётом комиссии и накопленного funding."""
    weight = abs(exposure)
    if weight == 0:
        return
    day = (start - begin) // DAY
    daily[day] -= weight * (TAKER + spread / 2)
    previous, mark = start, price_in
    settlement = exit_time if at_open else exit_time - 1
    boundary = begin + (day + 1) * DAY
    while boundary <= settlement:
        close = market.c[market.index(boundary - MIN)]
        daily[day] += exposure * (close - mark) / price_in - weight * FUNDING * (boundary - previous) / (480 * MIN)
        previous, mark = boundary, close
        day += 1
        boundary += DAY
    daily[day] += exposure * (price_out - mark) / price_in
    daily[day] -= weight * (TAKER * price_out / price_in + spread / 2
                            + FUNDING * (exit_time - previous) / (480 * MIN))


def replay(signals, market, begin, end, *, stress=False, controls=True):
    """Выбирает входы при общем капитале и постоянном порядке при равных оценках."""
    daily = np.zeros(((end - begin) // DAY, 4))
    by_horizon = np.zeros((len(daily), len(HORIZONS)))
    queue, busy, positions = [], set(), []
    symbol_open, attempts = {}, {}
    sleeve_open = np.zeros(len(HORIZONS), dtype=int)
    skipped = dict(risk=0, no_fill=0)
    for row in signals:
        if not begin <= row.close <= last_signal(end):
            continue
        for k, score in enumerate(row.scores):
            if abs(score) > SIGNAL_THRESHOLD:
                queue.append((entry_at(row.ready, stress), -abs(score), row.symbol, k, row.close, score, row.beta))
    open_positions = []
    spread = SPREAD * (2 if stress else 1)
    for start, _, symbol, k, close, score, beta in sorted(queue):
        while open_positions and open_positions[0][0] <= start:
            _, sym, sleeve = heappop(open_positions)
            busy.remove((sym, sleeve))
            sleeve_open[sleeve] -= 1
            symbol_open[sym] -= 1
        count_key = start // DAY, k
        if ((symbol, k) in busy or (len(open_positions) + 1) * SIZE > GROSS_LIMIT + 1e-12
                or (sleeve_open[k] + 1) * SIZE > SLEEVE_LIMIT + 1e-12
                or (symbol_open.get(symbol, 0) + 1) * SIZE > SYMBOL_LIMIT + 1e-12
                or attempts.get(count_key, 0) >= DAILY_ATTEMPTS):
            skipped['risk'] += 1
            continue
        attempts[count_key] = attempts.get(count_key, 0) + 1
        bars = market(symbol)
        outcome = bars.path(close, start, HORIZONS[k])
        if outcome is None:
            skipped['no_fill'] += 1
            continue
        entry, move, exit_time, at_open, tied = outcome
        # Освобождаем лимит в момент, когда выход уже наблюдаем.
        busy.add((symbol, k))
        sleeve_open[k] += 1
        symbol_open[symbol] = symbol_open.get(symbol, 0) + 1
        heappush(open_positions, (exit_time, symbol, k))
        side = 1 if score > 0 else -1
        for j, s in enumerate((side, 1, -1) if controls else (side,)):
            price_out = entry * (1 + (s * move if tied else move))
            book(daily[:, j], begin, bars, start, exit_time, at_open, entry, price_out, s * SIZE, spread)
            if j == 0:
                book(by_horizon[:, k], begin, bars, start, exit_time, at_open, entry, price_out, s * SIZE, spread)
        if controls and beta != 0:
            btc = market('BTC')
            btc_in = btc.o[btc.index(start)]
            btc_out = btc.o[btc.index(exit_time)] if at_open else btc.c[btc.index(exit_time - MIN)]
            # Используем бету к BTC до сигнала. Номинал контроля не превышает номинал сделки модели.
            hedge = side * np.clip(beta, -1., 1.) * SIZE
            book(daily[:, 3], begin, btc, start, exit_time, at_open, btc_in, btc_out, hedge, spread)
        positions.append(dict(close=close, entry=start, exit=exit_time, symbol=symbol,
                              horizon=HORIZONS[k], side=side, entry_price=entry,
                              exit_price=entry * (1 + (side * move if tied else move)),
                              double_touch=bool(tied), exit_at_open=bool(at_open)))
    return daily, by_horizon, positions, skipped


def paired(daily):
    """Вычисляет дневные разности с контрольными правилами."""
    return np.column_stack((daily[:, 0], daily[:, :1] - daily[:, 1:]))


def joint_interval(values, block, draws=DRAWS, seed=SEED):
    """Стационарный бутстрэп. В каждом повторе все сравнения используют одни и те же даты."""
    n, m = values.shape
    if not 1 <= block < n or not np.isfinite(values).all() or draws < 2:
        raise ValueError('Invalid input to the stationary bootstrap')
    rng = np.random.default_rng(seed)
    estimates = np.empty((draws, m))
    for start in range(0, draws, 256):
        stop = min(start + 256, draws)
        shape = (stop - start, n)
        restart = rng.random(shape) < 1 / block
        restart[:, 0] = True
        offsets = np.arange(n)
        last = np.maximum.accumulate(np.where(restart, offsets, 0), axis=1)
        origins = rng.integers(n, size=shape)
        index = (np.take_along_axis(origins, last, axis=1) + offsets - last) % n
        estimates[start:stop] = values[index].mean(axis=1)
    mean = values.mean(axis=0)
    se = estimates.std(axis=0, ddof=1)
    centered = np.divide(estimates - mean, se, out=np.zeros_like(estimates), where=se > 1e-15)
    q = np.quantile(np.max(np.abs(centered), axis=1), 1 - ALPHA, method='higher')
    return dict(zip(PRIMARY, np.column_stack((mean - q * se, mean, mean + q * se)).tolist()))


def calendar_plan(required_days):
    """Определяет продолжительность проверки по календарю."""
    days = max(MIN_TEST_DAYS, min(MAX_TEST_DAYS, required_days))
    return days, dict(required_days=required_days,
                      detectable_margin=POWER_MARGIN * np.sqrt(required_days / days))


def plan_days(folds):
    """Оценивает совместную мощность по суммам внутри блоков разработки и заданным запасам эффекта."""
    block = BLOCK_DAYS[0]
    if not folds or any(len(f) < block for f in folds):
        raise ValueError('The power calculation needs contiguous development windows')
    sums = np.vstack([np.stack([f[i:i+block].sum(axis=0) for i in range(len(f)-block+1)])
                      for f in folds])
    cov = np.cov(sums, rowvar=False) / block
    errors = np.random.default_rng(SEED).multivariate_normal(np.zeros(len(PRIMARY)), cov, size=DRAWS)
    sd = np.sqrt(np.diag(cov))
    z = np.divide(errors, sd, out=np.zeros_like(errors), where=sd > 1e-15)
    q = np.quantile(np.max(np.abs(z), axis=1), 1 - ALPHA, method='higher')
    need = np.square(np.maximum(0., q * sd - errors) / POWER_MARGIN).max(axis=1)
    required = int(np.ceil(np.quantile(need, POWER, method='higher')))
    days, calendar = calendar_plan(required)
    return days, dict(**calendar, long_run_sd=sd.tolist(), joint_critical_value=float(q),
                      design_margin=POWER_MARGIN, power_at_design_margin=float(np.mean(need <= days)))


def drawdown(net):
    """Измеряет максимальное снижение от достигнутого пика."""
    equity = np.r_[0., np.cumsum(net)]
    return float((np.maximum.accumulate(equity) - equity).max())


def decision(interval, stress_net, observed_drawdown, quality):
    """Проверяет критерии принятия результата."""
    if not quality:
        return 'open'
    net, *comparisons = (interval[key] for key in PRIMARY)
    if net[2] < DELTA or any(comp[2] < 0 for comp in comparisons):
        return 'reject'
    if (net[0] > DELTA and all(comp[0] > 0 for comp in comparisons)
            and stress_net > 0 and observed_drawdown <= MAX_DRAWDOWN):
        return 'next_test'
    return 'open'
