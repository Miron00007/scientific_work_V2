"""Сбор закрытых пятиминутных свечей Bybit и расчёт сигналов будущей проверки."""
from concurrent.futures import ThreadPoolExecutor
import json
from threading import Lock
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

import features as u
from workflow import MOVE, TOP_N
from .model import WARMUP_DAYS, score, vector
from .portfolio import DAY, DEADLINE, SIGNAL_THRESHOLD, STEP, entry_at


HOST = 'https://api.bybit.com'
POLL_DELAY = 2_000
CLOCK_TOLERANCE = 2_000
API_ATTEMPTS = 3
API_TIMEOUT = 8
REQUEST_INTERVAL = .20
HISTORY = WARMUP_DAYS * DAY // STEP
KLINE_DTYPE = np.dtype([('timestamp', 'i8')] + [(key, 'f8') for key in u.RAW])


def now_ms():
    """Возвращает текущее время в миллисекундах."""
    return time.time_ns() // 1_000_000


class Bybit:
    """Читает публичные данные рынка для проверки модели."""
    def __init__(self):
        """Задаёт параметры и начальное состояние."""
        self.lock = Lock()
        self.next_request = 0.

    def get(self, endpoint, **params):
        """Выполняет публичный запрос к бирже."""
        url = f'{HOST}/v5/market/{endpoint}?{urlencode(params)}'
        for attempt in range(API_ATTEMPTS):
            with self.lock:
                when = max(time.monotonic(), self.next_request)
                self.next_request = when + REQUEST_INTERVAL
            time.sleep(max(0., when - time.monotonic()))
            limited = False
            try:
                with urlopen(url, timeout=API_TIMEOUT) as response:
                    body = json.load(response)
                received = now_ms()
            except HTTPError as exc:
                if exc.code != 429 and exc.code < 500:
                    raise
                limited, failure = exc.code == 429, exc
            except (OSError, ValueError) as exc:
                failure = exc
            else:
                code = body['retCode']
                if code == 0:
                    return body, received
                failure = ValueError(f'Bybit {endpoint}: {code} {body["retMsg"]}')
                if code not in (10000, 10006, 10016):
                    raise failure
                limited = code == 10006
            if attempt == API_ATTEMPTS - 1:
                raise failure
            delay = 2 ** (attempt + int(limited))
            if limited:
                with self.lock:
                    self.next_request = max(self.next_request, time.monotonic() + delay)
            time.sleep(delay)

    def check_clock(self):
        """Сверяет часы с сервером биржи."""
        sent = now_ms()
        body, received = self.get('time')
        if not sent - CLOCK_TOLERANCE <= int(body['time']) <= received + CLOCK_TOLERANCE:
            raise ValueError('Часы сборщика расходятся с часами Bybit.')

    def active_symbols(self, whitelist):
        """Получает список доступных контрактов."""
        cursor, seen, trading = '', set(), {}
        while True:
            params = dict(category='linear', status='Trading', limit=1000)
            if cursor:
                params['cursor'] = cursor
            body, received = self.get('instruments-info', **params)
            result = body['result']
            for row in result['list']:
                sym = row['symbol']
                if (sym.endswith('USDT') and sym[:-4] in whitelist and row['settleCoin'] == 'USDT'
                        and row['contractType'] == 'LinearPerpetual' and row['status'] == 'Trading'):
                    trading[sym[:-4]] = int(row['launchTime'])
            cursor = result.get('nextPageCursor')
            if not cursor:
                return trading, received
            if cursor in seen:
                raise ValueError('Bybit вернул повторяющуюся страницу инструментов.')
            seen.add(cursor)

    def klines(self, symbol, begin, end):
        """Читает свечи за указанный интервал."""
        records, received = [], 0
        for start in range(begin, end, 1000 * STEP):
            stop = min(end, start + 1000 * STEP)
            body, received = self.get('kline', category='linear', symbol=symbol + 'USDT',
                                      interval=5, start=start, end=stop - 1, limit=1000)
            result = body['result']
            if result['symbol'] != symbol + 'USDT':
                raise ValueError(f'{symbol}: ответ содержит другой инструмент')
            for row in reversed(result['list']):
                ts = int(row[0])
                if not start <= ts < stop or ts % STEP:
                    raise ValueError(f'{symbol}: свеча вне запроса')
                o, h, l, c, v, t = map(float, row[1:])
                if not (np.isfinite((o, h, l, c, v, t)).all()
                        and 0 < l <= min(o, c) <= max(o, c) <= h and v >= 0 and t >= 0):
                    raise ValueError(f'{symbol}: некорректный OHLCVT')
                records.append((ts, o, h, l, c, v, t, np.nan, np.nan, np.nan))
        bars = np.array(records, dtype=KLINE_DTYPE)
        if np.any(np.diff(bars['timestamp']) <= 0):
            raise ValueError(f'{symbol}: нарушен порядок свечей')
        return bars, received


def ready_history(bars, close):
    """Проверяет достаточность закрытой истории."""
    return (len(bars) >= HISTORY and bars['timestamp'][-1] == close - STEP
            and bars['timestamp'][-1] - bars['timestamp'][-HISTORY] == (HISTORY - 1) * STEP
            and np.all(np.diff(bars['timestamp'][-HISTORY:]) == STEP))


def history_frame(bars, btc=None, context=None):
    """Преобразует свечи и контекст в таблицу признаков."""
    frame = pd.DataFrame(bars)
    if btc is not None:
        context = u.align_btc(btc, context, frame['timestamp'].to_numpy(), step=STEP)
    return u.add_indicators(frame, 5, context)


def daily_rank(histories, day, pool):
    # Рейтинг учитывает данные до свечи, закрывшейся ровно в полночь UTC.
    """Выбирает инструменты по последним завершённым суткам."""
    rank = []
    boundary = day * DAY
    for sym in sorted(set(pool) - {'BTC'}):
        bars = histories[sym]
        bars = bars[bars['timestamp'] < boundary]
        if len(bars) < HISTORY - DAY // STEP or bars['timestamp'][-1] != boundary - STEP:
            continue
        if np.any(np.diff(bars['timestamp']) != STEP):
            continue
        frame = u.mark_events(history_frame(bars), 5, move=MOVE)
        value = float(frame['hype_score'].iloc[-1])
        if np.isfinite(value):
            rank.append((value, sym))
    return [sym for _, sym in sorted(rank, reverse=True)[:TOP_N]]


class Collector:
    """Готовит входы для очередного решения по рынку."""
    def __init__(self, client, model, norm, whitelist, clock=now_ms):
        """Задаёт параметры и начальное состояние."""
        self.client, self.model, self.norm = client, model, norm
        self.whitelist, self.clock = whitelist, clock
        self.history, self.pool, self.rank = {}, {}, []
        self.day = self.rank_day = None
        self.universe_received = 0

    def refresh_pool(self, close):
        """Обновляет список инструментов для наблюдения."""
        day = close // DAY
        if day != self.day:
            self.client.check_clock()
            pool, received = self.client.active_symbols(self.whitelist)
            if 'BTC' not in pool:
                raise ValueError('В ответе Bybit отсутствует BTCUSDT.')
            self.pool, self.universe_received, self.day = pool, received, day
            self.history = {sym: self.history[sym] for sym in pool if sym in self.history}

    def update(self, close, *, warm=False):
        """Дополняет историю закрытыми свечами."""
        end = close - STEP if warm else close
        floor = end - WARMUP_DAYS * DAY

        def read(sym):
            """Читает свечи для обновления истории."""
            history = self.history.get(sym, np.empty(0, dtype=KLINE_DTYPE))
            if len(history):
                history = history[history['timestamp'] >= floor]
            start = int(history['timestamp'][-1]) + STEP if len(history) else floor
            start = max(start, (self.pool[sym] + STEP - 1) // STEP * STEP)
            if start >= end:
                return sym, history, 0, ''
            try:
                new, received = self.client.klines(sym, start, end)
                if not np.array_equal(new['timestamp'], np.arange(start, end, STEP)):
                    raise ValueError('нет всех закрытых пятиминутных свечей')
                return sym, np.concatenate((history, new)), received, ''
            except (OSError, ValueError, KeyError) as err:
                return sym, history, 0, str(err)

        with ThreadPoolExecutor(max_workers=12) as workers:
            results = list(workers.map(read, sorted(self.pool)))
        receipts, errors = {}, {}
        for sym, history, received, error in results:
            self.history[sym] = history
            if received:
                receipts[sym] = received
            if error:
                errors[sym] = error
        return receipts, errors

    def observe(self, close):
        """Собирает доступные данные в момент решения."""
        self.refresh_pool(close)
        received, errors = self.update(close)
        rows = []
        if not errors and self.clock() <= close + DEADLINE:
            if self.rank_day != self.day:
                self.rank = daily_rank(self.history, self.day, self.pool)
                self.rank_day = self.day
            btc = self.history['BTC']
            if not ready_history(btc, close):
                errors['BTC'] = 'Недостаточно истории для расчёта контекста'
            else:
                btc = history_frame(btc)
                context = u.make_btc_context(btc, 5)
                for sym in self.rank:
                    recent = self.history[sym]
                    if not ready_history(recent, close):
                        rows.append(dict(symbol=sym, decision='warmup'))
                        continue
                    frame = u.mark_events(history_frame(recent, btc, context), 5, move=MOVE)
                    if not frame['event_causal'].iloc[-1]:
                        rows.append(dict(symbol=sym, decision='no_event'))
                        continue
                    x = vector(frame, self.norm)
                    probs = score(self.model, x[None, :])[0].astype(float)
                    if not np.isfinite(probs).all():
                        raise ValueError('Модель вернула некорректный прогноз.')
                    beta = float(frame['beta'].iloc[-1])
                    sides = np.where(np.abs(probs) > SIGNAL_THRESHOLD, np.sign(probs), 0).astype(int)
                    rows.append(dict(symbol=sym, decision='scored', features=x.tolist(), scores=probs.tolist(),
                                     sides=sides.tolist(), beta=beta if np.isfinite(beta) else 0.))
        ready = self.clock()
        if not close <= ready <= close + DEADLINE:
            errors['deadline'] = 'Решение за пределами допустимой задержки'
        if any(not close <= stamp <= ready for stamp in received.values()):
            errors['clock'] = 'Свеча получена до закрытия или после решения'
        return dict(close=close, ready=ready, first_entry=entry_at(ready), pool=self.pool,
                    universe_received=self.universe_received, rank=self.rank, received=received,
                    errors=errors, rows=rows if not errors else [])
