"""Общая временная шкала и причинные входы для портфеля V2."""
from datetime import date, datetime, timedelta, timezone
from math import isfinite

import h5py
import numpy as np
import pandas as pd

import datasets
from execution import DAY, MIN
from experiments.protocol import protected_start
from features import aggregateNative
from workflow import dataset_id

import inputs
from models import ARCHITECTURES

def midnight(day):
    return int(datetime.strptime(day, '%Y-%m-%d').replace(tzinfo=timezone.utc).timestamp()) * 1000


def iso(ms):
    return datetime.fromtimestamp(int(ms) / 1000, timezone.utc).date().isoformat()


def catalog(source):
    """Только целые даты с запасом на прогрев признаков и максимальное окно."""
    limit = protected_start(source)[0] // DAY * DAY
    symbols = []
    with h5py.File(source, 'r') as store:
        datasets.check_schema(store)
        for name in sorted(store['_meta/symbols'].asstr()[:]):
            ts = store[name + '/5min/timestamp']
            first = (int(ts[0]) + DAY - 1) // DAY * DAY + 3 * DAY
            end = min(limit, (int(ts[-1]) + 5 * MIN) // DAY * DAY)
            if end - first >= 16 * DAY:
                symbols.append(dict(name=name, first=iso(first), last=iso(end - DAY)))
    if not symbols:
        raise ValueError('До защищённого периода недостаточно полных суток.')
    return symbols, dataset_id(source)


HORIZONS = [30, 120, 360, 720]


def defaults(symbols):
    first = min(s['first'] for s in symbols)
    last = max(s['last'] for s in symbols)
    begin = max(date.fromisoformat(first) + timedelta(days=15), date.fromisoformat(last) - timedelta(days=27))
    config = dict(name='GRU', architecture='GRU', features=list(inputs.CORE),
                  timeframe=1, history=60, step=1, margin=20, epochs=8, patience=2, minDelta=.0005,
                  batch=2048, lr=.001, decay=.01, seed=228, optimizer='AdamW', clip=1,
                  validation=10, calibration=5, adapt='', adaptDays=14, adaptEpochs=1,
                  adaptLr=.0001, start=first, end=(begin - timedelta(days=2)).isoformat())
    test = dict(start=begin.isoformat(), end=last, entry=.45, exit=.35, symbol='', side='both',
                amount=1000, minimum=250, sizing='confidence', fee=5.5, spread=6, funding=2,
                slots=5, take=0, stop=0)
    return config, test

def settings(cfg, timeframe):
    return dict(cfg, timeframe=timeframe, lookback=cfg['history']//timeframe,
                step=max(timeframe, cfg['step']))


def validate(config, test, symbols):
    c = config
    example, policy = defaults(symbols)
    if not isinstance(test, dict) or test.keys() != policy.keys():
        raise ValueError('Неполный или неизвестный набор торговых условий.')
    available = [''] + [s['name'] for s in symbols]

    def number(key, value, low, high, integer=False):
        if (type(value) not in (int, float) or not low <= value <= high
                or not isfinite(value) or (integer and type(value) is not int)):
            raise ValueError(f'Параметр {key} должен быть от {low} до {high}.')

    number('номинал', test['amount'], 1, 100000)
    for k in ('fee', 'spread', 'funding'):
        number(k, test[k], 0, 100)
    for k in ('entry', 'exit'):
        number(k, test[k], 0, 1)
    if test['exit'] >= test['entry']:
        raise ValueError('Порог выхода должен быть ниже порога входа.')
    number('лимит позиций', test['slots'], 1, 100, True)
    number('тейк-профит', test['take'], 0, 10000)
    number('стоп-лосс', test['stop'], 0, 10000)
    number('минимальный номинал', test['minimum'], 0, test['amount'])
    if (test['symbol'] not in available or test['side'] not in ('both', 'long', 'short')
            or test['sizing'] not in ('confidence', 'fixed')):
        raise ValueError('Проверьте контракт, направление и размер позиции.')
    begin, stop = midnight(test['start']), midnight(test['end'])
    if (begin < midnight(example['start']) or stop > midnight(policy['end'])
            or not 1 <= (stop-begin)//DAY + 1 <= 90):
        raise ValueError('Выберите от 1 до 90 дней в пределах доступной истории.')
    if c is None:
        return
    if not isinstance(c, dict) or c.keys() - {'lookback'} != example.keys():
        raise ValueError('Неполный или неизвестный набор настроек модели.')
    if c['adapt'] not in available or not isinstance(c['architecture'], str) or c['architecture'] not in ARCHITECTURES:
        raise ValueError('Неизвестная архитектура или монета для адаптации.')
    if not isinstance(c['name'], str) or not 1 <= len(c['name'].strip()) <= 48:
        raise ValueError('Укажите название модели до 48 знаков.')
    features = c['features']
    if (not isinstance(features, list) or not features
            or any(not isinstance(k, str) or k not in inputs.FEATURES for k in features)
            or len(set(features)) != len(features)):
        raise ValueError('Выберите входные признаки без повторов.')

    for key, allowed in [('timeframe', (1, 5)), ('step', (1,5)), ('batch', (64, 128, 256, 512, 1024, 2048))]:
        if type(c[key]) is not int or c[key] not in allowed:
            raise ValueError(f'Недопустимый параметр {key}.')
    number('глубина истории', c['history'], 30, 720, True)
    if c['history'] % 5 or c.get('lookback', c['history']//c['timeframe']) != c['history']//c['timeframe']:
        raise ValueError('Глубина задаётся в минутах с шагом 5.')
    number('терпение', c['patience'], 1, 10, True)
    number('порог улучшения', c['minDelta'], 0, .1)
    number('валидация', c['validation'], 2, 30, True)
    if c['optimizer'] not in ('AdamW', 'Adam', 'SGD'):
        raise ValueError('Неизвестный оптимизатор.')
    number('норма градиента', c['clip'], .01, 100)
    number('калибровка', c['calibration'], 2, 30, True)
    number('дни дообучения', c['adaptDays'], 1, 180, True)
    number('эпохи дообучения', c['adaptEpochs'], 1, 20, True)
    number('шаг дообучения', c['adaptLr'], .000001, .02)
    number('эпохи', c['epochs'], 1, 100, True)
    number('seed', c['seed'], 0, 999999, True)
    number('нейтральная зона', c['margin'], 0, 300)
    number('шаг', c['lr'], .00001, .02)
    number('регуляризация', c['decay'], 0, .3)
    start, end = midnight(c['start']), midnight(c['end'])
    if start < midnight(example['start']) or end - start < 13 * DAY:
        raise ValueError('Выберите минимум 14 суток доступной истории для обучения.')
    if begin < end + 2 * DAY:
        raise ValueError('Между обучением и проверкой оставьте полные сутки.')


def periods(symbols, period, cfg=None):
    """Пересечение с жизненным циклом каждого инструмента, без отбора по будущему."""
    for s in symbols:
        if period.get('symbol') and period['symbol'] != s['name']:
            continue
        first = midnight(s['first'])
        if cfg:
            first += max(0, (cfg['lookback'] * cfg['timeframe'] + 1439)//1440 - 1) * DAY
        begin = max(first, midnight(period['start']))
        end = min(midnight(s['last']), midnight(period['end'])) + DAY
        if begin < end:
            yield s['name'], begin, end


def market(store, symbol, config, start, end):
    """Цена открытия через минуту после решения, входы до решения. Равный прогрев для обеих сеток."""
    n, tf = config['lookback'], config['timeframe']
    step = tf*MIN
    minute = store[symbol + '/1min']
    origin = int(minute['timestamp'][0])
    count = (end - start - 2*MIN)//step + 1
    first = start - n*step
    stop = first + (count+n-1)*step
    names = config['features']
    raw = np.empty((n + count - 1, len(names)), dtype='f')
    fields = ('timestamp','open','high','low','close','volume','turnover','oi','pi','lsp')
    dtype = [(k, minute[k].dtype) for k in fields]
    # Индикаторы считаются блоками. Границы блоков не обрывают ни окна, ни метки.
    for left in range(first, stop, 60*DAY):
        right = min(stop, left+60*DAY)
        lo = max((origin+step-1)//step*step, left-7*DAY)
        span = slice((lo-origin)//MIN, (right-origin)//MIN)
        records = np.empty((right-lo)//MIN, dtype=dtype)
        for key in fields:
            records[key] = minute[key][span]
        if not np.array_equal(records['timestamp'], np.arange(lo, right, MIN)):
            raise ValueError(f'{symbol} · нарушена минутная сетка.')
        frame = pd.DataFrame(aggregateNative(records,tf))
        btc = None
        if inputs.BTC.intersection(names):
            ref = store['BTC/1min']
            offset = (lo-int(ref['timestamp'][0]))//MIN
            timestamps = ref['timestamp'][max(0,offset):max(0,offset+len(records))]
            btc = np.full(len(records), np.nan, dtype='f')
            if len(timestamps):
                btc[(timestamps-lo)//MIN] = ref['close'][max(0,offset):max(0,offset+len(records))]
            btc = btc[tf-1::tf]
        x = inputs.compute(frame, tf, names, btc)
        row = (left-first)//step
        size = (right-left)//step
        for j, k in enumerate(names):
            a = (left-lo)//step - (15//tf if k in inputs.LAGGED else 0)
            if a < 0:
                raise ValueError(f'{symbol} · недостаточная глубина для задержки входов.')
            raw[row:row+size, j] = x[a:a+size, j]
    index = (start-origin)//MIN+1
    span = slice(index,index+(count-1)*tf+1)
    price = minute['open'][span][::tf]
    liquid = minute['turnover'][span][::tf]>0
    if (len(price)!=count or not np.isfinite(price).all() or (price <= 0).any()
            or not np.array_equal(minute['timestamp'][span][::tf],np.arange(start+MIN,end,step))):
        raise ValueError(f'{symbol} · повреждены цены исполнения.')
    return price, liquid, raw


def labels(prices, liquid, horizon, margin, timeframe=5):
    """Метки строго внутри переданного интервала. Порог в точности исходных цен."""
    h = horizon // timeframe
    y = np.full(len(prices), -1, dtype=np.int8)
    base = prices[:-h].astype(float)
    up = np.round(base * (1 + margin/10000), 12).astype(prices.dtype)
    down = np.round(base * (1 - margin/10000), 12).astype(prices.dtype)
    direction = 1 + (prices[h:] > up).astype(int) - (prices[h:] < down)
    y[:-h] = np.where(liquid[:-h] & liquid[h:], direction, -1)
    return y

