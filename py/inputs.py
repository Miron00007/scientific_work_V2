"""Входы рыночной модели на закрытых барах. Запаздывание внешних рядов задаёт trading."""
import numpy as np
import pandas as pd

from features import PRICE_CYCLE, add_indicators, add_price_cycles, make_btc_context


_GROUPS = {
    'Цена и диапазон': {
        'ret_1': ('Доходность свечи', 'Логарифмическая доходность последней свечи в единицах волатильности.'),
        'ret_1h': ('Доходность за час', 'Изменение логарифма цены за час с поправкой на волатильность.'),
        'ret_6h': ('Доходность за 6 часов', 'Изменение логарифма цены за 6 часов с поправкой на волатильность.'),
        'ret_24h': ('Доходность за сутки', 'Изменение логарифма цены за сутки с поправкой на волатильность.'),
        'clv': ('Положение закрытия', 'От −1 у минимума до +1 у максимума текущей свечи.'),
        'pos_24h': ('Место в суточном диапазоне', 'От 0 у минимума до 1 у максимума последних суток.'),
        'range_atr': ('Размах свечи к ATR', 'Разница максимума и минимума свечи относительно среднего истинного диапазона.'),
    },
    'Круглые уровни цены': {},
    'Циклы цены во времени': {},
    'Наклон и тренд': {
        'ema_dev': ('Отклонение от EMA', 'Расстояние от экспоненциальной средней за 75 минут в единицах ATR.'),
        'rsi': ('Баланс роста и падения', 'RSI от 0 до 1, сглаживание за 70 минут.'),
        'adx': ('Сила тренда', 'ADX от 0 до 1, сглаживание за 70 минут, без знака направления.'),
    },
    'Режим рынка': {
        'sigma': ('Волатильность', 'Экспоненциальное стандартное отклонение доходности свечи за 4 часа.'),
        'atr_rel': ('ATR к цене', 'Средний истинный диапазон за 70 минут относительно цены закрытия.'),
        'cons_squeeze': ('Сжатие диапазона', 'Отношение диапазона за 2 часа к диапазону за сутки.'),
        'vol_ratio': ('Волатильность 30 мин / сутки', 'Отношение стандартных отклонений доходности. Выше 1 при расширении колебаний.'),
        'drawdown_6h': ('Отступ от максимума', 'Изменение от наивысшей цены за 6 часов до закрытия, в базисных пунктах.'),
    },
    'Оборот и потоки': {
        'to_ratio': ('Относительный оборот', 'Оборот последней свечи относительно среднего за сутки.'),
        'to_24h_log': ('Оборот за сутки', 'Десятичный логарифм суммы оборота за сутки плюс единица.'),
        'cmf': ('Денежный поток', 'Положение закрытия в свече с весом по объёму за 100 минут.'),
        'amihud': ('Неликвидность Amihud', 'Логарифм абсолютной доходности свечи на единицу оборота.'),
        'turnover_1h': ('Ускорение оборота', 'Оборот за последний час относительно среднего часового оборота за сутки.'),
        'vwap_1h': ('Отклонение от VWAP', 'Разница закрытия и средневзвешенной цены сделок последнего часа, в базисных пунктах.'),
        'volume_balance': ('Баланс объёма за час', 'Разность объёмов растущих и падающих свечей относительно общего объёма.'),
    },
    'Позиционирование и премия': {
        'oi_chg_24h': ('Изменение OI за сутки', 'Относительное изменение открытого интереса за сутки.'),
        'lsp_log': ('Long / Short', 'Натуральный логарифм отношения числа лонг-аккаунтов к шорт-аккаунтам.'),
        'pi': ('Премия', 'Индекс премии контракта в промилле.'),
        'oi_miss': ('Пропуск OI', 'Единица, если открытый интерес не опубликован.'),
        'lsp_miss': ('Пропуск Long / Short', 'Единица, если нет отношения Long / Short.'),
        'pi_miss': ('Пропуск премии', 'Единица, если индекс премии отсутствует.'),
    },
    'Контекст BTC': {
        'btc_ret_1h': ('BTC за час', 'Часовая лог-доходность BTC с поправкой на его волатильность.'),
        'btc_ret_24h': ('BTC за сутки', 'Суточная лог-доходность BTC с поправкой на его волатильность.'),
        'corr_btc': ('Корреляция с BTC', 'Корреляция доходностей инструмента и BTC за сутки.'),
        'beta': ('Чувствительность к BTC', 'Ковариация доходностей с BTC, делённая на дисперсию доходности BTC за сутки.'),
        'rs_24h': ('Относительная сила', 'Разность нормированных суточных доходностей контракта и BTC.'),
    },
    'Календарь UTC': {
        f'{period}_{axis}': (f'{title} · {axis}', f'Координата времени закрытия свечи в пределах {unit} UTC.')
        for period, title, unit in [('day', 'Время суток', 'суток'), ('week', 'Время недели', 'недели')]
        for axis in ('sin', 'cos')
    },
}

for _key in PRICE_CYCLE:
    _order, _axis = _key[0], _key[-3:]
    _GROUPS['Круглые уровни цены'][_key] = (
        f'Уровень {10**int(_order):,} · {_axis}'.replace(',', ' '),
        f'Последние {_order} из первых четырёх значащих цифр цены задают положение '
        f'на окружности из {10**int(_order)} делений. Координата {_axis}.')

_PERIODS = (30, 60, 120, 360)
for _p in _PERIODS:
    for _kind, _name, _unit in [('sin', 'Фаза · sin', 'Синус фазы'), ('cos', 'Фаза · cos', 'Косинус фазы'),
                               ('amp', 'Амплитуда', 'Амплитуда в базисных пунктах')]:
        _GROUPS['Циклы цены во времени'][f'cycle_{_p}_{_kind}'] = (
            f'{_name} · {_p} мин',
            f'{_unit} гармоники логарифма цены с периодом {_p} мин по последним {2*_p} мин. '
            'Оценивает выбранную частоту, не доказывает повторяемость.')
    _GROUPS['Наклон и тренд'][f'slope_{_p}'] = (
        f'Наклон · {_p} мин', 'Наклон прямой регрессии логарифма закрытий, в базисных пунктах за час.')
    _GROUPS['Режим рынка'][f'efficiency_{_p}'] = (
        f'Направленность · {_p} мин',
        'Абсолютное перемещение логарифма цены к сумме абсолютных шагов. Ближе к 1 при движении в одну сторону.')

GROUPS = {name: list(entries) for name, entries in _GROUPS.items()}
FEATURES = {k: entry[0] for entries in _GROUPS.values() for k, entry in entries.items()}
HELP = {k: entry[1] for entries in _GROUPS.values() for k, entry in entries.items()}
LAGGED = set(GROUPS['Позиционирование и премия'])
BTC = set(GROUPS['Контекст BTC'])
BASE = ['ret_1', 'ret_1h', 'ret_6h', 'sigma', 'clv', 'to_ratio', 'atr_rel', 'pos_24h']
CORE = BASE + list(PRICE_CYCLE) + ['cycle_60_sin', 'cycle_60_cos', 'slope_60', 'efficiency_60']


def _harmonic(returns, bars):
    """Проекция доходностей на две полные волны с фазой в конце окна."""
    w = 2*np.pi/bars
    phase = w*(np.arange(len(returns)) % bars)
    sin, cos = np.sin(phase), np.cos(phase)
    a = (returns*cos).rolling(2*bars).sum()/bars
    b = (returns*sin).rolling(2*bars).sum()/bars
    # Доходности устраняют линейный дрейф логарифма цены. Деление на
    # частотный отклик разности возвращает амплитуду и фазу самой цены.
    z = ((a.to_numpy() - 1j*b.to_numpy()) * (cos + 1j*sin)) / (1 - np.exp(-1j*w))
    amp = np.abs(z)
    unit = np.divide(z, amp, where=amp > 1e-10, out=np.zeros_like(z))
    unit[~np.isfinite(amp)] = np.nan + 1j*np.nan
    return {'sin': unit.imag, 'cos': unit.real, 'amp': 10000*amp}


def _slope(log_price, n, tf):
    """МНК за n интервалов между n+1 закрытиями, без матрицы перекрывающихся окон."""
    # Центрируем время внутри каждого окна. Сумма квадратов смещений
    # для отметок 0…n равна n(n+1)(n+2)/12.
    i = np.arange(len(log_price), dtype=float)
    cov = (log_price*i).rolling(n+1).sum() - (i-n/2)*log_price.rolling(n+1).sum()
    return cov * (12*10000*60/tf / (n*(n+1)*(n+2)))


def _minute_indicators(frame):
    """Сглаживание на минутках с временной глубиной классических индикаторов V2 на 5 мин."""
    h, l, c = frame['high'], frame['low'], frame['close']
    v = frame['volume']
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    alpha = 1 - (1-1/14)**.2

    def smooth(x):
        return x.ewm(alpha=alpha, adjust=False).mean()

    atr = smooth(tr)
    frame['atr_rel'] = atr/c
    frame['range_atr'] = (h-l)/atr.replace(0, np.nan)
    frame['ema_dev'] = (c - c.ewm(span=75, adjust=False).mean())/atr.replace(0, np.nan)
    up, down = h.diff(), -l.diff()
    gain = smooth(up.where((up > down) & (up > 0), 0.))
    loss = smooth(down.where((down > up) & (down > 0), 0.))
    frame['adx'] = smooth((gain-loss).abs()/(gain+loss+1e-10))
    delta = c.diff()
    gain, loss = smooth(delta.clip(lower=0)), smooth((-delta).clip(lower=0))
    frame['rsi'] = (gain/(gain+loss)).mask((gain+loss) == 0, .5)
    frame['cmf'] = (frame['clv'].fillna(0)*v).rolling(100).sum()/(v.rolling(100).sum()+1e-10)


def compute(frame, tf, features, btc=None):
    """Закрытые бары UTC на непрерывной сетке. Результат в порядке features, до наложения лага."""
    requested = set(features)
    if tf not in (1, 5) or not requested or requested - FEATURES.keys() or len(requested) != len(features):
        raise ValueError('Нужны свечи 1 или 5 мин и известные входы без повторов.')
    if not np.all(np.diff(frame['timestamp']) == tf*60_000):
        raise ValueError('Нарушена временная сетка входов.')
    context = None
    if BTC & requested:
        if btc is None or np.shape(btc) != (len(frame),):
            raise ValueError('Нужны закрытия BTC на той же сетке.')
        context = make_btc_context(pd.DataFrame({'close': np.asarray(btc, dtype=float)}), tf)
    df = add_indicators(frame.copy(deep=False), tf, context, compact=True)
    if tf == 1 and {'atr_rel', 'range_atr', 'ema_dev', 'rsi', 'adx', 'cmf'} & requested:
        _minute_indicators(df)
    if requested.intersection(PRICE_CYCLE):
        add_price_cycles(df)
    price = df['close'].astype(float)
    log_price = np.log(price.where(price > 0))
    ret = log_price.diff()
    for period in _PERIODS:
        bars = period//tf
        prefix = f'cycle_{period}_'
        if any(key.startswith(prefix) for key in requested):
            for kind, values in _harmonic(ret, bars).items():
                df[prefix+kind] = values
        if f'slope_{period}' in requested:
            df[f'slope_{period}'] = _slope(log_price, bars, tf)
        if f'efficiency_{period}' in requested:
            path = ret.abs().rolling(bars).sum()
            df[f'efficiency_{period}'] = (log_price.diff(bars).abs()/path).mask(path == 0, 0)
    hour = 60//tf
    if 'vol_ratio' in requested:
        df['vol_ratio'] = ret.rolling(30//tf).std()/ret.rolling(24*hour).std().replace(0, np.nan)
    if 'drawdown_6h' in requested:
        df['drawdown_6h'] = 10000*(price/df['high'].rolling(6*hour).max() - 1)
    if 'turnover_1h' in requested:
        df['turnover_1h'] = df['turnover'].rolling(hour).mean()/df['turnover'].rolling(24*hour).mean().replace(0, np.nan)
    if 'vwap_1h' in requested:
        vwap = df['turnover'].rolling(hour).sum()/df['volume'].rolling(hour).sum().replace(0, np.nan)
        df['vwap_1h'] = 10000*(price/vwap - 1)
    if 'volume_balance' in requested:
        signed = np.sign(price-df['open'])*df['volume']
        df['volume_balance'] = signed.rolling(hour).sum()/df['volume'].rolling(hour).sum().replace(0, np.nan)
    if requested.intersection(GROUPS['Календарь UTC']):
        # Метки исходных свечей — начало интервала. Неделя UTC начинается в понедельник.
        close_time = df['timestamp']//60_000 + tf
        for name, width, offset in [('day', 1440, 0), ('week', 7*1440, 3*1440)]:
            angle = 2*np.pi*((close_time+offset) % width)/width
            df[name+'_sin'], df[name+'_cos'] = np.sin(angle), np.cos(angle)
    result = np.column_stack([df[k].to_numpy(dtype=np.float32) for k in features])
    result[~np.isfinite(result)] = np.nan
    return result
