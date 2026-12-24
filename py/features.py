"""Преобразование минутных TXT в свечи, признаки и метки."""
import numpy as np
import pandas as pd
import numba
from pathlib import Path
from presentation import note, progress, waiting

import datasets as ds
from execution import _barrier_path, minute_sigma
from paths import ROOT

# Индикаторы считаются по закрытым барам 5 мин и 1 ч.
# Минутные свечи задают порядок касаний ценовых барьеров в метках.
MSK_OFFSET_MS = 3 * 3600 * 1000   # текст в файле - MSK, внутри - UTC ms
STATIC_FEATURES = ['to_24h_log', 'oi_usd_log', 'hype_to']
RAW = ['open', 'high', 'low', 'close', 'volume', 'turnover', 'oi', 'pi', 'lsp']
SYMBOL_DIR = ROOT / 'symbols'


def sym_path(sym):
    """BTC живёт в отдельной папке - он контекст для всех остальных"""
    base = SYMBOL_DIR
    if sym == 'BTC':
        return base / 'BTC' / 'BTCUSDT.txt'
    return base / f'{sym}USDT.txt'


def read_symbols():
    """Читает список базовых тикеров из файла проекта."""
    with open(SYMBOL_DIR / '.symbols.txt', 'r', encoding='utf-8') as f:
        return [s.strip() for s in f if s.strip()]


EVENT_COLS = ['hype_ret', 'hype_to', 'eligible', 'event_causal', 'hype_score']
PRICE_ORDERS = (1, 2, 3, 4)
PRICE_CYCLE = tuple(f'{i}_order_round_{kind}' for i in PRICE_ORDERS for kind in ('sin', 'cos'))
OPTIONAL_PRICE_CYCLES = tuple(c for c in PRICE_CYCLE if c[0] in ('1', '2'))
REQUIRED_PRICE_CYCLES = tuple(c for c in PRICE_CYCLE if c[0] in ('3', '4'))
FAST_FEATURES = (
    'sigma', 'atr_rel', 'ret_1', 'ret_1h', 'ret_6h', 'ret_24h', 'ema_dev',
    'adx', 'rsi', 'clv', 'range_atr', 'cmf', 'to_ratio', 'amihud',
    'pos_24h', 'leg_dir', 'leg_size', 'cons_squeeze', 'avwap_dev',
    'oi_chg_24h', 'oi_miss', 'pi', 'pi_miss', 'lsp_log', 'lsp_miss',
    'beta', 'corr_btc', 'rs_24h', 'btc_ret_1h', 'btc_ret_24h',
    'day_sin', 'day_cos',
) + PRICE_CYCLE
SLOW_FEATURES = (
    'sigma', 'atr_rel', 'ret_1h', 'ret_6h', 'ret_24h', 'ema_dev', 'adx',
    'to_ratio', 'to_24h_log', 'pos_24h', 'cons_squeeze', 'oi_chg_24h',
    'oi_miss', 'pi', 'pi_miss', 'lsp_log', 'lsp_miss', 'btc_ret_24h', 'corr_btc',
) + PRICE_CYCLE

def add_price_cycles(df):
    """Кодирует положение цены относительно круглых уровней."""
    prices = df['close'].to_numpy(dtype=np.float64)
    valid = np.isfinite(prices) & (prices > 0)
    value = np.full(len(prices), np.nan)
    exponent = np.floor(np.log10(prices[valid]))
    mantissa = prices[valid] / np.power(10.0, exponent)
    # Защищаем границу разряда от округления чисел с плавающей точкой.
    value[valid] = np.floor(np.nextafter(mantissa * 1000, np.inf))
    for i in PRICE_ORDERS:
        angle = 2 * np.pi * np.remainder(value, 10**i) / 10**i
        df[f'{i}_order_round_sin'] = np.sin(angle)
        df[f'{i}_order_round_cos'] = np.cos(angle)


def label_cols(horizons):
    """Перечисляет колонки меток для заданных горизонтов."""
    return [f'{p}_{h}' for h in horizons for p in ('y', 'ret', 'mfe', 'mae')]


def feature_cols(timeframe):
    """Выбирает признаки по длительности свечи."""
    return list({'5min': FAST_FEATURES, '60min': SLOW_FEATURES}[timeframe])


# -------------------------------
# 1. Чтение и агрегация
# -------------------------------
def parseSym(sym):
    """Читает 17 полей минутной свечи с OI, PI и L/S по аккаунтам."""
    path = sym_path(sym)
    columns = ['date', 'time', 'open', 'high', 'low', 'close', 'V', 'volume', 'T',
               'turnover', 'OI', 'oi', 'PI', 'pi', 'LS', 'P', 'lsp']
    numeric = {c: 'float64' for c in RAW if c != 'lsp'}
    # Последнее поле обязательно, даже если его значение равно NaN.
    df = pd.read_csv(path, sep=r'\s+', header=None, engine='c', names=columns,
                     dtype={**numeric, 'lsp': str}, keep_default_na=False,
                     na_values={c: ['NaN', 'nan'] for c in numeric})
    valid = df['lsp'].notna() & df['lsp'].ne('')
    for col, label in [('V', 'V:'), ('T', 'T:'), ('OI', 'OI:'), ('PI', 'PI:'),
                       ('LS', 'L/SRatio'), ('P', 'P:')]:
        valid &= df[col].eq(label)
    if df.empty or not isinstance(df.index, pd.RangeIndex) or not valid.all():
        raise ValueError(f'{sym}: ожидаются 17 полей свечи с OI, PI и L/SRatio P')

    # Время в файле - MSK. Вычитаем смещение и получаем честный UTC ms
    t = pd.to_datetime(df['date'] + ' ' + df['time'], format='%Y.%m.%d %H:%M:%S')
    ts = t.to_numpy().astype('datetime64[ms]').astype('int64') - MSK_OFFSET_MS

    dtype = [('timestamp', 'i8')] + [(c, 'f8') for c in RAW]
    out = np.empty(len(df), dtype=dtype)
    out['timestamp'] = ts
    for c in RAW:
        out[c] = df[c].to_numpy(dtype=np.float64)
    for c in RAW[:6]:
        column = out[c]
        if not np.all(np.isfinite(column) & (column > 0 if c in RAW[:4] else column >= 0)):
            raise ValueError(f'{sym}: некорректные значения {c}')
    if np.any((out['high'] < np.maximum(out['open'], out['close'])) |
              (out['low'] > np.minimum(out['open'], out['close']))):
        raise ValueError(f'{sym}: OHLC нарушает границы high/low')

    if np.any(ts % 60_000) or np.any(np.diff(ts) != 60_000):
        raise ValueError(f'{sym}: нарушена минутная сетка UTC')
    for c in ('oi', 'lsp'):
        column = out[c]
        column[~np.isfinite(column) | (column < 0)] = np.nan
    out['pi'][~np.isfinite(out['pi'])] = np.nan
    return out


def aggregateNative(data, timeframe):
    """
    Агрегирует по ВРЕМЕНИ, а не по индексу.
    Неполные бакеты выкидываем целиком: лучше меньше баров, чем съехавшая сетка
    """
    if timeframe <= 0:
        raise ValueError("Задан невалидный timeframe.")
    if timeframe == 1 or not len(data):
        return data.copy()

    step = timeframe * 60_000
    ts = data['timestamp']
    bucket = ts // step
    first = np.flatnonzero(np.r_[True, bucket[1:] != bucket[:-1]])
    last = np.r_[first[1:] - 1, len(data) - 1]
    counts = last - first + 1

    out = np.empty(len(first), dtype=data.dtype)
    out['timestamp'] = bucket[first] * step
    out['open'] = data['open'][first]
    out['high'] = np.maximum.reduceat(data['high'], first)
    out['low'] = np.minimum.reduceat(data['low'], first)
    out['close'] = data['close'][last]
    out['volume'] = np.add.reduceat(data['volume'], first)
    out['turnover'] = np.add.reduceat(data['turnover'], first)
    # OI, премия и L/S берутся с последней минуты бара.
    for c in ['oi', 'pi', 'lsp']:
        out[c] = data[c][last]

    return out[counts == timeframe]


# -------------------------------
# 2. Numba-ядра
# -------------------------------
@numba.njit(cache=True)
def _age_extreme(a, w, want_max):
    """Сколько баров прошло с последнего экстремума окна (0 = текущий бар)"""
    n = len(a)
    out = np.full(n, w - 1, np.int32)
    for i in range(w - 1, n):
        best = a[i - w + 1]
        bi = 0
        for j in range(1, w):
            v = a[i - w + 1 + j]
            if (want_max and v >= best) or (not want_max and v <= best):
                best, bi = v, j
        out[i] = w - 1 - bi
    return out


@numba.njit(cache=True)
def _avwap_dev(close, turnover, volume, anchor_age, atr):
    """Отклонение от VWAP, привязанного к началу импульсной ноги (в ATR)"""
    n = len(close)
    out = np.full(n, np.nan, np.float64)
    for i in range(n):
        a = i - anchor_age[i]
        if a < 0:
            a = 0
        to = 0.0
        vo = 0.0
        for j in range(a, i + 1):
            to += turnover[j]
            vo += volume[j]
        if vo > 0 and atr[i] > 0:
            out[i] = (close[i] - to / vo) / atr[i]
    return out


@numba.njit(cache=True)
def _cusum(logp, h):
    """Информационный сэмплинг: событие там, где цена реально прошла порог"""
    n = len(logp)
    out = np.zeros(n, np.bool_)
    sp, sn = 0.0, 0.0
    for i in range(1, n):
        d = logp[i] - logp[i - 1]
        sp = max(0.0, sp + d)
        sn = min(0.0, sn + d)
        if sp > h[i-1] or sn < -h[i-1]:
            out[i] = True
            sp, sn = 0.0, 0.0
    return out


# -------------------------------
# 3. Индикаторы и контекст BTC
# -------------------------------
def add_indicators(df: pd.DataFrame, tf: int, btc: dict = None, *, compact=False) -> pd.DataFrame:
    """Рассчитывает входы моделей для закрытых баров."""
    h, l, c = df['high'], df['low'], df['close']
    v, to = df['volume'], df['turnover']
    eps = 1e-10
    W = max(2, int(24 * 60 / tf))      # сутки в барах
    H1 = max(1, int(60 / tf))          # час в барах

    logc = np.log(c.clip(lower=eps))
    ret1 = logc.diff()
    df['sigma'] = event_sigma(c, tf)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df['atr_rel'] = atr / (c + eps)
    atr_safe = atr.replace(0, np.nan)

    for k, name in [(1, 'ret_1'), (H1, 'ret_1h'), (6 * H1, 'ret_6h'), (W, 'ret_24h')]:
        df[name] = logc.diff(k) / (df['sigma'] * np.sqrt(k) + eps)

    ema = c.ewm(span=15, adjust=False).mean()
    df['ema_dev'] = (c - ema) / (atr_safe + eps)

    up, dn = h.diff(), -l.diff()
    pdm = up.where((up > dn) & (up > 0), 0.0)
    mdm = dn.where((dn > up) & (dn > 0), 0.0)
    atr_s = tr.ewm(alpha=1 / 14, adjust=False).mean() + eps
    pdi = 100 * pdm.ewm(alpha=1 / 14, adjust=False).mean() / atr_s
    mdi = 100 * mdm.ewm(alpha=1 / 14, adjust=False).mean() / atr_s
    dx = ((pdi - mdi).abs() / (pdi + mdi + eps)) * 100
    df['adx'] = dx.ewm(alpha=1 / 14, adjust=False).mean() / 100.0

    d = c.diff()
    ag = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    al = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = (100 - 100 / (1 + ag / (al + eps))) / 100.0
    df['rsi'] = rsi.mask((ag == 0) & (al == 0), 0.5)

    rng = (h - l).replace(0, np.nan)
    df['clv'] = ((c - l) - (h - c)) / (rng + eps)
    df['range_atr'] = (h - l) / (atr_safe + eps)
    clv_raw = df['clv'].fillna(0.0)
    df['cmf'] = (clv_raw * v).rolling(20).sum() / (v.rolling(20).sum() + eps)
    df['to_ratio'] = to / (to.rolling(W).mean() + eps)
    df['to_24h_log'] = np.log10(to.rolling(W).sum() + 1.0)
    df['amihud'] = np.log10(ret1.abs() / (to / 1e6 + 1e-6) + 1e-6)

    hi_w, lo_w = h.rolling(W).max(), l.rolling(W).min()
    leg_rng = hi_w - lo_w
    df['pos_24h'] = (c - lo_w) / (leg_rng + eps)

    cons = max(3, int(2 * 60 / tf))
    cons_rng = h.rolling(cons).max() - l.rolling(cons).min()
    df['cons_squeeze'] = cons_rng / (leg_rng + eps)

    # Эти три признака не нужны в студии. На минутках поиск экстремумов
    # перебирал бы до 1440 элементов на каждую строку каждого контракта.
    if not compact:
        age_hi_w = _age_extreme(h.to_numpy(np.float64), W, True)
        age_lo_w = _age_extreme(l.to_numpy(np.float64), W, False)
        df['leg_size'] = leg_rng / (atr_safe + eps)
        df['leg_dir'] = np.where(age_hi_w < age_lo_w, 1.0, -1.0)
        anchor_age = np.maximum(age_hi_w, age_lo_w).astype(np.int32)
        df['avwap_dev'] = _avwap_dev(c.to_numpy(np.float64), to.to_numpy(np.float64),
                                     v.to_numpy(np.float64), anchor_age, atr.to_numpy(np.float64))

    oi, pi, lsp = df['oi'], df['pi'], df['lsp']
    df['oi_usd_log'] = np.log10(oi * c + 1.0)
    df['oi_chg_24h'] = oi.diff(W) / (oi.shift(W) + eps)
    df['pi'] = pi * 1000.0
    df['lsp_log'] = np.log(lsp.clip(lower=1e-4))
    # Маски пропусков: модель должна знать, где данных не было
    for name, s in [('oi', oi), ('pi', pi), ('lsp', lsp)]:
        df[f'{name}_miss'] = s.isna().astype(np.float32)

    for k in ('btc_ret_1h', 'btc_ret_24h'):
        df[k] = np.nan if btc is None else btc[k]
    if btc is not None:
        r_b = pd.Series(btc['btc_ret_raw'], index=df.index)
        cov_b = ret1.rolling(W).cov(r_b)
        var_b = r_b.rolling(W).var()
        df['beta'] = cov_b / (var_b + eps)
        df['corr_btc'] = ret1.rolling(W).corr(r_b)
        df['rs_24h'] = df['ret_24h'] - df['btc_ret_24h']
    else:
        for k in ('beta', 'corr_btc', 'rs_24h'):
            df[k] = 0.0

    ts = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
    minute_of_day = ts.dt.hour * 60 + ts.dt.minute
    df['day_sin'] = np.sin(2 * np.pi * minute_of_day / 1440)
    df['day_cos'] = np.cos(2 * np.pi * minute_of_day / 1440)
    df['week_sin'] = np.sin(2 * np.pi * ts.dt.day_of_week / 7)
    df['week_cos'] = np.cos(2 * np.pi * ts.dt.day_of_week / 7)
    if compact:
        return df
    add_price_cycles(df)
    return df.copy()


def make_btc_context(df_b: pd.DataFrame, tf: int) -> dict:
    """BTC-контекст считаем один раз и переиспользуем для всех 99 монет"""
    c = df_b['close']
    logc = np.log(c.clip(lower=1e-10))
    r = logc.diff()
    H1, W = max(1, int(60 / tf)), max(2, int(24 * 60 / tf))
    sig = r.ewm(span=max(8, W // 6), adjust=False).std()
    return {
        'btc_ret_raw': r.to_numpy(np.float64),
        'btc_ret_1h': (logc.diff(H1) / (sig * np.sqrt(H1) + 1e-10)).to_numpy(np.float32),
        'btc_ret_24h': (logc.diff(W) / (sig * np.sqrt(W) + 1e-10)).to_numpy(np.float32),
    }


def align_btc(btc_df: pd.DataFrame, btc_ctx: dict, ts: np.ndarray, step) -> dict:
    """Подгоняем BTC под сетку монеты backward as-of: только последнее известное"""
    btc_ts = btc_df['timestamp'].to_numpy()
    idx = np.searchsorted(btc_ts, ts, side='right') - 1
    valid = idx >= 0
    idx = np.maximum(idx, 0)
    valid &= ts - btc_ts[idx] < step
    return {k: np.where(valid, v[idx], np.nan) for k, v in btc_ctx.items()}


# -------------------------------
# 4. Отбор событий на закрытии свечи
# -------------------------------
HYPE_DEFAULTS = dict(min_move=.10, min_to_ratio=2., lookback_hours=24, baseline_days=7,
                     direction='both', sampler='both', cusum_sigma=2., min_gap_min=0)


@numba.njit(cache=True)
def space_events(events, times, gap):
    """Прореживает сигналы по времени от последнего принятого события."""
    last = -gap
    for i in range(len(events)):
        if events[i]:
            if times[i] - last < gap:
                events[i] = False
            else:
                last = times[i]
    return events


def event_sigma(close, tf):
    """Оценивает локальную волатильность для отбора событий."""
    bars_per_day = max(2, 1440 // tf)
    return np.log(close.clip(lower=1e-10)).diff().ewm(span=max(8, bars_per_day // 6), adjust=False).std()


def mark_events(df: pd.DataFrame, tf: int, move: int = 6,
                min_move: float = 0.10, min_to_ratio: float = 2.0, *,
                lookback_hours=24, baseline_days=7, direction='both', sampler='both',
                cusum_sigma=2., min_gap_min=0) -> pd.DataFrame:
    """
    Хайп-пригодность + информационный сэмплинг.
    Ни одно условие не смотрит вперёд: в проде мы знаем ровно это же.
    """
    W = lookback_hours * 60 // tf
    BASE = baseline_days * 1440 // tf
    if (W < 2 or BASE < W or move < 1 or min_gap_min < 0
            or direction not in ('both', 'up', 'down') or sampler not in ('both', 'grid', 'cusum')
            or not np.isfinite([min_move, min_to_ratio, cusum_sigma]).all()
            or min_move < 0 or min_to_ratio < 0 or cusum_sigma <= 0):
        raise ValueError('Некорректные условия хайпа: проверьте пороги, шаг и длины периодов.')
    c = df['close']
    logc = np.log(c.clip(lower=1e-10))
    ret24 = logc.diff(W)
    to24 = df['turnover'].rolling(W).sum()
    to_base = to24.rolling(BASE, min_periods=W).median()

    move24 = np.expm1(ret24)
    signed_move = {'both': move24.abs(), 'up': move24, 'down': -move24}[direction]
    eligible = (signed_move >= min_move) & (to24 >= min_to_ratio * to_base)
    sig = df['sigma'].to_numpy(np.float64)
    cusum = (_cusum(logc.to_numpy(np.float64), np.maximum(cusum_sigma * sig, 1e-10))
             if sampler != 'grid' else False)
    step = tf * 60_000
    grid = (df['timestamp'].to_numpy() + step) % (move * step) == 0
    elig = eligible.fillna(False).to_numpy()
    events = elig & (cusum | (grid if sampler != 'cusum' else False))
    if min_gap_min:
        events = space_events(events, df['timestamp'].to_numpy(), min_gap_min * 60_000)

    out = {
        'hype_ret': ret24,
        'hype_to': to24 / (to_base + 1e-10),
        'eligible': elig,
        'event_causal': events,
        'hype_score': (ret24.abs() / (df['sigma'] * np.sqrt(W) + 1e-10)) *
                      np.log10(to24 + 1.0),
    }
    return pd.concat([df, pd.DataFrame(out, index=df.index)], axis=1)


# -------------------------------
# 5. Минутные метки
# -------------------------------
@numba.njit(cache=True)
def _execution_labels(entries, horizons, o, hi, lo, close, sigma):
    """Строит метки по порядку касаний на минутной сетке."""
    y = np.full((len(entries), len(horizons)), np.nan, np.float32)
    ret, mfe, mae = y.copy(), y.copy(), y.copy()
    entry_sigma = np.full(len(entries), np.nan, np.float32)
    for i, start in enumerate(entries):
        if start < 1 or o[start] <= 0 or not np.isfinite(sigma[start-1]) or sigma[start-1] <= 0:
            continue
        entry_sigma[i] = sigma[start-1]
        for j, horizon in enumerate(horizons):
            if start + horizon > len(close):
                continue
            r, _, direction, tie, up, down, _ = _barrier_path(start, horizon, o, hi, lo, close, sigma[start-1])
            # При двойном касании обе стороны теряют деньги. Метка направления при этом нейтральна.
            y[i,j], ret[i,j] = direction, 0. if tie else np.log1p(r)
            scale = sigma[start-1] * np.sqrt(horizon)
            mfe[i,j], mae[i,j] = up/scale, down/scale
    return y, ret, mfe, mae, entry_sigma


def make_execution_labels(df1, bars, horizons, tf):
    """Привязывает будущие исходы к закрытым барам решения."""
    ts = df1['timestamp'].to_numpy()
    entry_times = bars['timestamp'].to_numpy() + tf * 60_000
    entries = np.searchsorted(ts, entry_times)
    has_minute = entries < len(ts)
    has_minute[has_minute] &= ts[entries[has_minute]] == entry_times[has_minute]
    entries[~has_minute] = -1
    # Округляем OHLC до точности HDF5, которую использует симулятор.
    o, hi, lo, close = (df1[c].to_numpy(dtype=np.float32).astype(np.float64)
                        for c in ('open', 'high', 'low', 'close'))
    *targets, sigma = _execution_labels(entries, np.asarray(horizons), o, hi, lo, close, minute_sigma(close))
    cols = {f'{name}_{h}': target[:, i] for name, target in zip(('y', 'ret', 'mfe', 'mae'), targets)
            for i, h in enumerate(horizons)}
    cols['label_sigma_1m'] = sigma
    # Объём минуты входа известен после решения и не входит в матрицу признаков.
    # Сохраняем такие точки при валидации и проверке, чтобы учитывать неисполненные заявки.
    traded = np.zeros(len(entries), dtype=bool)
    traded[has_minute] = df1['volume'].to_numpy(dtype=np.float32)[entries[has_minute]] > 0
    cols['entry_traded'] = traded
    return pd.concat([bars, pd.DataFrame(cols, index=bars.index)], axis=1)


# -------------------------------
# 6. Сборка датасета и дневной список монет
# -------------------------------
def build_dataset(title='data', timeframes=(1, 5, 60), horizons=(30, 120, 360, 720),
                  move=6, folds=5, symbols=None, hype=None):
    """
    Собирает один HDF5 со свечами, признаками, метками, рейтингом и границами фолдов.
    Монеты без файла / с битой сеткой пропускаются с отчётом, а не роняют сборку
    """
    filepath = f'{title}.h5'
    if Path(filepath).exists():
        raise ValueError(f'{filepath}: укажите новый файл для сборки.')
    ds.save_schema_version(filepath)
    symbols = read_symbols() if symbols is None else list(symbols)
    if 'BTC' not in symbols:
        symbols = ['BTC'] + symbols
    max_len = max(len(s) for s in symbols)
    work = f'{timeframes[1]}min'

    # Шаг 1. Собираем контекст BTC для всех монет.
    if not sym_path('BTC').exists():
        raise FileNotFoundError(f"BTC-контекст отсутствует: {sym_path('BTC')}")
    with waiting('Чтение минутной истории BTC'):
        btc_raw = parseSym('BTC')
    btc_frames, btc_ctx = {}, {}
    for tf in progress(timeframes, desc='Контекст BTC', unit='ТФ'):
        b = pd.DataFrame(aggregateNative(btc_raw, tf))
        if tf != 1:
            b = add_indicators(b, tf)
        btc_frames[tf] = b
        ds.create_dataset(filepath, 'BTC', f'{tf}min', b)
        if tf != 1:
            btc_ctx[tf] = make_btc_context(b, tf)
    del btc_raw
    done = ['BTC']

    # Шаг 2. Считаем индикаторы и метки каждой монеты.
    skipped = []
    pbar = progress(symbols, desc="История и признаки", unit="монет")
    for sym in pbar:
        pbar.set_postfix_str(sym.center(max_len))
        if sym == 'BTC':
            continue

        path = sym_path(sym)
        if not path.exists():
            skipped.append((sym, 'нет файла'))
            note(f"[{sym}] пропуск: нет файла")
            continue

        try:
            raw = parseSym(sym)
        except (pd.errors.EmptyDataError, ValueError, IndexError) as e:
            skipped.append((sym, str(e)))
            note(f"[{sym}] пропуск: {e}")
            continue
        try:
            df1 = pd.DataFrame(raw)
            for tf in timeframes:
                df = pd.DataFrame(aggregateNative(raw, tf))
                if df.empty:
                    raise ValueError(f'нет полных {tf}-минутных свечей')
                if tf == 1:
                    ds.create_dataset(filepath, sym, '1min', df)
                    continue
                btc = align_btc(btc_frames[tf], btc_ctx[tf], df['timestamp'].to_numpy(), tf * 60_000)
                df = add_indicators(df, tf, btc)
                if tf == timeframes[1]:
                    df = mark_events(df, tf, move=move, **(hype or {}))
                    df = make_execution_labels(df1, df, horizons, tf)
                ds.create_dataset(filepath, sym, f'{tf}min', df)
            done.append(sym)
        except (ValueError, KeyError) as e:
            skipped.append((sym, f'обработка: {e}'))
            note(f"[{sym}] пропуск: {e}")
        finally:
            del raw

    if len(done) < 2:
        raise RuntimeError("Не собралось ни одной монеты кроме BTC - проверь symbols/")

    # Шаг 3. Ранжируем монеты для отбора на следующие сутки.
    rebuild_universe(filepath, done, work)

    # Шаг 4. Строим фолды по истории монет, которые вошли в снимок.
    ds.save_symbols(filepath, done)
    t0, t1 = ds.bar_bounds(filepath, done, work)
    splits = ds.make_splits(t0, t1, folds=folds, embargo_min=max(horizons) + 60)
    ds.save_splits(filepath, splits)
    note(f"Готово: {filepath}\tмонет: {len(done)}\tфолдов: {len(splits)}")
    if skipped:
        note(f"Пропущено {len(skipped)}:")
        for s, why in skipped:
            note(f"  {s:12} {why}")
    return filepath


def universe_rows(sym, data, step):
    """Готовит оценки закрытых суток для следующего торгового дня."""
    if not len(data):
        return []
    days = data['timestamp'] // 86_400_000
    last = np.flatnonzero((data['timestamp'] + step) % 86_400_000 == 0)
    # Повторяем точность float32 из HDF5, чтобы при равных значениях предварительный рейтинг совпадал.
    score, ratio, ret = (np.asarray(data[k], dtype=np.float32) for k in ('hype_score', 'hype_to', 'hype_ret'))
    return [(days[i] + 1, sym, 0, score[i], ratio[i], ret[i])
            for i in last[np.isfinite(score[last])]]


def rank_universe(rows):
    """Ранжирует инструменты отдельно для каждых суток."""
    table = np.array(rows, dtype=ds.UNIV_DTYPE)
    table.sort(order=['day', 'score'])
    for day in np.unique(table['day']):
        idx = np.flatnonzero(table['day'] == day)[::-1]
        table['rank'][idx] = np.arange(len(idx))
    return table


def rebuild_universe(filepath, symbols, timeframe):
    """Пересчитывает дневной рейтинг из сохранённых признаков."""
    rows = []
    for sym in progress(symbols, desc='Дневной отбор монет', unit='монет'):
        if sym != 'BTC':
            data = ds.read_data(filepath, sym, timeframe,
                                ['timestamp', 'hype_score', 'hype_to', 'hype_ret'])
            rows.extend(universe_rows(sym, data, int(timeframe[:-3]) * 60_000))
    ds.save_universe(filepath, rank_universe(rows))
