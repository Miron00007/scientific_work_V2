"""Схема HDF5, чтение признаков и временные разбиения."""
import h5py
import numpy as np
from presentation import progress

"""
data.h5
├── BTC/
│   ├── 1min          # сырьё: timestamp, OHLCVT + OI/PI/LSP
│   ├── 5min          # сырьё + фичи + метки (рабочий ТФ)
│   └── 60min         # сырьё + фичи (контекст)
├── ETH/
│   └── ...
└── _meta/
    ├── symbols       # список имён
    ├── universe      # point-in-time отбор: (day, sym, rank, score, tover, ret)
    └── splits        # purged walk-forward: (fold, tr_end, va_beg, va_end, te_beg, te_end)
"""

TS = 'timestamp'
META = '_meta'
SCHEMA_VERSION = 5


def check_schema(store):
    """Проверяет совместимость снимка с текущей схемой."""
    if store.attrs.get('schema_version') != SCHEMA_VERSION:
        raise ValueError(f'{store.filename}: требуется пересобрать снимок. '
                         'Запустите research --build-data --rebuild.')


def save_schema_version(filepath):
    """Записывает версию схемы в атрибуты HDF5."""
    with h5py.File(filepath, 'a') as hf:
        hf.attrs['schema_version'] = SCHEMA_VERSION


def create_dataset(filepath, sym, timeframe, df):
    """
    Создаёт (или перезаписывает) датасет для конкретного symbol/timeframe.
    timestamp - int64 milliseconds UTC. Никаких datetime64: единица измерения
    не должна зависеть от версии pandas.
    1min сжимаем (читаем всегда целиком), 5min/60min - нет: по ним режем окна
    в произвольном порядке, поэтому распаковка каждого окна замедлила бы обучение.
    """
    with h5py.File(filepath, 'a') as hf:
        sym_grp = hf.require_group(sym)
        if timeframe in sym_grp:
            del sym_grp[timeframe]
        tf_grp = sym_grp.create_group(timeframe)

        n = len(df)
        for col in df.columns:
            if col == TS:
                data, dtype = df[col].to_numpy(dtype='int64'), 'int64'
            else:
                data, dtype = df[col].to_numpy(dtype='float32'), 'float32'
            if timeframe == '1min' and n > 0:
                tf_grp.create_dataset(
                    col, data=data, dtype=dtype,
                    chunks=(min(4096, n),),
                    compression='gzip', compression_opts=4
                )
            else:
                tf_grp.create_dataset(col, data=data, dtype=dtype)


def read_data(filepath, sym, timeframe, columns):
    """Читает указанные колонки в структурированный массив."""
    with h5py.File(filepath, 'r') as hf:
        tf_grp = hf[sym][timeframe]
        dtype = [(col, tf_grp[col].dtype) for col in columns]
        out = np.empty(len(tf_grp[TS]), dtype=dtype)
        for col in columns:
            out[col] = tf_grp[col][:]
        return out


def read_matrix(filepath, sym, timeframe, columns):
    """
    Плотная матрица (N, F) float32 + вектор времени int64.
    Читается один раз на монету и живёт в RAM воркера - по окнам больше не ходим в HDF5
    """
    with h5py.File(filepath, 'r') as hf:
        tf_grp = hf[sym][timeframe]
        ts = tf_grp[TS][:]
        cols = list(columns)
        X = np.empty((len(ts), len(cols)), dtype=np.float32)
        for j, c in enumerate(cols):
            X[:, j] = tf_grp[c][:]
        return X, ts


# -------------------------------
# 1. Нормализация (только по train)
# -------------------------------
def fold_norm_stats(filepath, symbols, timeframe, columns, cutoff, *, begin=None):
    """Оценивает масштаб колонок по закрытым барам обучения."""
    stats = {}
    step = int(timeframe[:-3]) * 60_000
    with h5py.File(filepath, 'r') as f:
        groups = [f[s][timeframe] for s in symbols]
        spans = []
        for g in groups:
            ts = g[TS][:]
            start = 0 if begin is None else np.searchsorted(ts, begin)
            end = np.searchsorted(ts, cutoff - step, side='right')
            spans.append((start, end))
        for col in progress(columns, desc=f'Нормировка {timeframe}', unit='признаков'):
            parts = [g[col][a:b] for g, (a, b) in zip(groups, spans) if a < b and col in g]
            finite = np.concatenate(parts) if parts else np.empty(0)
            finite = finite[np.isfinite(finite)]
            if len(finite):
                low, med, high = np.percentile(finite, [25, 50, 75])
                stats[col] = (float(med), float(high-low) if high-low >= 1e-8 else 1.)
            else:
                stats[col] = (0., 1.)
    return stats


def apply_norm(X, cols, stats, clip=8.0):
    """На месте, in-place. Выбросы режем по ±8 IQR, а не даём им рвать градиенты"""
    for j, c in enumerate(cols):
        med, iqr = stats[c]
        X[:, j] = np.clip((X[:, j] - med) / iqr, -clip, clip)
    return X


# -------------------------------
# 2. Point-in-time вселенная
# -------------------------------
UNIV_DTYPE = [('day', 'i8'), ('sym', 'S32'), ('rank', 'i4'),
              ('score', 'f4'), ('tover', 'f8'), ('ret', 'f4')]


def save_universe(filepath, table):
    """Сохраняет дневной рейтинг инструментов."""
    with h5py.File(filepath, 'a') as hf:
        grp = hf.require_group(META)
        if 'universe' in grp:
            del grp['universe']
        grp.create_dataset('universe', data=np.asarray(table, dtype=UNIV_DTYPE))


def load_universe(filepath, top_n=15):
    """Читает лидеров рейтинга за каждый день."""
    with h5py.File(filepath, 'r') as hf:
        t = hf[f'{META}/universe'][:]
    return t[t['rank'] < top_n].astype([
        (name, 'U32' if name == 'sym' else t.dtype[name]) for name in t.dtype.names
    ])


# -------------------------------
# 3. Последовательные фолды с разрывами между выборками
# -------------------------------
SPLIT_DTYPE = [('fold', 'i4'), ('tr_end', 'i8'),
               ('va_beg', 'i8'), ('va_end', 'i8'),
               ('te_beg', 'i8'), ('te_end', 'i8')]


def bar_bounds(filepath, symbols, timeframe):
    """Находит границы доступной истории по инструментам."""
    with h5py.File(filepath, 'r') as hf:
        spans = {}
        for sym in symbols:
            bars = hf[sym][timeframe][TS]
            spans[sym] = (int(bars[0]), int(bars[-1]))
    return span_bounds(spans, int(timeframe[:-3]) * 60_000)


def span_bounds(spans, step):
    """Определяет общий интервал наблюдений с учётом шага свечи."""
    altcoin_spans = [span for sym, span in spans.items() if sym != 'BTC']
    btc_start, btc_end = spans['BTC']
    start = max(btc_start, min(start for start, _ in altcoin_spans))
    end = min(btc_end, max(end for _, end in altcoin_spans)) + step
    return start, end


def window_mask(decision, start, end, duration, first_decision):
    """Оставляет решения с полным горизонтом внутри периода."""
    return (decision >= max(start, first_decision)) & (decision + duration <= end)


def make_splits(t0, t1, folds=5, val_days=21, test_days=21, embargo_min=780):
    """
    Временной walk-forward с purge и embargo.
    embargo >= max horizon + шаг сетки: иначе метка обучающего окна
    залезает в валидацию и модель подглядывает в будущее
    """
    day = 86_400_000
    emb = embargo_min * 60_000
    block = val_days * day + test_days * day
    if min(folds, val_days, test_days) <= 0 or embargo_min < 0:
        raise ValueError('Число фолдов и размеры окон должны быть положительными, разрыв неотрицательным.')

    out = []
    # Последний фолд заканчивается на t1, остальные сдвигаем назад
    for k in range(folds):
        te_end = t1 - k * block
        te_beg = te_end - test_days * day
        va_end = te_beg - emb
        va_beg = va_end - val_days * day
        tr_end = va_beg - emb
        if tr_end <= t0:
            break
        out.append((folds - 1 - k, tr_end, va_beg, va_end, te_beg, te_end))
    if len(out) != folds:
        raise ValueError(f'Недостаточно общей истории для walk-forward: доступно фолдов {len(out)} из {folds}.')
    return np.asarray(sorted(out), dtype=SPLIT_DTYPE)


def save_splits(filepath, splits):
    """Записывает границы временных выборок."""
    with h5py.File(filepath, 'a') as hf:
        grp = hf.require_group(META)
        if 'splits' in grp:
            del grp['splits']
        grp.create_dataset('splits', data=splits)


def load_splits(filepath):
    """Загружает границы обучения и проверок."""
    with h5py.File(filepath, 'r') as hf:
        return hf[f'{META}/splits'][:]


def save_symbols(filepath, symbols):
    """Сохраняет состав снимка."""
    with h5py.File(filepath, 'a') as hf:
        grp = hf.require_group(META)
        if 'symbols' in grp:
            del grp['symbols']
        grp.create_dataset('symbols', data=np.asarray(symbols, dtype='S32'))


def load_symbols(filepath):
    """Читает имена инструментов из снимка."""
    with h5py.File(filepath, 'r') as hf:
        return list(hf[f'{META}/symbols'].asstr()[:])
