"""Обучение зарегистрированной LogReg по цене и объёму и оценка мощности на фолдах 0–2."""
from datetime import datetime, timezone
import json
from hashlib import sha256

import h5py
import numpy as np

import datasets as ds
import workflow as p
import features as u
from models import HypeDataset, tabular_window
from .portfolio import DAY, HORIZONS, MIN, STEP, MinuteBars, Signal, paired, plan_days, replay


MODEL = '13_logreg'
CONFIG = {'C': 3.}
DEVELOPMENT = (0, 1, 2)
TRAINING_YEARS = 2
EXCLUDED = {'oi_chg_24h', 'oi_miss', 'pi', 'pi_miss', 'lsp_log', 'lsp_miss', 'oi_usd_log'}
FAST = tuple(c for c in u.FAST_FEATURES if c not in EXCLUDED)
STATIC = tuple(c for c in u.STATIC_FEATURES if c not in EXCLUDED)
SUMMARY = np.array([i for i, c in enumerate(FAST)
                    if c not in u.PRICE_CYCLE and not c.endswith(('_miss', '_sin', '_cos'))], dtype=int)
PILOT_READY = 45_000
WARMUP_DAYS = 9


def provenance(directory, source):
    """Проверяет происхождение выбранной модели и снимка."""
    settings_raw = (directory / 'settings.json').read_bytes()
    summary_raw = (directory / 'summary.json').read_bytes()
    settings, summary = json.loads(settings_raw), json.loads(summary_raw)
    if (summary['settings_id'] != sha256(settings_raw).hexdigest()
            or settings.get('dataset_schema') != ds.SCHEMA_VERSION or settings.get('dataset_id') != p.dataset_id(source)
            or settings['model'] != MODEL or summary['model'] != MODEL
            or summary['folds'] != list(DEVELOPMENT) or summary['horizons'] != list(HORIZONS)
            or settings['price_cycles'] is not True or summary['ranking'][0]['config'] != CONFIG
            or not any(c == CONFIG for c in settings['grid'])):
        raise ValueError('Ожидался отчёт подбора LogReg C=3 на фолдах 0–2 для текущего снимка.')
    return sha256(settings_raw + b'\0' + summary_raw).hexdigest()


def vector(frame, norm):
    """Вычисляет нормированный табличный вход модели."""
    hist = frame[list(FAST)].iloc[-48:].to_numpy(dtype=np.float32, copy=True)
    static = frame[list(STATIC)].iloc[-1:].to_numpy(dtype=np.float32, copy=True)
    for matrix, columns in ((hist, FAST), (static, STATIC)):
        ds.apply_norm(matrix, columns, norm)
        np.nan_to_num(matrix, copy=False, nan=0., posinf=8., neginf=-8.)
    return np.concatenate((tabular_window(hist, SUMMARY), static[0]))


def score(model, x):
    """Преобразует вероятности классов в направленный сигнал."""
    prob = model.predict(x)
    return prob[..., 2] - prob[..., 0]


def dataset(source, row, norm, split, symbols, training_window=None):
    """Создаёт выборку по правилам зарегистрированной модели."""
    return HypeDataset(filename=source, mode='tab', use_context=False, horizons=HORIZONS,
                       symbols=symbols, timeframe='5min', top_n=p.TOP_N, columns=FAST, ctx_columns=(),
                       static_columns=STATIC, split=split, fold=-1 if row is None else int(row['fold']),
                       fold_norms=(norm, {}), cache_size=None,
                       training_window=training_window)


def fit_logreg(train, label):
    """Обучает логистическую регрессию на подготовленной таблице."""
    if not len(train):
        raise ValueError(f'Пустая обучающая выборка · {label}')
    x, _, y, w, _ = p.t.materialize(train, label)
    model = p.m.build_model(MODEL, train.dims, random_state=p.SEED, **CONFIG)
    model.fit(x, y, w, horizons=HORIZONS)
    return model


def final_training_window(source, symbols):
    """Определяет границы завершённых меток перед регистрацией."""
    first, end = ds.bar_bounds(source, symbols, '5min')
    cutoff = datetime.fromtimestamp(end / 1000, timezone.utc)
    if cutoff.month == 2 and cutoff.day == 29:
        cutoff = cutoff.replace(day=28)
    begin = int(cutoff.replace(year=cutoff.year - TRAINING_YEARS).timestamp() * 1000)
    if first > begin:
        raise ValueError('В HDF5 нет двух календарных лет общей истории BTC и альткоинов.')
    return begin, end


def fit_final(source):
    """Переобучает модель на всей допустимой истории."""
    snapshot = p.dataset_id(source)
    symbols = ds.load_symbols(source)
    begin, end = final_training_window(source, symbols)
    norm = ds.fold_norm_stats(source, symbols, '5min', FAST + STATIC, end, begin=begin)
    train = dataset(source, None, norm, 'train', symbols, training_window=(begin, end))
    model = fit_logreg(train, 'Обучение финальной LogReg · два календарных года')
    first, last = [], []
    with h5py.File(source, 'r') as cache:
        for s_id in np.unique(train.sym_id):
            sym = train.symbols[s_id]
            indices = train.idx[train.sym_id == s_id]
            bar_times = cache[sym]['5min/timestamp']
            first.append(int(bar_times[indices[0]]) + STEP)
            last.append(int(bar_times[indices[-1]]) + STEP)
    if p.dataset_id(source) != snapshot:
        raise RuntimeError('Снимок HDF5 изменился во время финального обучения.')
    recorded = dict(years=TRAINING_YEARS, begin=begin, end=end, dataset_id=snapshot,
                    events=len(train), first_signal=min(first), last_signal=max(last))
    return dict(model=model, norm=norm, training=recorded)


def train_and_plan(source):
    """Обучает модель и оценивает требуемую длину наблюдений."""
    settings = json.loads(p.dataset_snapshot(source))
    if settings.get('hype') or settings['move'] != p.MOVE:
        raise ValueError('Для регистрации нужен снимок со стандартным отбором событий, как в сборщике сигналов.')
    symbol_list = ds.load_symbols(source)
    rows = {int(r['fold']): r for r in ds.load_splits(source) if int(r['fold']) in DEVELOPMENT}
    if tuple(sorted(rows)) != DEVELOPMENT:
        raise ValueError('Нужны исследовательские фолды 0, 1 и 2.')
    previous_end = 0
    windows, summaries = [], []
    initial_id = p.dataset_id(source)
    for fold in DEVELOPMENT:
        print(f'Фолд {fold} · обучение и оценка дисперсии', flush=True)
        row = rows[fold]
        cutoff, valid_from, valid_until, open_at, close_at = (
            int(row[k]) for k in ('tr_end', 'va_beg', 'va_end', 'te_beg', 'te_end'))
        if (not 0 < cutoff < valid_from < valid_until < open_at < close_at
                or valid_from - cutoff < max(HORIZONS) * MIN
                or open_at - valid_until < max(HORIZONS) * MIN or open_at < previous_end):
            raise ValueError('Нарушена хронология исследовательских фолдов.')
        previous_end = close_at
        begin, end = (open_at + DAY - 1) // DAY * DAY, close_at // DAY * DAY
        norm = ds.fold_norm_stats(source, symbol_list, '5min', FAST + STATIC, cutoff)
        train = dataset(source, row, norm, 'train', symbol_list)
        model = fit_logreg(train, f'Обучение LogReg · фолд {fold}')
        train_count = len(train)
        del train
        outer = dataset(source, row, norm, 'test', symbol_list)
        x, _, _, _, ids = p.t.materialize(outer, f'Оценка дисперсии · фолд {fold}')
        with h5py.File(source, 'r') as cache:
            signals = []
            if len(x):
                prediction = score(model, x)
                for sym_id in np.unique(outer.sym_id):
                    sym = outer.symbols[sym_id]
                    mask = outer.sym_id[ids] == sym_id
                    group = cache[sym]['5min']
                    indices = outer.idx[ids[mask]]
                    times, beta = group['timestamp'][indices] + STEP, group['beta'][indices]
                    for ts, b, values in zip(times, np.nan_to_num(beta, nan=0., posinf=0., neginf=0.),
                                             prediction[mask]):
                        signals.append(Signal(int(ts), int(ts) + PILOT_READY, sym, float(b), tuple(values)))
            series = {}

            def market(sym):
                """Возвращает минутные данные для расчёта выплат."""
                if sym not in series:
                    group = cache[sym]['1min']
                    ts = group['timestamp'][:]
                    a, b = np.searchsorted(ts, [begin - 7 * DAY, end])
                    series[sym] = MinuteBars(sym, {k: group[k][a:b].astype('f8')
                                                   for k in ('open', 'high', 'low', 'close', 'volume')}
                                             | {'timestamp': ts[a:b]})
                return series[sym]

            values, _, trades, _ = replay(signals, market, begin, end)
        windows.append(paired(values))
        summaries.append(dict(fold=fold, train_end=cutoff, begin=begin, end=end,
                              train_events=train_count, fills=len(trades), mean=windows[-1].mean(0).tolist()))
        print(f'Фолд {fold} · {train_count} обучающих событий · {len(trades)} сделок в пилоте', flush=True)
        del outer, x, ids, series
    if p.dataset_id(source) != initial_id:
        raise RuntimeError('Снимок HDF5 изменился во время подготовки.')
    days, diagnostics = plan_days(windows)
    package = fit_final(source)
    if package['training']['dataset_id'] != initial_id:
        raise RuntimeError('Снимок HDF5 изменился между пилотом и финальным обучением.')
    return package, days, dict(
        dataset_id=initial_id, windows=summaries, power=diagnostics)
