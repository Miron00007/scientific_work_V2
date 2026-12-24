"""Единая выборка для всех форм входа. Момент решения — закрытие пятиминутки."""
from dataclasses import asdict
from hashlib import file_digest
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from execution import DAY, MIN, TradePaths
from experiments.payoff_study import BASE, STRESS, PORTFOLIO, Window, gather, write_json
from experiments.protocol import UsedWindow, project_calendar, protected_start
from features import space_events
from workflow import require_dataset

BLOCK = 42 * DAY
N_DEV, N_CHECK = 5, 3
LENGTHS = (12, 48, 144, 288)
CORE = ('ret_1', 'ret_1h', 'sigma', 'clv', 'to_ratio')
CONTEXT = (*CORE, 'ret_6h', 'ret_24h', 'pos_24h', 'to_24h_log', 'btc_ret_1h', 'btc_ret_24h', 'atr_rel')
V1 = ('macd_rel', 'vwma_dev')
TECH = ('rsi', 'ema_dev', 'cmf', 'adx', 'range_atr', 'cons_squeeze', 'corr_btc', 'avwap_dev')
EXTRA = ('oi_chg_24h', 'lsp_log', 'pi', 'oi_miss', 'lsp_miss', 'pi_miss')
GROUPS = {'core': CORE, 'context': CONTEXT, 'v1': CONTEXT + V1,
          'tech': CONTEXT + TECH, 'oi': CONTEXT + EXTRA, 'all': CONTEXT + V1 + TECH + EXTRA}
COLUMNS = GROUPS['all']


def windows(cutoff):
    """Отступает от защищённого периода и оставляет сутки между метками и проверкой."""
    end = cutoff // DAY * DAY
    start = end - (N_DEV + N_CHECK) * BLOCK
    return [Window(i, t - DAY, t, t + BLOCK) for i, t in enumerate(range(start, end, BLOCK))]


def v1_indicators(close, volume):
    """Переносит MACD и VWMA из V1 в относительные единицы для разных цен."""
    c, v = pd.Series(close, dtype=float), pd.Series(volume, dtype=float)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    vwma = (c * v).rolling(15).sum() / v.rolling(15).sum().replace(0, np.nan)
    return dict(macd_rel=macd / c, vwma_dev=(c - vwma) / c)


def sequences(group, decisions):
    """Берёт только закрытые бары. Данные позиционирования дополнительно отстают на 15 мин."""
    ts = group['timestamp'][:] + 5 * MIN
    last = np.searchsorted(ts, decisions)
    start = last - max(LENGTHS) + 1
    if (start < 3).any() or not np.array_equal(ts[last], decisions) or (np.diff(ts) != 5 * MIN).any():
        raise ValueError('Нарушена сетка входов')
    rows = start[:, None] + np.arange(max(LENGTHS))
    extra = v1_indicators(group['close'][:], group['volume'][:])
    x = np.empty((*rows.shape, len(COLUMNS)), dtype=np.float32)
    for j, key in enumerate(COLUMNS):
        values = extra[key].to_numpy() if key in extra else group[key][:]
        x[:, :, j] = values[rows - 3 if key in EXTRA else rows]
    return x


def prepare(folder: Path):
    """Сохраняет неизменные входы и обе траектории исполнения для серии."""
    source = require_dataset()
    version = source.stat()
    folds = windows(protected_start(source)[0])
    with h5py.File(source, 'r') as cache:
        manifest = json.loads(cache.attrs['source_manifest'])
        if manifest.get('hype') or manifest['move'] != 6 or manifest['timeframes'] != [1, 5, 60]:
            raise ValueError('Для сравнения нужен снимок со стандартными условиями отбора V2')
    with source.open('rb') as stream:
        snapshot = file_digest(stream, 'sha256').hexdigest()
    events, paths = gather(source, folds)
    selected, matrices = [], []
    with h5py.File(source, 'r') as cache:
        for symbol, frame in events.groupby('symbol', sort=True):
            times = frame.close_ms.to_numpy()
            keep = space_events(np.ones(len(times), dtype=bool), times, BASE.horizon * MIN)
            selected.extend(frame.index[keep])
            matrices.append(sequences(cache[symbol]['5min'], times[keep]))
    if (version.st_size, version.st_mtime_ns) != (source.stat().st_size, source.stat().st_mtime_ns):
        raise ValueError('Снимок изменился во время подготовки')
    sample = events.iloc[selected]
    times = sample.close_ms.to_numpy()
    project_calendar().observe([UsedWindow(int(times.min()), folds[-1].end, 'development',
                                'study/' + folder.name, {'snapshot': snapshot})], enforce_pending=True)
    folder.mkdir(parents=True, exist_ok=False)
    np.save(folder / 'x.npy', np.concatenate(matrices))
    np.savez(folder / 'events.npz', time=times, symbol=sample.symbol.to_numpy(dtype=str),
             impulse=np.sign(sample.hype_ret.to_numpy()).astype(int))
    for name, result in paths.items():
        np.savez(folder / (name + '.npz'), **vars(result.select(selected)))
    write_json(folder / 'panel.json', dict(snapshot=snapshot, events=len(times), symbols=sample.symbol.nunique(),
               windows=list(map(asdict, folds)), groups=GROUPS, base=asdict(BASE), stress=asdict(STRESS),
               portfolio=asdict(PORTFOLIO)))
    print(f'{len(times)} событий, {sample.symbol.nunique()} инструментов', flush=True)


def read_paths(folder, name):
    """Восстанавливает из числовых массивов результаты исполнения обеих сторон."""
    with np.load(folder / (name + '.npz')) as data:
        return TradePaths(**data)

