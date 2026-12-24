"""Выборки событий, архитектуры и функции потерь."""
import h5py
import numpy as np
import sys
from functools import cached_property
from execution import Execution
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from collections import OrderedDict

import datasets as ds
import features as inputs
from paths import ACTIVE_DATASET
from presentation import note, progress, waiting


def tabular_window(history, summary):
    """Кодирует 48 последних нормированных пятиминуток для обучения и прогноза."""
    filtered = history[:, summary]
    return np.concatenate((history[-1], filtered[-12:].mean(0),
                           filtered.mean(0), filtered.std(0)))

"""
-------------------------------
Формы выходов моделей
-------------------------------
Соглашение о выходах, чтобы train.py был один для всех:
    model.task == 'reg'   -> (B, H)      нормированная доходность
    model.task == 'cls'   -> (B, H, 3)   логиты {-1, 0, +1}
    model.task == 'multi' -> (B, H, 8)   квантили(3) + логиты(3) + mfe/mae(2)
Все seq-модели принимают (xf, xs, st), табличные - только xf.
"""


# -------------------------------
# 1. Датасет
# -------------------------------
class HypeDataset(Dataset):
    """
    Окна только там, где событие прошло причинный отбор и монета была
    в дневном top-N. Никакого random.shuffle по монетам и никакого
    подглядывания в будущее: индекс строится по времени и по метке события.
    """

    def __init__(self, filename=ACTIVE_DATASET, symbols=None, timeframe='5min',
                 ctx_tf='60min', lookback=288, ctx_lookback=168,
                 columns=None, ctx_columns=None, static_columns=None,
                 horizons=(30, 120, 360, 720), split='train', fold=-1,
                 mode='seq', top_n=15, cache_size=6, halflife_days=120, seed=228,
                 use_context=True, training_window=None, *, fold_norms):
        """Проверяет входы и индексирует события выбранного периода."""
        self.filename = filename
        self.timeframe, self.ctx_tf = timeframe, ctx_tf
        self.tf_min = int(timeframe[:-3])
        self.fast_step = self.tf_min * 60_000
        self.lookback, self.ctx_lookback = lookback, ctx_lookback
        self.horizons = list(horizons)
        self.mode = mode
        self.use_context = use_context and mode == 'seq'
        with h5py.File(filename, 'r') as store:
            ds.check_schema(store)
        self.cache_size = cache_size
        self.symbols = symbols or ds.load_symbols(filename)
        self.symbols = [s for s in self.symbols if s != '_meta']
        if not self.symbols:
            raise RuntimeError("В датасете нет ни одной монеты")

        self.columns = list(columns) if columns is not None else inputs.feature_cols(timeframe)
        self.ctx_columns = list(ctx_columns) if ctx_columns is not None else inputs.feature_cols(ctx_tf)
        self.static_columns = list(inputs.STATIC_FEATURES if static_columns is None else static_columns)
        self.tab_summary = np.array([i for i, c in enumerate(self.columns)
                                     if not c.endswith(('_miss', '_sin', '_cos'))], dtype=int)
        self.norm, self.ctx_norm = fold_norms
        if training_window is not None:
            if split != 'train' or fold != -1:
                raise ValueError('Явное окно доступно для обучения вне фолдов.')
            self.t0, self.t1 = map(int, training_window)
            if not 0 <= self.t0 < self.t1:
                raise ValueError('Нарушен порядок границ окна обучения.')
            self.fold = None
        else:
            splits = ds.load_splits(filename)
            rows = splits[splits['fold'] == fold] if fold >= 0 else splits
            if not len(rows):
                raise ValueError(f'{filename}: фолд {fold} отсутствует.')
            row = rows[-1]
            self.fold = int(row['fold'])
            bounds = {'train': (0, int(row['tr_end'])),
                      'val': (int(row['va_beg']), int(row['va_end'])),
                      'test': (int(row['te_beg']), int(row['te_end']))}
            self.t0, self.t1 = bounds[split]

        # --- point-in-time вселенная ---
        univ = ds.load_universe(filename, top_n=top_n)
        allowed = {}
        for r in univ:
            allowed.setdefault(int(r['day']), set()).add(str(r['sym']))
        self.allowed = allowed

        self._cache = OrderedDict()
        self.sym_id, self.idx = [], []
        self._build_index(halflife_days, split)
        rng = np.random.default_rng(seed)
        self.order = rng.permutation(len(self.idx)) if split == 'train' \
            else np.arange(len(self.idx))

    # ---------- индекс ----------
    def _build_index(self, halflife_days, split):
        """Сопоставляет события с доступными последовательностями и метками."""
        lab = [f'{key}_{h}' for h in self.horizons for key in ('y', 'ret')]
        duration = max(self.horizons) * 60_000
        fast_length = 48 if self.mode == 'tab' else self.lookback
        need = ['timestamp', 'label_sigma_1m', 'event_causal'] + lab
        if split == 'train':
            need.append('entry_traded')
        self.weights = []
        label = f'Окна {split}' if self.fold is None else f'Окна {split} · фолд {self.fold}'
        for s_id, sym in enumerate(progress(self.symbols, desc=label,
                                        unit='монет')):
            if sym == 'BTC':
                continue
            d = ds.read_data(self.filename, sym, self.timeframe, need)
            ts = d['timestamp']
            if len(ts) < fast_length:
                continue

            sigma = d['label_sigma_1m']
            ok = d['event_causal'].astype(bool) & np.isfinite(sigma) & (sigma > 0)
            for h in self.horizons:
                ok &= np.isfinite(d[f'y_{h}']) & np.isfinite(d[f'ret_{h}'])
            if split == 'train':
                ok &= d['entry_traded'] == 1
            decision = ts + self.fast_step
            ok[:fast_length - 1] = False
            first = self.btc_fast_start + fast_length * self.fast_step + 86_400_000
            if self.use_context:
                slow_ts = ds.read_data(self.filename, sym, self.ctx_tf, ['timestamp'])['timestamp']
                if len(slow_ts) < self.ctx_lookback:
                    continue
                slow_step = int(self.ctx_tf[:-3]) * 60_000
                first = max(first, slow_ts[self.ctx_lookback - 1] + slow_step,
                            self.btc_start + self.ctx_lookback * slow_step + 86_400_000)
            ok &= ds.window_mask(decision, self.t0, self.t1, duration, first)

            days = decision // 86_400_000
            cand = np.flatnonzero(ok)
            cand = np.array([i for i in cand
                             if sym in self.allowed.get(int(days[i]), ())], dtype=np.int64)
            if len(cand) == 0:
                continue

            if split == 'train':
                start = decision[cand]
                rec = np.exp2(-(self.t1 - start) / (86_400_000 * halflife_days))
                weights = self._uniqueness(start, duration) * rec
            else:
                weights = np.ones(len(cand))
            self.weights.extend(weights)

            self.sym_id.extend([s_id] * len(cand))
            self.idx.extend(cand.tolist())

        self.sym_id = np.asarray(self.sym_id, dtype=np.int16)
        self.idx = np.asarray(self.idx, dtype=np.int32)
        self.weights = np.asarray(self.weights, dtype=np.float32)
        if len(self.weights):
            self.weights /= self.weights.mean()

    @staticmethod
    def _uniqueness(starts, duration):
        """Усредняет обратное число перекрывающихся меток на интервале каждого события."""
        times, indexes = np.unique(np.concatenate([starts, starts + duration]), return_inverse=True)
        begin, end = np.split(indexes, 2)
        changes = np.bincount(begin, minlength=len(times)) - np.bincount(end, minlength=len(times))
        active = np.cumsum(changes)[:-1]
        weights = np.diff(times) / np.maximum(active, 1)
        integral = np.concatenate([[0.], np.cumsum(weights)])
        return (integral[end] - integral[begin]) / duration

    def __len__(self):
        """Возвращает количество отобранных событий."""
        return len(self.idx)

    @cached_property
    def btc_start(self):
        """Находит начало доступного контекста BTC."""
        return int(ds.read_data(self.filename, 'BTC', self.ctx_tf, ['timestamp'])['timestamp'][0])

    @cached_property
    def btc_fast_start(self):
        """Находит первую доступную пятиминутку BTC."""
        return int(ds.read_data(self.filename, 'BTC', self.timeframe, ['timestamp'])['timestamp'][0])

    @cached_property
    def execution(self):
        """Готовит минутное исполнение для событий выборки."""
        return Execution.from_bars(self.filename, np.asarray(self.symbols)[self.sym_id],
                                   self.idx, self.timeframe, self.horizons, self.t0, self.t1)

    # ---------- кэш матриц на воркер ----------
    @staticmethod
    def _window_rows(ends, length, n):
        # Пересекающиеся окна храним один раз. Разрывы между окнами можно выбросить.
        """Отмечает строки, попавшие в выбранные окна."""
        changes = np.zeros(n + 1, dtype=np.int32)
        np.add.at(changes, ends - length + 1, 1)
        np.add.at(changes, ends + 1, -1)
        rows = np.flatnonzero(np.cumsum(changes[:-1]) > 0)
        return rows, np.searchsorted(rows, ends)

    def _load(self, s_id):
        """Загружает признаки и метки одного инструмента в кеш."""
        sym = self.symbols[s_id]
        if sym in self._cache:
            self._cache.move_to_end(sym)
            return self._cache[sym]

        Xf, tsf = ds.read_matrix(self.filename, sym, self.timeframe, self.columns)
        ds.apply_norm(Xf, self.columns, self.norm)
        Xf = np.nan_to_num(Xf, nan=0.0, posinf=8.0, neginf=-8.0)
        Pf = None
        if self.mode == 'seq':
            Pf, _ = ds.read_matrix(self.filename, sym, self.timeframe,
                                   ['open', 'high', 'low', 'close', 'atr_rel'])

        st, _ = ds.read_matrix(self.filename, sym, self.timeframe, self.static_columns)
        ds.apply_norm(st, self.static_columns, self.norm)
        st = np.nan_to_num(st, nan=0.0)
        lab = ds.read_data(self.filename, sym, self.timeframe,
                           inputs.label_cols(self.horizons) + ['label_sigma_1m'])

        start, stop = np.searchsorted(self.sym_id, [s_id, s_id + 1])
        events = self.idx[start:stop]
        Xs = Ps = slow_end = None
        if self.use_context:
            Xs, tss = ds.read_matrix(self.filename, sym, self.ctx_tf, self.ctx_columns)
            ds.apply_norm(Xs, self.ctx_columns, self.ctx_norm)
            np.nan_to_num(Xs, copy=False, nan=0.0, posinf=8.0, neginf=-8.0)
            Ps, _ = ds.read_matrix(self.filename, sym, self.ctx_tf,
                                   ['open', 'high', 'low', 'close', 'atr_rel'])
            closed = tsf[events] + (self.tf_min - int(self.ctx_tf[:-3])) * 60_000
            ends = np.searchsorted(tss, closed, side='right') - 1
            slow_rows, slow_end = self._window_rows(ends, self.ctx_lookback, len(Xs))
            Xs, Ps = Xs[slow_rows], Ps[slow_rows]
        length = self.lookback if self.mode == 'seq' else 48
        rows, fast_end = self._window_rows(events, length, len(Xf))
        pack = (start, Xf[rows], Pf[rows] if Pf is not None else None, Xs, Ps, fast_end, slow_end,
                st[events], lab[events])
        self._cache[sym] = pack
        while self.cache_size is not None and len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return pack

    @staticmethod
    def _path(P, i, L):
        """
        Ценовой путь ОКНА относительно последнего close, в ATR.
        Так сохраняется тренд внутри окна при нормировке.
        """
        w = P[i - L + 1:i + 1]
        base = w[-1, 3]
        # Лог-доходность уже относительная. atr_rel равен ATR / close.
        relative_atr = max(w[-1, 4], 1e-8)
        return np.log(np.maximum(w[:, :4], 1e-10) / base) / relative_atr

    def __getitem__(self, k):
        """Формирует входы, цели и вес одного события."""
        j = self.order[k]
        start, Xf, Pf, Xs, Ps, fast_end, slow_end, st, lab = self._load(self.sym_id[j])
        event = j - start
        i = fast_end[event]

        # --- метки ---
        sig = float(lab['label_sigma_1m'][event])
        y_reg, y_cls, aux = [], [], []
        for h in self.horizons:
            sh = sig * np.sqrt(h) + 1e-10
            y_reg.append(float(lab[f'ret_{h}'][event]) / sh)
            y_cls.append(int(lab[f'y_{h}'][event]) + 1)
            aux.append([float(lab[f'mfe_{h}'][event]), float(lab[f'mae_{h}'][event])])
        y_reg = torch.tensor(y_reg, dtype=torch.float32)
        y_cls = torch.tensor(y_cls, dtype=torch.long)
        aux = torch.tensor(np.nan_to_num(aux), dtype=torch.float32)
        w = torch.tensor(self.weights[j], dtype=torch.float32)
        s_vec = torch.from_numpy(np.clip(st[event], -8, 8)).float()
        targets = (s_vec, y_reg, y_cls, aux, w, int(j))

        if self.mode == 'tab':
            xt = torch.from_numpy(tabular_window(Xf[i - 47:i + 1], self.tab_summary)).float()
            return xt, torch.zeros(1, 1), *targets

        xf = np.concatenate([Xf[i - self.lookback + 1:i + 1],
                             self._path(Pf, i, self.lookback)], axis=1)
        if not self.use_context:
            return torch.from_numpy(np.ascontiguousarray(xf)).float(), torch.zeros(1, 1), *targets
        # Контекст строго назад: последний закрытый 60min бар на момент входа
        k_s = slow_end[event]
        xs = np.concatenate([Xs[k_s - self.ctx_lookback + 1:k_s + 1],
                             self._path(Ps, k_s, self.ctx_lookback)], axis=1)
        return (torch.from_numpy(np.ascontiguousarray(xf)).float(),
                torch.from_numpy(np.ascontiguousarray(xs)).float(),
                *targets)

    @property
    def dims(self):
        """Описывает размеры входов и число горизонтов."""
        return dict(fast=len(self.columns) + 4, slow=len(self.ctx_columns) + 4,
                    static=len(self.static_columns),
                    tab=len(self.columns) + 3 * len(self.tab_summary) + len(self.static_columns),
                    horizons=len(self.horizons))


# -------------------------------
# 2. Кирпичи
# -------------------------------
class ResBlock(nn.Module):
    """Причинный dilated-блок: padding слева, будущее не подтекает даже внутри окна"""

    def __init__(self, c, d, p=0.15):
        """Настраивает слои и размерности входов."""
        super().__init__()
        self.pad = 2 * d
        self.c1 = nn.Conv1d(c, c, 3, dilation=d)
        self.c2 = nn.Conv1d(c, c, 3, dilation=d)
        self.n1 = nn.BatchNorm1d(c)
        self.n2 = nn.BatchNorm1d(c)
        self.do = nn.Dropout(p)

    def forward(self, x):
        """Преобразует входной пакет в выходное представление слоя."""
        h = self.do(F.gelu(self.n1(self.c1(F.pad(x, (self.pad, 0))))))
        h = self.do(F.gelu(self.n2(self.c2(F.pad(h, (self.pad, 0))))))
        return x + h


class AttnPool(nn.Module):
    """Объединяет шаги ряда с обучаемыми весами внимания."""
    def __init__(self, c):
        """Настраивает слои и размерности входов."""
        super().__init__()
        self.score = nn.Conv1d(c, 1, 1)

    def forward(self, x):
        """Преобразует входной пакет в выходное представление слоя."""
        w = torch.softmax(self.score(x), dim=-1)
        return (x * w).sum(-1)


class Head(nn.Module):
    """Одна голова на все горизонты сразу - дешевле и регуляризует лучше"""

    def __init__(self, d, h, out, p=0.2):
        """Настраивает слои и размерности входов."""
        super().__init__()
        self.h, self.out = h, out
        self.net = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Dropout(p),
                                 nn.Linear(128, h * out))

    def forward(self, z):
        """Преобразует входной пакет в выходное представление слоя."""
        return self.net(z).view(-1, self.h, self.out)


# -------------------------------
# 3. Архитектуры для сравнения
# -------------------------------
class LinearGD(nn.Module):
    """Линейная регрессия для нормированной доходности."""
    task = 'reg'

    def __init__(self, dims, **kw):
        """Настраивает слои и размерности входов."""
        super().__init__()
        self.h = dims['horizons']
        self.net = nn.Sequential(nn.LayerNorm(dims['tab']),
                                 nn.Linear(dims['tab'], self.h))

    def forward(self, xf, xs=None, st=None):
        """Вычисляет прогнозы по входному пакету."""
        return self.net(torch.cat([xf, st], dim=-1) if st is not None else xf)


class LogitGD(nn.Module):
    """Линейный классификатор первого касания барьера."""
    task = 'cls'

    def __init__(self, dims, **kw):
        """Настраивает слои и размерности входов."""
        super().__init__()
        self.h = dims['horizons']
        self.net = nn.Sequential(nn.LayerNorm(dims['tab']),
                                 nn.Linear(dims['tab'], self.h * 3))

    def forward(self, xf, xs=None, st=None):
        """Вычисляет прогнозы по входному пакету."""
        return self.net(torch.cat([xf, st], dim=-1) if st is not None else xf).view(-1, self.h, 3)


class MLP(nn.Module):
    """Многослойная сеть для табличных входов."""
    task = 'cls'

    def __init__(self, dims, width=256, depth=3, p=0.25, **kw):
        """Настраивает слои и размерности входов."""
        super().__init__()
        self.h = dims['horizons']
        layers, d = [nn.LayerNorm(dims['tab'])], dims['tab']
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.GELU(), nn.Dropout(p)]
            d = width
        self.body = nn.Sequential(*layers)
        self.head = Head(d, self.h, 3, p)

    def forward(self, xf, xs=None, st=None):
        """Вычисляет прогнозы по входному пакету."""
        return self.head(self.body(torch.cat([xf, st], dim=-1) if st is not None else xf))


class InceptionBlock(nn.Module):
    """Извлекает локальные признаки свёртками четырёх масштабов."""
    def __init__(self, c, p=0.15):
        """Настраивает слои и размерности входов."""
        super().__init__()
        self.b1 = nn.Conv1d(c, c // 4, 1)
        self.b3 = nn.Conv1d(c, c // 4, 3, padding=1)
        self.b5 = nn.Conv1d(c, c // 4, 5, padding=2)
        self.b9 = nn.Conv1d(c, c // 4, 9, padding=4)
        self.n = nn.BatchNorm1d(c)
        self.do = nn.Dropout(p)

    def forward(self, x):
        """Преобразует входной пакет в выходное представление слоя."""
        h = torch.cat([self.b1(x), self.b3(x), self.b5(x), self.b9(x)], 1)
        return self.do(F.gelu(self.n(h))) + x


class CNN1D(nn.Module):
    """Сопоставляет локальные изменения на нескольких масштабах."""
    task = 'cls'

    def __init__(self, dims, c=48, p=0.15, blocks=4, **kw):
        """Настраивает слои и размерности входов."""
        super().__init__()
        self.h = dims['horizons']
        self.stem = nn.Conv1d(dims['fast'], c, 7, stride=2, padding=3)
        self.blocks = nn.Sequential(*[InceptionBlock(c, p) for _ in range(blocks)])
        self.pool = AttnPool(c)
        self.head = Head(c, self.h, 3, p)

    def forward(self, xf, xs=None, st=None):
        """Вычисляет прогнозы по входному пакету."""
        h = self.blocks(self.stem(xf.transpose(1, 2)))
        return self.head(self.pool(h))


class TCN(nn.Module):
    """Причинная TCN с расширенными свёртками. Поле обзора равно 1 + 4*(2^k - 1) для k блоков."""
    task = 'cls'

    def __init__(self, dims, c=48, dil=(1, 2, 4, 8, 16, 32, 64), p=0.15, stride=1, **kw):
        """Настраивает слои и размерности входов."""
        super().__init__()
        self.h = dims['horizons']
        self.stem = nn.Conv1d(dims['fast'], c, stride, stride=stride)
        self.body = nn.Sequential(*[ResBlock(c, d, p) for d in dil])
        self.pool = AttnPool(c)
        self.head = Head(c, self.h, 3, p)

    def forward(self, xf, xs=None, st=None):
        """Вычисляет прогнозы по входному пакету."""
        offset = xf.size(1) % self.stem.stride[0]
        h = self.body(self.stem(xf[:, offset:].transpose(1, 2)))
        return self.head(self.pool(h))


def recurrent_last(rnn, sequence):
    # В Windows драйвер cuDNN RNN может аварийно завершить процесс после обучения.
    """Возвращает последнее состояние последовательности с учётом особенностей CUDA в Windows."""
    if sys.platform == 'win32' and sequence.is_cuda:
        with torch.backends.cudnn.flags(enabled=False), torch.autocast('cuda', enabled=False):
            out, _ = rnn(sequence.float())
    else:
        out, _ = rnn(sequence)
    return out[:, -1]


class GRUNet(nn.Module):
    """Кодирует последовательность свёрткой и рекуррентным слоем GRU."""
    task = 'cls'
    recurrent_layer = nn.GRU

    def __init__(self, dims, hidden=128, layers=2, p=0.1, stride=2, **kw):
        """Настраивает слои и размерности входов."""
        super().__init__()
        self.h = dims['horizons']
        self.stem = nn.Conv1d(dims['fast'], 32, 2 * stride + 1, stride=stride, padding=stride)
        self.rnn = self.recurrent_layer(32, hidden, layers, batch_first=True,
                                        dropout=p if layers > 1 else 0.0)
        self.head = Head(hidden, self.h, 3, p)

    def forward(self, xf, xs=None, st=None):
        """Вычисляет прогнозы по входному пакету."""
        h = self.stem(xf.transpose(1, 2)).transpose(1, 2)
        return self.head(recurrent_last(self.rnn, h))


class LSTMNet(GRUNet):
    """Использует те же входы, начальную свёртку и выходной слой, что и вариант GRU."""
    recurrent_layer = nn.LSTM


class ConvGRU(nn.Module):
    """Объединяет свёртки с шагом и рекуррентный слой GRU."""
    task = 'cls'

    def __init__(self, dims, hidden=128, layers=2, p=0.1, stride=2, **kw):
        """Настраивает слои и размерности входов."""
        super().__init__()
        self.h = dims['horizons']
        self.conv = nn.Sequential(
            nn.Conv1d(dims['fast'], 32, 2 * stride + 1, stride=stride, padding=stride),
            nn.BatchNorm1d(32), nn.GELU(),
            nn.Conv1d(32, 64, 5, dilation=2, padding=4),
            nn.BatchNorm1d(64), nn.GELU(), nn.Dropout(p))
        self.rnn = nn.GRU(64, hidden, layers, batch_first=True,
                          dropout=p if layers > 1 else 0.0)
        self.head = Head(hidden, self.h, 3, p)

    def forward(self, xf, xs=None, st=None):
        """Вычисляет прогнозы по входному пакету."""
        h = self.conv(xf.transpose(1, 2)).transpose(1, 2)
        return self.head(recurrent_last(self.rnn, h))


class PatchTransformer(nn.Module):
    """Применяет внимание к фрагментам временного ряда."""
    task = 'cls'

    def __init__(self, dims, d=64, depth=3, heads=4, patch=12, stride=6, p=0.15, lookback=288, **kw):
        """Настраивает слои и размерности входов."""
        super().__init__()
        self.h = dims['horizons']
        self.patch, self.stride = patch, stride
        self.embed = nn.Linear(dims['fast'] * patch, d)
        if not 0 < stride <= patch <= lookback:
            raise ValueError('PatchTransformer требует 0 < stride <= patch <= lookback')
        n_patches = (lookback - patch) // stride + 1
        self.pos = nn.Parameter(torch.zeros(1, n_patches, d))
        layer = nn.TransformerEncoderLayer(d, heads, d * 4, p, batch_first=True,
                                           norm_first=True, activation='gelu')
        self.enc = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.head = Head(d, self.h, 3, p)

    def forward(self, xf, xs=None, st=None):
        """Вычисляет прогнозы по входному пакету."""
        offset = (xf.size(1) - self.patch) % self.stride
        p = xf[:, offset:].unfold(1, self.patch, self.stride)  # (батч, фрагмент, признак, бар)
        p = p.permute(0, 1, 3, 2).reshape(p.size(0), p.size(1), -1)
        z = self.embed(p) + self.pos[:, :p.size(1)]
        z = self.enc(z)
        return self.head(z.mean(1))


class MixerBlock(nn.Module):
    """Поочерёдно смешивает временные фрагменты и каналы."""
    def __init__(self, patches, width, p):
        """Настраивает слои и размерности входов."""
        super().__init__()
        self.time_norm = nn.LayerNorm(width)
        self.time = nn.Sequential(nn.Linear(patches, patches), nn.GELU(), nn.Dropout(p),
                                  nn.Linear(patches, patches))
        self.channels = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 2),
                                      nn.GELU(), nn.Dropout(p), nn.Linear(width * 2, width))

    def forward(self, x):
        """Преобразует входной пакет в выходное представление слоя."""
        x = x + self.time(self.time_norm(x).transpose(1, 2)).transpose(1, 2)
        return x + self.channels(x)


class TemporalMixer(nn.Module):
    """Смешивает временные фрагменты и каналы через полносвязные блоки с остаточными связями."""
    task = 'cls'

    def __init__(self, dims, width=48, depth=2, patch=12, p=.15, lookback=288, **kw):
        """Настраивает слои и размерности входов."""
        super().__init__()
        if not 0 < patch <= lookback:
            raise ValueError('TemporalMixer требует 0 < patch <= lookback')
        self.trim = lookback % patch
        self.embed = nn.Conv1d(dims['fast'], width, patch, stride=patch)
        self.mix = nn.Sequential(*(MixerBlock(lookback // patch, width, p) for _ in range(depth)))
        self.head = Head(2 * width, dims['horizons'], 3, p)

    def forward(self, xf, xs=None, st=None):
        """Вычисляет прогнозы по входному пакету."""
        z = self.mix(self.embed(xf[:, self.trim:].transpose(1, 2)).transpose(1, 2))
        return self.head(torch.cat((z[:, -1], z.mean(1)), dim=1))


class ContextGRU(nn.Module):
    """Объединяет рекуррентные представления пятиминуток и закрытых часовых свечей."""
    task = 'cls'

    def __init__(self, dims, hidden=48, p=.15, fast_stride=3, slow_stride=2, **kw):
        """Настраивает слои и размерности входов."""
        super().__init__()
        fast_pad, slow_pad = max(2, fast_stride - 1), max(1, slow_stride - 1)
        self.fast = nn.Conv1d(dims['fast'], hidden, 2 * fast_pad + 1, stride=fast_stride, padding=fast_pad)
        self.slow = nn.Conv1d(dims['slow'], hidden, 2 * slow_pad + 1, stride=slow_stride, padding=slow_pad)
        self.fast_gru = nn.GRU(hidden, hidden, batch_first=True)
        self.slow_gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = Head(2 * hidden + dims['static'], dims['horizons'], 3, p)

    def forward(self, xf, xs, st):
        """Вычисляет прогнозы по входному пакету."""
        fast = recurrent_last(self.fast_gru, self.fast(xf.transpose(1, 2)).transpose(1, 2))
        slow = recurrent_last(self.slow_gru, self.slow(xs.transpose(1, 2)).transpose(1, 2))
        return self.head(torch.cat((fast, slow, st), 1))


# -------------------------------
# 4. Итоговая модель системы
# -------------------------------
class HypeNet(nn.Module):
    """
    Двухветвевой причинный TCN + статический контекст.
    Быстрая ветвь 288x5min (сутки) видит сам импульс и откат,
    медленная 168x60min (неделя) - режим, в котором этот импульс случился.
    Выходы: квантили доходности (для TP/SL и сайзинга), логиты класса
    (для решения «брать ли») и mfe/mae (для расстановки барьеров).
    """
    task = 'multi'

    def __init__(self, dims, c=48, p=0.15,
                 dil_f=(1, 2, 4, 8, 16, 32, 64), dil_s=(1, 2, 4, 8, 16, 32),
                 fast_stride=1, slow_stride=1, **kw):
        """Настраивает слои и размерности входов."""
        super().__init__()
        self.h = dims['horizons']
        cs = c // 2
        self.in_f = nn.Conv1d(dims['fast'], c, fast_stride, stride=fast_stride)
        self.in_s = nn.Conv1d(dims['slow'], cs, slow_stride, stride=slow_stride)
        self.fast = nn.Sequential(*[ResBlock(c, d, p) for d in dil_f])
        self.slow = nn.Sequential(*[ResBlock(cs, d, p) for d in dil_s])
        self.pool_f, self.pool_s = AttnPool(c), AttnPool(cs)
        self.stat = nn.Sequential(nn.LayerNorm(dims['static']),
                                  nn.Linear(dims['static'], 32), nn.GELU(),
                                  nn.Linear(32, 16))
        d = c + cs + 16
        self.trunk = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Dropout(p))
        self.q = Head(128, self.h, 3, p)      # квантили 0.1 / 0.5 / 0.9
        self.cls = Head(128, self.h, 3, p)    # логиты {-1, 0, +1}
        self.aux = Head(128, self.h, 2, p)    # mfe / mae в сигмах

    def forward(self, xf, xs, st):
        """Вычисляет прогнозы по входному пакету."""
        hf = self.fast(self.in_f(xf[:, xf.size(1) % self.in_f.stride[0]:].transpose(1, 2)))
        hs = self.slow(self.in_s(xs[:, xs.size(1) % self.in_s.stride[0]:].transpose(1, 2)))
        z = torch.cat([self.pool_f(hf), self.pool_s(hs), self.stat(st)], 1)
        z = self.trunk(z)
        return torch.cat([self.q(z), self.cls(z), self.aux(z)], dim=-1)

    @staticmethod
    def split(out):
        """Разделяет представление на выходы задач."""
        return out[..., :3], out[..., 3:6], out[..., 6:8]


# -------------------------------
# 5. Деревья (вне torch-цикла)
# -------------------------------
class TreeStack:
    """
    3-4. ExtraTrees и градиентный бустинг. По одной модели на горизонт.
    На 5-10k независимых событий в год это главный соперник нейросетей,
    а не разминка перед ними
    """
    task = 'cls'

    def __init__(self, dims, kind='hgb', random_state=228, **kw):
        """Выбирает табличный алгоритм и его параметры."""
        from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        self.h = dims['horizons']
        if kind in ('et', 'rf'):
            estimator = RandomForestClassifier if kind == 'rf' else ExtraTreesClassifier
            self.estimator = estimator(n_estimators=kw.get('n_estimators', 400),
                                       max_depth=kw.get('max_depth', 14),
                                       min_samples_leaf=kw.get('min_samples_leaf', 40),
                                       max_features=kw.get('max_features', 0.5),
                                       n_jobs=-1, random_state=random_state, class_weight='balanced')
        elif kind == 'logreg':
            self.estimator = make_pipeline(StandardScaler(), LogisticRegression(C=kw.get('C', 1.0), max_iter=1000))
        elif kind == 'hgb':
            self.estimator = HistGradientBoostingClassifier(
                max_iter=kw.get('max_iter', 400), learning_rate=kw.get('learning_rate', 0.05),
                max_leaf_nodes=kw.get('max_leaf_nodes', 15), min_samples_leaf=kw.get('min_samples_leaf', 60),
                l2_regularization=kw.get('l2_regularization', 1.0),
                early_stopping=False, random_state=random_state)
        else:
            raise ValueError(f'Неизвестный табличный классификатор: {kind}')
        self.models = []

    def fit(self, X, Y, W=None, horizons=None):
        """Обучает модель на переданных примерах."""
        from sklearn.base import clone
        from sklearn.dummy import DummyClassifier
        from sklearn.pipeline import Pipeline

        models = []
        for h in range(self.h):
            y = Y[:, h]
            m = clone(self.estimator) if np.unique(y).size > 1 else DummyClassifier(strategy='prior')
            label = f'{type(m).__name__} · горизонт {h+1}/{self.h}'
            if horizons is not None:
                label += f' · {horizons[h]} мин'
            with waiting(label):
                if isinstance(m, Pipeline):
                    m.fit(X, y, standardscaler__sample_weight=W, logisticregression__sample_weight=W)
                else:
                    m.fit(X, y, sample_weight=W)
            models.append(m)
        self.models = models
        return self

    def predict(self, X):
        """Возвращает прогнозы по горизонтам."""
        out = np.zeros((len(X), self.h, 3), dtype=np.float32)
        for h, m in enumerate(self.models):
            pr = m.predict_proba(X)
            for j, c in enumerate(m.classes_):
                out[:, h, int(c)] = pr[:, j]
        return out


# -------------------------------
# 6. Кастомные функции ошибки
# -------------------------------
class PinballLoss(nn.Module):
    """Квантильная ошибка: даёт распределение, а не одну точку"""

    def __init__(self, qs=(0.1, 0.5, 0.9)):
        """Настраивает слои и размерности входов."""
        super().__init__()
        self.register_buffer('qs', torch.tensor(qs).view(1, 1, -1))

    def forward(self, pred, y, w=None):
        """Вычисляет взвешенную ошибку по целям."""
        e = y.unsqueeze(-1) - pred
        l = torch.maximum(self.qs * e, (self.qs - 1) * e).mean(-1)
        return (l * w.unsqueeze(-1)).mean() if w is not None else l.mean()


class VolNormHuber(nn.Module):
    """
    Huber по УЖЕ поделённой на сигму метке: delta=1.0, а не 0.01.
    Горизонты после нормировки сравнимы, длинный не давит короткий
    """

    def __init__(self, delta=1.0):
        """Настраивает слои и размерности входов."""
        super().__init__()
        self.delta = delta

    def forward(self, pred, y, w=None):
        """Вычисляет взвешенную ошибку по целям."""
        l = F.huber_loss(pred, y, reduction='none', delta=self.delta)
        l = l.flatten(1).mean(1)
        return (l * w).mean() if w is not None else l.mean()


class BarrierCE(nn.Module):
    """Кросс-энтропия по классу первого прохода, с весами классов и сглаживанием"""

    def __init__(self, weights=(1.0, 0.6, 1.0), smooth=0.05):
        """Настраивает слои и размерности входов."""
        super().__init__()
        self.register_buffer('cw', torch.tensor(weights))
        self.smooth = smooth

    def forward(self, logits, y, w=None):
        """Вычисляет взвешенную ошибку по целям."""
        l = F.cross_entropy(logits.reshape(-1, 3), y.reshape(-1),
                            weight=self.cw, label_smoothing=self.smooth,
                            reduction='none').view_as(y).mean(-1)
        return (l * w).mean() if w is not None else l.mean()


class MultiTaskLoss(nn.Module):
    """Направление касания, квантили и отклонения внутри горизонта."""

    def __init__(self):
        """Настраивает слои и размерности входов."""
        super().__init__()
        self.ce, self.pb, self.hb = BarrierCE(), PinballLoss(), VolNormHuber()

    def forward(self, out, y_reg, y_cls, aux, w):
        """Вычисляет взвешенную ошибку по целям."""
        q, logits, a = HypeNet.split(out)
        return self.ce(logits, y_cls, w) + 0.5 * self.pb(q, y_reg, w) + 0.3 * self.hb(a, aux, w)


# -------------------------------
# 7. Реестр
# -------------------------------
ZOO = {
    '01_linear':    dict(cls=LinearGD,         mode='tab', loss='huber'),
    '02_logit':     dict(cls=LogitGD,          mode='tab', loss='ce'),
    '03_extratrees': dict(cls=TreeStack,       mode='tab', loss='tree', kind='et'),
    '04_boosting':  dict(cls=TreeStack,        mode='tab', loss='tree', kind='hgb'),
    '05_mlp':       dict(cls=MLP,              mode='tab', loss='ce'),
    '06_cnn':       dict(cls=CNN1D,            mode='seq', loss='ce'),
    '07_tcn':       dict(cls=TCN,              mode='seq', loss='ce'),
    '08_gru':       dict(cls=GRUNet,           mode='seq', loss='ce'),
    '09_convgru':   dict(cls=ConvGRU,          mode='seq', loss='ce'),
    '10_patchtst':  dict(cls=PatchTransformer, mode='seq', loss='ce'),
    '11_rf':        dict(cls=TreeStack,        mode='tab', loss='tree', kind='rf'),
    '12_lstm':      dict(cls=LSTMNet,          mode='seq', loss='ce'),
    '13_logreg':    dict(cls=TreeStack,        mode='tab', loss='tree', kind='logreg'),
    '14_tsmixer':   dict(cls=TemporalMixer,    mode='seq', loss='ce'),
    '15_context_gru': dict(cls=ContextGRU,     mode='seq', loss='ce', context=True),
    '99_hypenet':   dict(cls=HypeNet,          mode='seq', loss='multi', context=True),
}


def build_model(name, dims, **kw):
    """Создаёт модель по имени и размерностям входов."""
    spec = ZOO[name]
    params = {k: v for k, v in spec.items() if k not in ('cls', 'mode', 'loss', 'context')}
    params.update(kw)
    return spec['cls'](dims, **params)


def build_loss(name):
    """Выбирает функцию потерь для задачи модели."""
    return {'huber': VolNormHuber, 'ce': BarrierCE, 'multi': MultiTaskLoss}[name]()


# Реестр лаборатории. Топология фиксируется в коде. Новому прототипу
# с обычным выходом [batch, horizons, 3] достаточно одной записи в NETWORKS.
NETWORKS = {
    'Linear': (LinearGD, {}),
    'Logit': (LogitGD, {}),
    'MLP': (MLP, dict(width=32, depth=2, p=.15)),
    'CNN': (CNN1D, dict(c=32, blocks=2, p=.15)),
    'TCN': (TCN, dict(c=32, stride=2, dil=(1, 2, 4, 8), p=.15)),
    'GRU': (GRUNet, dict(hidden=32, layers=1, stride=2, p=.15)),
    'ConvGRU': (ConvGRU, dict(hidden=32, layers=1, stride=2, p=.15)),
    'LSTM': (LSTMNet, dict(hidden=32, layers=1, stride=2, p=.15)),
    'Mixer': (TemporalMixer, dict(width=32, depth=2, patch=6, p=.15)),
    'PatchTST': (PatchTransformer, dict(d=32, depth=2, heads=4, patch=6, stride=6, p=.15)),
    'ContextGRU': (ContextGRU, dict(hidden=32, p=.15, fast_stride=2, slow_stride=1)),
    'HypeNet': (HypeNet, dict(c=32, p=.15, fast_stride=2, slow_stride=1,
                              dil_f=(1, 2, 4, 8), dil_s=(1, 2))),
}
TABLES = {
    'ExtraTrees': 'Ансамбль деревьев со случайными порогами.',
    'RandomForest': 'Случайный лес с байесовскими весами наблюдений.',
    'Boosting': 'Гистограммный градиентный бустинг по всем окнам.',
    'LogReg': 'Логистическая регрессия по последнему значению, среднему и наклону каждого входа.',
}
ARCHITECTURES = {
    name: dict(kind='network', description=(cls.__doc__ or name).strip().splitlines()[0], params=params)
    for name, (cls, params) in NETWORKS.items()
}
ARCHITECTURES.update({name: dict(kind='table', description=text, params={}) for name, text in TABLES.items()})
ARCHITECTURES['Logit']['description'] = 'Линейный классификатор по всем свечам окна с LayerNorm.'
ARCHITECTURES['ContextGRU']['description'] = 'Две GRU по исходным свечам и 15-минутным блокам, последний вектор входов.'
ARCHITECTURES['HypeNet']['description'] = 'Две TCN с вниманием, статический контекст, прогноз классов, квантилей и экстремумов.'


class MultiScale(nn.Module):
    """Две шкалы в пределах одной и той же истории, без доступа к незакрытой свече."""
    def __init__(self, base, tf):
        super().__init__()
        self.base = base
        self.group = 15 // tf

    def forward(self, x):
        block = x[:, x.size(1) % self.group:]
        slow = block.reshape(len(x), -1, self.group, x.size(2)).mean(2)
        return self.base(x, slow, x[:, -1])


def prototype(config, horizons):
    cls, params = NETWORKS[config['architecture']]
    width = len(config['features'])
    n = config['lookback']
    dims = dict(fast=width, slow=width, static=width, tab=width*n, horizons=len(horizons))
    model = cls(dims, lookback=n, **params)
    if cls in (LinearGD, MLP, LogitGD):
        return nn.Sequential(nn.Flatten(1), model)
    if cls in (ContextGRU, HypeNet):
        return MultiScale(model, config['timeframe'])
    return model
