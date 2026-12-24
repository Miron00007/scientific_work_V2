"""Сопоставимые регрессоры для двухчасового изменения цены в базисных пунктах."""
from dataclasses import dataclass, replace

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
import torch
from torch import nn

import models
from train import set_seed
from study.panel import COLUMNS, GROUPS, LENGTHS

NEURAL = ('MLP', 'CNN', 'TCN', 'GRU', 'LSTM', 'Mixer', 'PatchTST')
FAMILIES = ('Ridge', 'Boost', 'ExtraTrees', *NEURAL)
TABULAR = ('Ridge', 'Boost', 'ExtraTrees', 'MLP')
EXTENDED_GRID = ('Ridge', 'Boost', 'MLP', 'Mixer')
EPOCHS = 6
BATCH = 384


@dataclass(frozen=True)
class Trial:
    """Один набор входов и гиперпараметров, общий для всех дат."""
    family: str
    group: str = 'context'
    bars: int = 48
    size: int = 24
    lr: float = .001
    seed: int = 228
    rolling: int = 0
    regularized: bool = False

    @property
    def input_key(self):
        """Настройки, при которых можно повторно использовать одну матрицу входов."""
        return self.rolling, self.bars, self.group, self.family in TABULAR


def grid():
    """Меняет по одной оси вокруг общего варианта и скрещивает длину с составом входа."""
    for family in FAMILIES:
        base = Trial(family)
        for group in GROUPS:
            yield replace(base, group=group)
        for bars in LENGTHS:
            if bars != base.bars:
                yield replace(base, bars=bars)
                if family in EXTENDED_GRID:
                    for group in ('core', 'v1', 'all'):
                        yield replace(base, bars=bars, group=group)
        for size in (12, 48):
            yield replace(base, size=size)
        yield replace(base, rolling=180)
        if family in NEURAL:
            yield replace(base, lr=.0003)
            yield replace(base, lr=.003)
            yield replace(base, seed=719)

    # Сохраняем идентификаторы старых опытов. Новые пары имеют те же входы и seed.
    for family in FAMILIES:
        for group, bars in [('context', 48), ('oi', 48), ('all', 48), ('context', 144)]:
            yield Trial(family, group, bars, regularized=True)
        if family in EXTENDED_GRID:
            for group, bars in [('core', 144), ('all', 144), ('all', 288)]:
                yield Trial(family, group, bars, regularized=True)
        yield Trial(family, rolling=180, regularized=True)


def normalize(x, train):
    """Оценивает масштаб на обучении, обнуляет пропуски после центрирования."""
    history = x[train]
    mean = np.nanmean(history, axis=(0, 1), dtype=np.float64)
    std = np.nanstd(history, axis=(0, 1), dtype=np.float64)
    scaled = (x - mean.astype('f')) / np.maximum(std.astype('f'), 1e-6)
    return np.nan_to_num(scaled, copy=False).clip(-8, 8)


def inputs(raw, trial, train):
    """Даёт сети последовательность, табличной модели последнее значение и три сводки."""
    idx = [COLUMNS.index(name) for name in GROUPS[trial.group]]
    x = normalize(np.take(raw[:, -trial.bars:], idx, axis=2), train)
    if trial.family in TABULAR:
        return np.hstack((x[:, -1], x.mean(1), x.std(1), x[:, -1] - x[:, 0]))
    return x


def network(t, shape):
    """Использует кодировщики V2 с одним линейным выходом вместо трёх классов."""
    d = dict(fast=shape[-1], tab=shape[-1], horizons=1)
    w = t.size
    p = .25 if t.regularized else .15
    architectures = {
        'MLP': lambda: models.MLP(d, width=w, depth=2, p=p),
        'CNN': lambda: models.CNN1D(d, c=w, blocks=2, p=p),
        'TCN': lambda: models.TCN(d, c=w, dil=(1, 2, 4, 8), stride=2, p=p),
        'GRU': lambda: models.GRUNet(d, hidden=w, layers=1, stride=4),
        'LSTM': lambda: models.LSTMNet(d, hidden=w, layers=1, stride=4),
        'Mixer': lambda: models.TemporalMixer(d, width=w, depth=2, patch=6, lookback=t.bars, p=p),
        'PatchTST': lambda: models.PatchTransformer(d, d=w, depth=1, patch=6, stride=6, lookback=t.bars, p=p),
    }
    model = architectures[t.family]()
    head = nn.Linear(model.head.net[0].in_features, 1)
    # У однослойных RNN внутренний dropout выключен.
    model.head = nn.Sequential(nn.Dropout(p), head) if t.regularized and t.family in ('GRU', 'LSTM') else head
    return model


def regressor(t, n_train):
    """Создаёт только запрошенный табличный регрессор."""
    reg = t.regularized
    if t.family == 'Ridge':
        alpha = .5 * n_train if reg else {12: 10000., 24: 1000., 48: 100.}[t.size]
        return Ridge(alpha=alpha)
    if t.family == 'Boost':
        return HistGradientBoostingRegressor(
            max_iter=60, learning_rate=.035 if reg else .05, max_leaf_nodes=t.size // 3,
            min_samples_leaf=150 if reg else 80, l2_regularization=20 if reg else 5,
            early_stopping=False, random_state=t.seed)
    if t.family == 'ExtraTrees':
        return ExtraTreesRegressor(
            n_estimators=128 if reg else 64, max_depth=t.size // 3, min_samples_leaf=64 if reg else 32,
            max_features=.6 if reg else 1., random_state=t.seed, n_jobs=4)
    raise ValueError(f'Неизвестный регрессор {t.family}')


def fit_predict(t, x, y, train, test):
    """Обучает заново на прошлом и возвращает прогноз и размер модели."""
    if t.family not in NEURAL:
        model = regressor(t, train.sum())
        model.fit(x[train], y[train])
        return model.predict(x[test]), x.shape[1] + 1 if t.family == 'Ridge' else None
    set_seed(t.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = network(t, x.shape).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=t.lr, weight_decay=.05 if t.regularized else .01)
    data = torch.as_tensor(x[train], device=device)
    target = torch.as_tensor(y[train] / 200., dtype=torch.float32, device=device)
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(target), device=device).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.smooth_l1_loss(model(data[batch]).flatten(), target[batch])
            loss.backward()
            if t.regularized:
                nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        pred = model(torch.as_tensor(x[test], device=device)).flatten().cpu().numpy() * 200
    return pred, sum(p.numel() for p in model.parameters())

