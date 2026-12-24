"""Потоковые табличные классификаторы. В пакете только тензоры и идентификатор метода."""
import math

import numba
import numpy as np
from threadpoolctl import threadpool_limits
import torch

NAMES = ('ExtraTrees', 'RandomForest', 'Boosting', 'LogReg')
BINS = 32
DEPTH = 5
BOOST_STEP = .25
LOG_STEP = .04
BATCH = 2048
RIDGE = .0001


@numba.njit(cache=True)
def _features(windows, rows):
    """Последний вектор, среднее и наклон МНК для временной оси от −1 до +1."""
    _, n, width = windows.shape
    out = np.empty((len(rows), width*3), np.float32)
    scale = 3. / (n*(n+1))
    for k, i in enumerate(rows):
        for j in range(width):
            total = slope = 0.
            for t in range(n):
                value = windows[i, t, j]
                total += value
                slope += (2*t-n+1) * value
            out[k, j] = windows[i, n-1, j]
            out[k, j+width] = total/n
            out[k, j+2*width] = slope*scale
    return out


@numba.njit(cache=True)
def _bins(x):
    # Нелинейная сетка с большей точностью вблизи нуля.
    result = np.empty(x.shape, np.uint8)
    for i in range(len(x)):
        for j in range(x.shape[1]):
            z = x[i, j]
            result[i, j] = int((1. + z/(1. + abs(z))) * (BINS/2))
    return result


def _blocks(paths, meta, window, linear):
    mean = np.array([c['mean'] for c in meta['columns']], dtype='f')
    std = np.array([c['std'] for c in meta['columns']], dtype='f')
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            y = data['y']
            valid = np.flatnonzero((y >= 0).any(1))
            if not len(valid):
                continue
            raw = data['x']
        raw -= mean
        raw /= std
        np.nan_to_num(raw, copy=False)
        np.clip(raw, -8., 8., out=raw)
        windows = np.lib.stride_tricks.sliding_window_view(raw, window, axis=0).transpose(0, 2, 1)
        x = _features(windows, valid)
        yield (x if linear else _bins(x)), y[valid]


@numba.njit(cache=True)
def _residuals(scores, labels):
    """Антиградиент кросс-энтропии каждого горизонта. Недоступные метки не участвуют."""
    for i in range(len(scores)):
        for h in range(labels.shape[1]):
            z = scores[i, h]
            if labels[i, h] < 0:
                z[:] = 0.
                continue
            peak = max(z[0], z[1], z[2])
            total = 0.
            for c in range(3):
                z[c] = math.exp(z[c]-peak)
                total += z[c]
            for c in range(3):
                z[c] = (labels[i, h] == c) - z[c]/total


def _linear_update(state, x, y, rng):
    # Логистическая регрессия softmax, отдельный знаменатель каждого горизонта.
    order = rng.permutation(len(x))
    w, bias = state['w'], state['bias']
    for start in range(0, len(x), BATCH):
        idx = order[start:start+BATCH]
        block, labels = x[idx], y[idx]
        grad = block @ w + bias
        _residuals(grad.reshape(len(idx), -1, 3), labels)
        size = np.maximum(1, (labels >= 0).sum(axis=0))
        grad /= np.repeat(size, 3)
        w += LOG_STEP * (block.T @ grad - RIDGE*w)
        bias += LOG_STEP * grad.sum(axis=0)


@numba.njit(cache=True)
def _tree_scores(x, features, cuts, values, boost):
    # Узлы адресуются как в двоичной куче. Граница разбиения включена слева.
    trees, nodes = features.shape
    horizons = values.shape[2]
    out = np.zeros((len(x), horizons, 3), np.float32)
    for i in range(len(x)):
        for tree in range(trees):
            node = 0
            while node < nodes:
                right = x[i, features[tree, node]] > cuts[tree, node]
                node = 2*node + 1 + right
            for h in range(horizons):
                for c in range(3):
                    out[i, h, c] += values[tree, node-nodes, h, c]
        if not boost:
            for h in range(horizons):
                for c in range(3):
                    out[i, h, c] = math.log(out[i, h, c]/trees)
    return out


def _scores(state, x):
    if state['name'] == 'LogReg':
        return (x @ state['w'] + state['bias']).reshape(len(x), -1, 3)
    return _tree_scores(x, state['features'], state['cuts'], state['values'], state['name'] == 'Boosting')


def _arrays(weights):
    # Для адаптации копируем только изменяемые коэффициенты линейной модели.
    return {k: v if k == 'name' else v.numpy() for k, v in weights.items()}


def predict(weights, x):
    """Нормированные окна [B,T,F] любой раскладки → логиты [B,H,3]."""
    features = _features(x, np.arange(len(x)))
    return _scores(_arrays(weights), features if weights['name'] == 'LogReg' else _bins(features))


@numba.njit(cache=True)
def _accumulate(hist, x, y, features, cuts, candidates, bootstrap, residual):
    """В каждом бине на горизонт храним вес и три суммы откликов."""
    start = len(candidates)-1
    for i in range(len(x)):
        node = 0
        while node < start:
            node = 2*node + 1 + (x[i, features[node]] > cuts[node])
        node -= start
        for k in range(candidates.shape[1]):
            b = x[i, candidates[node, k]]
            for h in range(y.shape[1]):
                label = y[i, h]
                if label < 0:
                    continue
                hist[node, k, b, h, 0] += bootstrap[i]
                if residual.size:
                    for c in range(3):
                        hist[node, k, b, h, c+1] += residual[i, h, c]
                else:
                    hist[node, k, b, h, 1+label] += bootstrap[i]


def _level(hist, candidates, extra, rng):
    # Минимизация квадратичной ошибки по суммам в листьях. Для one-hot это Джини.
    prefix = hist.cumsum(2)
    left = prefix[:, :, :-1]
    right = prefix[:, :, -1:] - left
    score = np.zeros(left.shape[:3])
    for part in (left, right):
        score += (part[..., 1:]**2 / np.maximum(part[..., :1], 1e-12)).sum(axis=(-1, -2))
        score[part[..., 0].sum(-1) < 32] = -np.inf
    if extra:
        # Один случайный допустимый порог для каждого признака узла.
        sample = rng.random(score.shape)
        sample[~np.isfinite(score)] = -1.
        chosen = sample.argmax(axis=2)
        score[np.arange(BINS-1) != chosen[..., None]] = -np.inf
    nodes = np.arange(len(hist))
    best = score.reshape(len(hist), -1).argmax(axis=1)
    cols, cut = np.divmod(best, BINS-1)
    # Неразделимый узел наследует все данные в левом потомке.
    cut[~np.isfinite(score[nodes, cols, cut])] = BINS-1
    a = prefix[nodes, cols, cut]
    b = prefix[nodes, cols, -1] - a
    return candidates[nodes, cols], cut, np.stack((a, b), axis=1).reshape(-1, *a.shape[1:])


def _tree(state, blocks, rng):
    """Общая структура разбиений, отдельные метки и значения листьев на каждый горизонт."""
    name = state['name']
    boost = name == 'Boosting'
    leaves, horizons = state['values'].shape[1:3]
    features = np.zeros(leaves-1, dtype=np.int16)
    cuts = np.zeros(leaves-1, dtype=np.uint8)
    width = state['width']
    for level in range(leaves.bit_length()-1):
        nodes = 2**level
        # У короткого бустинга корень проверяет все входы, второй уровень — половину.
        count = (width if level == 0 else width//2) if boost else int(math.sqrt(width))
        candidates = np.stack([rng.choice(width, count, replace=False) for _ in range(nodes)])
        hist = np.zeros((nodes, count, BINS, horizons, 4))
        for x, y, weights in blocks():
            gradient = np.empty((0, 0, 0), dtype='f')
            if boost:
                gradient = _scores(state, x)
                _residuals(gradient, y)
            _accumulate(hist, x, y, features, cuts, candidates, weights, gradient)
        span = slice(nodes-1, 2*nodes-1)
        features[span], cuts[span], response = _level(hist, candidates, name == 'ExtraTrees', rng)
    mass, total = response[..., :1], response[..., 1:]
    if boost:
        values = 3 * BOOST_STEP * total / (mass + 10.)
    else:
        values = (total + 1.) / (mass + 3.)
    for key, array in [('features', features), ('cuts', cuts), ('values', values.astype('f'))]:
        state[key] = np.concatenate((state[key], array[None]))


def _forest_round(state, blocks, rng, samples):
    # Один проход разбиваем на ограниченные по памяти шарды. Каждый блок попадает ровно в один.
    limit = min(524288, max(4096, math.ceil(samples/12)))
    group, size = [], 0
    for x, y, weights in blocks():
        if state['name'] == 'RandomForest':
            # Байесовский bootstrap. Веса положительны, поэтому ни одно окно не исключается.
            weights = rng.exponential(size=len(x)).astype('f')
        group.append((x, y, weights))
        size += len(x)
        if size >= limit:
            _tree(state, lambda: group, rng)
            group, size = [], 0
    if group:
        _tree(state, lambda: group, rng)


@numba.njit(cache=True)
def _loss(scores, y):
    total = 0.
    count = 0
    for i in range(len(y)):
        for h in range(y.shape[1]):
            actual = y[i, h]
            if actual >= 0:
                a, b, c = scores[i, h]
                m = max(a, b, c)
                total += m + math.log(math.exp(a-m)+math.exp(b-m)+math.exp(c-m)) - scores[i, h, actual]
                count += 1
    return total, count


def _evaluate(state, blocks):
    loss = n = 0
    for x, y in blocks:
        add, count = _loss(_scores(state, x), y)
        loss += add
        n += count
    if not n or not math.isfinite(loss):
        raise ValueError('Нет пригодных меток или ошибка табличной модели не определена.')
    return loss/n


def _state(name, width, horizons, initial):
    if initial is not None:
        if initial['name'] != name:
            raise ValueError('Дообучение требует исходную архитектуру.')
        state = _arrays(initial)
        if name == 'LogReg':
            state['w'] = state['w'].copy()
            state['bias'] = state['bias'].copy()
        return dict(state, width=width)
    if name == 'LogReg':
        return dict(name=name, width=width, w=np.zeros((width, horizons*3), 'f'), bias=np.zeros(horizons*3, 'f'))
    leaves = 4 if name == 'Boosting' else 2**DEPTH
    return dict(name=name, width=width, features=np.empty((0, leaves-1), np.int16),
                cuts=np.empty((0, leaves-1), np.uint8), values=np.empty((0, leaves, horizons, 3), 'f'))


def _snapshot(state):
    return dict(name=state['name'], **{k: torch.from_numpy(v.copy()) for k, v in state.items()
                                     if isinstance(v, np.ndarray)})


def _description(weights, width):
    name = weights['name']
    inputs = f'{width} входов · последнее значение, среднее, наклон по окну'
    if name == 'LogReg':
        return f'{inputs}\nSoftmax · SGD · шаг {LOG_STEP} · L2 {RIDGE} · пакет {BATCH}'
    count = len(weights['features'])
    depth = weights['values'].shape[1].bit_length() - 1
    algo = {'Boosting': f'градиентный бустинг · шаг {BOOST_STEP} · L2 листа 10',
            'RandomForest': 'Джини · байесовский bootstrap на шардах',
            'ExtraTrees': 'Джини · случайные пороги на шардах'}[name]
    split = f'{width} → {width//2}' if name == 'Boosting' else str(int(math.sqrt(width)))
    return (f'{inputs}\n{algo}\nДеревьев {count} · глубина до {depth} · бинов {BINS} · '
            f'признаков на узел {split} · минимум веса листа 32')


@threadpool_limits.wrap(limits=1, user_api='blas')
def fit(parts, cfg, meta, report, initial=None):
    """Ранняя остановка после полных проходов. Калибровка остаётся вызывающему коду."""
    name = cfg['architecture']
    if name not in NAMES:
        raise ValueError('Неизвестный табличный алгоритм.')
    width = 3*len(meta['columns'])
    state = _state(name, width, len(meta['horizons']), initial)
    rng = np.random.default_rng(cfg['seed'])
    losses, validation = [], []
    best = reference = math.inf
    best_epoch = stale = 0
    reason = 'Лимит эпох'
    epochs = cfg['epochs']
    linear = name == 'LogReg'

    def blocks(paths):
        return _blocks(paths, meta, cfg['lookback'], linear)

    for epoch in range(epochs):
        paths = list(parts['train'])
        rng.shuffle(paths)
        label = f'{name} · эпоха {epoch + 1}/{epochs}'
        report(label, epoch/epochs)

        def train():
            seen = 0
            for x, y in blocks(paths):
                seen += len(x)
                yield x, y, np.ones(len(x), 'f')
            if seen != meta['samples']:
                raise ValueError('Число использованных окон не совпадает с размером выборки.')

        if linear:
            for x, y, _ in train():
                _linear_update(state, x, y, rng)
        elif name == 'Boosting':
            _tree(state, train, rng)
        else:
            _forest_round(state, train, rng, meta['samples'])
        report(label + ' · оценка', (epoch+.65)/epochs)
        losses.append(_evaluate(state, blocks(parts['train'])))
        if parts['validation']:
            value = _evaluate(state, blocks(parts['validation']))
            validation.append(value)
            if value < reference - cfg['minDelta']:
                stale, reference = 0, value
            else:
                stale += 1
            if value < best:
                best = value
                weights, best_epoch = _snapshot(state), epoch + 1
            if stale >= cfg['patience']:
                reason = 'Остановка по проверочной потере'
                break
        else:
            weights, best_epoch = _snapshot(state), epoch + 1
            reason = 'Лимит эпох без валидации'
    report(f'{name} · готово', 1.)
    return weights, dict(layers=_description(weights, width), losses=losses,
                         parameters=sum(v.numel() for v in weights.values() if torch.is_tensor(v)),
                         validationLosses=validation, bestEpoch=best_epoch, stopReason=reason)

