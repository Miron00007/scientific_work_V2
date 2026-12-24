"""Обучение, выбор контрольной точки и оценка моделей."""
import numpy as np
import torch
import time
import math
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from presentation import progress
from scipy.stats import spearmanr

import models as m

# -------------------------------
# 1. Обучение нейросети
# -------------------------------
def set_seed(seed=228):
    """Фиксирует генераторы случайных чисел."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class ModelEMA:
    """Скользящее среднее весов для валидации."""

    def __init__(self, model, decay=0.999):
        """Запоминает начальные веса и коэффициент сглаживания."""
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        """Обновляет накопленные значения."""
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].lerp_(v, 1 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def copy_to(self, model):
        """Переносит сглаженные веса в модель."""
        model.load_state_dict(self.shadow)


def _fwd(model, batch, device):
    """Передаёт входы пакета модели на выбранном устройстве."""
    xf, xs, st, y_reg, y_cls, aux, w, _ = batch
    xf = xf.to(device, non_blocking=True)
    xs = xs.to(device, non_blocking=True)
    st = st.to(device, non_blocking=True)
    out = model(xf, xs, st)
    return out, (y_reg.to(device), y_cls.to(device), aux.to(device), w.to(device))


def _loss(criterion, out, tgt, task):
    """Вычисляет потери по типу задачи и целям."""
    y_reg, y_cls, aux, w = tgt
    if task == 'multi':
        return criterion(out, y_reg, y_cls, aux, w)
    if task == 'cls':
        return criterion(out, y_cls, w)
    return criterion(out, y_reg, w)


def train_epoch(model, loader, optimizer, criterion, device, scheduler=None, ema=None, label="Обучение"):
    """Обновляет параметры модели за одну эпоху."""
    model.train()
    total, n = 0.0, 0
    amp = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    pbar = progress(loader, desc=label, unit='батч')
    for batch in pbar:
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
            out, tgt = _fwd(model, batch, device)
            loss = _loss(criterion, out.float(), tgt, model.task)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if ema is not None:
            ema.update(model)
        if scheduler is not None:
            scheduler.step()
        bs = batch[0].size(0)
        total += loss.item() * bs
        n += bs
        pbar.set_postfix_str(f'loss {total / n:.4f}')
    return total / max(n, 1)


# -------------------------------
# 2. Сигналы и оценка сделок
# -------------------------------
def to_signal(out, task):
    """Из любого выхода делаем (signal, prob_up, prob_dn) по каждому горизонту"""
    if task == 'reg':
        s = np.tanh(out)
        return s, (s + 1) / 2, (1 - s) / 2
    logits = out[..., 3:6] if task == 'multi' else out
    e = np.exp(logits - logits.max(-1, keepdims=True))
    p = e / e.sum(-1, keepdims=True)
    return p[..., 2] - p[..., 0], p[..., 2], p[..., 0]


def evaluate(model, loader, criterion, device, horizons, top_k=10, stage="Валидация"):
    """Сопоставляет прогнозы с исходами и считает метрики."""
    model.eval()
    total, n = 0.0, 0
    P, R, C, ids = [], [], [], []
    pbar = progress(loader, desc=stage, unit='батч')
    with torch.no_grad():
        for batch in pbar:
            out, tgt = _fwd(model, batch, device)
            loss = _loss(criterion, out.float(), tgt, model.task)
            bs = batch[0].size(0)
            total += loss.item() * bs
            n += bs
            P.append(out.float().cpu().numpy())
            R.append(tgt[0].cpu().numpy())
            C.append(tgt[1].cpu().numpy())
            ids.append(batch[-1].numpy())

    if not n:
        raise ValueError(f'{stage}: выборка пуста.')
    out = np.concatenate(P)
    y_reg = np.concatenate(R)
    y_cls = np.concatenate(C)
    signal, p_up, p_down = to_signal(out, model.task)
    return score_predictions(signal, touch_probability(p_up, p_down), y_reg, y_cls,
                             loader.dataset.execution, np.concatenate(ids),
                             horizons, top_k, total / max(n, 1))


def touch_probability(up, down):
    """Оценивает вероятность верхнего касания среди направленных исходов."""
    total = up + down
    return np.divide(up, total, out=np.full_like(up, .5), where=total > 0)


def score_predictions(signal, p_up, y_reg, y_cls, execution, ids, horizons, top_k, loss):
    """Считает ошибки и экономический результат прогнозов."""
    if (any(v.shape != signal.shape for v in (p_up, y_reg, y_cls))
            or not np.isfinite(y_reg).all() or not np.isin(y_cls, (0, 1, 2)).all()
            or not np.isfinite(p_up).all() or (p_up < 0).any() or (p_up > 1).any()):
        raise ValueError('Некорректные метки или вероятности направления')
    res = dict(loss=loss, events=len(y_reg), ic=[], ic_events=[], dir_acc=[], dir_events=[], auc=[], auc_events=[])
    res['econ'] = execution.evaluate(signal, horizons, top_k, ids)
    for h in range(len(horizons)):
        # ids соблюдают порядок прогнозов, который может отличаться от порядка исполнения.
        valid = execution.entry_traded[ids] & (execution.held[ids, h] > 0) & ~execution.ties[ids, h]
        s, r = signal[valid, h], y_reg[valid, h]
        ic = spearmanr(s, r).correlation if len(s) > 1 and np.ptp(s) and np.ptp(r) else np.nan
        res['ic'].append(float(ic))
        res['ic_events'].append(len(s))
        moving = r != 0
        res['dir_events'].append(int(moving.sum()))
        res['dir_acc'].append(float((np.sign(s[moving]) == np.sign(r[moving])).mean()) if moving.any() else np.nan)
        # AUC «проход вверх против прохода вниз» - без класса «таймаут»
        msk = valid & (y_cls[:, h] != 1)
        res['auc_events'].append(int(msk.sum()))
        if len(np.unique(y_cls[msk, h])) == 2:
            from sklearn.metrics import roc_auc_score
            res['auc'].append(float(roc_auc_score(y_cls[msk, h] == 2, p_up[msk, h])))
        else:
            res['auc'].append(np.nan)
    res['score'] = float(np.mean([e['per_trade'] if e['trades'] else 0. for e in res['econ']]))
    res['daily_pnl'] = mean_daily_pnl(res)
    return res


def mean_daily_pnl(result):
    """Чистая доходность за 24 часа на единицу номинала входа, усреднённая по стратегиям."""
    return float(np.mean([e['pnl'] / e['days'] if e['days'] else 0. for e in result['econ']]))


def selection_key(result):
    """Ранжирует варианты с учётом активности и дохода."""
    return any(e['trades'] for e in result['econ']), mean_daily_pnl(result)


# -------------------------------
# 3. Табличные классификаторы
# -------------------------------
def materialize(dataset, label='Таблица признаков'):
    """Табличный датасет в RAM один раз: деревьям потоковые окна не нужны"""
    X, Y, C, W, ids = [], [], [], [], []
    for i in progress(range(len(dataset)), desc=label, unit='окон'):
        xt, _, st, y_reg, y_cls, _, w, event_id = dataset[i]
        ids.append(event_id)
        X.append(np.concatenate([xt.numpy(), st.numpy()]))
        Y.append(y_reg.numpy())
        C.append(y_cls.numpy())
        W.append(float(w))
    return (np.asarray(X, np.float32), np.asarray(Y, np.float32),
            np.asarray(C, np.int64), np.asarray(W, np.float32), np.asarray(ids))


def fit_trees(model, train_ds, val_ds, horizons, top_k=10):
    """Обучает табличные модели и проверяет на следующем периоде."""
    Xtr, _, Ctr, Wtr, _ = materialize(train_ds, 'Признаки для обучения деревьев')
    t0 = time.time()
    model.fit(Xtr, Ctr, Wtr, horizons=horizons)
    res = evaluate_tree(model, val_ds, horizons, top_k)
    res['fit_sec'] = time.time() - t0
    return res


def evaluate_tree(model, dataset, horizons, top_k, materialized=None):
    """Оценивает табличные прогнозы на заданной выборке."""
    X, y_reg, y_cls, _, ids = materialize(dataset) if materialized is None else materialized
    prob = model.predict(X)
    if (prob.shape != (*y_cls.shape, 3) or not np.isfinite(prob).all() or (prob < 0).any()
            or not np.allclose(prob.sum(-1), 1., atol=1e-6, rtol=0)):
        raise ValueError('Ожидались вероятности трёх классов с суммой 1')
    signal = prob[..., 2] - prob[..., 0]
    # Три класса, включая таймаут. У дерева может отсутствовать класс в обучении.
    assigned = np.take_along_axis(prob, y_cls[..., None], axis=-1)
    loss = float(-np.log(np.clip(assigned.astype(float), 1e-15, 1.)).mean())
    result = score_predictions(signal, touch_probability(prob[..., 2], prob[..., 0]),
                               y_reg, y_cls, dataset.execution, ids, horizons, top_k, loss)
    result['loss_name'] = 'multiclass_log_loss'
    return result


def save_checkpoint(path, payload, save, **options):
    """Сохраняет состояние обучения через временный файл."""
    path = Path(path)
    with TemporaryDirectory(prefix='checkpoint-', dir=path.parent) as temp:
        draft = Path(temp) / path.name
        save(payload, draft, **options)
        draft.replace(path)


# -------------------------------
# 4. Обучение модели на одном фолде
# -------------------------------
def run_model(name, train_ds, val_ds, device, horizons, epochs=30,
              batch=256, lr=3e-4, wd=0.01, patience=8, top_k=10, seed=228,
              *, checkpoint, on_evaluation=None, **model_kw):
    """Обучает модель и выбирает контрольную точку по валидации."""
    from torch.utils.data import DataLoader
    if epochs < 1 or len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError('Нужны непустые train/val и хотя бы одна эпоха.')
    set_seed(seed)
    spec = m.ZOO[name]

    if spec['loss'] == 'tree':
        model = m.build_model(name, train_ds.dims, random_state=seed, **model_kw)
        res = fit_trees(model, train_ds, val_ds, horizons, top_k)
        res['name'] = name
        import joblib
        save_checkpoint(Path(checkpoint).with_suffix('.joblib'), model, joblib.dump, compress=1)
        return res, model

    model = m.build_model(name, train_ds.dims, lookback=train_ds.lookback, **model_kw).to(device)
    criterion = m.build_loss(spec['loss']).to(device)
    decay, no_decay = [], []
    for n_, p_ in model.named_parameters():
        (no_decay if p_.ndim <= 1 else decay).append(p_)
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': wd},
                             {'params': no_decay, 'weight_decay': 0.0}],
                            lr=lr, betas=(0.9, 0.99))

    dl = dict(batch_size=batch, pin_memory=device.type == 'cuda')
    tr = DataLoader(train_ds, shuffle=True, **dl)
    va = DataLoader(val_ds, shuffle=False, **dl)

    steps = max(1, epochs * len(tr))
    warmup = min(500, max(1, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(
        1.0, (s + 1) / warmup) * (0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))))
    ema = ModelEMA(model)
    probe = deepcopy(model)

    bad, best_res = 0, None
    for ep in range(epochs):
        label = f'{name} · эпоха {ep+1}/{epochs}'
        tr_loss = train_epoch(model, tr, opt, criterion, device, sched, ema, label)
        ema.copy_to(probe)
        res = evaluate(probe, va, criterion, device, horizons, top_k)
        if best_res is None or selection_key(res) > selection_key(best_res):
            bad, best_res = 0, res
            state = {'model': probe.state_dict(), 'name': name, 'dims': train_ds.dims, 'kw': model_kw,
                     'score': res['score'], 'daily_pnl': res['daily_pnl'], 'epoch': ep + 1, 'fold': train_ds.fold,
                     'columns': train_ds.columns,
                     'ctx_columns': train_ds.ctx_columns, 'static_columns': train_ds.static_columns,
                     'horizons': horizons, 'norm': train_ds.norm, 'ctx_norm': train_ds.ctx_norm}
            save_checkpoint(checkpoint, state, torch.save)
        else:
            bad += 1
        state = f'эпох без улучшения {bad}/{patience}' if bad else 'сохранены лучшие веса'
        message = (f"{label} · loss train {tr_loss:.4f} / val {res['loss']:.4f} · "
                   f"val score {res['score']:+.3%} · {1000*best_res['daily_pnl']:+.2f} USD/день у лучшей эпохи · {state}")
        if on_evaluation:
            on_evaluation(message, res)
        else:
            print(message, flush=True)
        if bad and bad >= patience:
            break
    best_res['name'] = name
    best_res['params'] = sum(p.numel() for p in model.parameters())
    return best_res, checkpoint
