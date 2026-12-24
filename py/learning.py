"""Обучение общих весов. На диске временно храним ряды, а не все перекрывающиеся окна."""
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from execution import DAY, MIN
from models import prototype, TABLES
import tabular
from train import set_seed
import trading as tr


def save(folder, cfg, test, weights, meta, adapted=None, series=None):
    now = datetime.now(timezone.utc)
    key = now.strftime('market-%Y%m%d-%H%M%S-') + uuid4().hex[:8]
    record = dict(id=key, series=series, config=cfg, test=test, created=now.isoformat(), meta=meta)
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as temp:
        draft = Path(temp) / 'weights.pt'
        torch.save(dict(record=record, weights=weights, adapted=adapted), draft)
        draft.replace(folder / (key + '.pt'))
    return record


def build(cfg):
    return prototype(cfg, tr.HORIZONS)


def path_targets(price, tf):
    """Изменение и два экстремума цены исполнения в пределах горизонта, в % / √(H/30)."""
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    out = np.zeros((len(price), len(tr.HORIZONS), 3), dtype=np.float32)
    for k, h in enumerate(tr.HORIZONS):
        d = h//tf
        if d >= len(price):
            continue
        base = price[:-d].astype(float)
        for j, v in enumerate([price[d:], maximum_filter1d(price, d+1, origin=d//2)[d:],
                               minimum_filter1d(price, d+1, origin=d//2)[d:]]):
            out[:-d, k, j] = ((v/base - 1) * (100 / np.sqrt(h/30))).clip(-100,100)
    return out


def prepare(source, symbols, cfg, folder, report, *, columns=None):
    """Единая граница калибровки для всех монет. Хвост каждого горизонта маскируется отдельно."""
    start = tr.midnight(cfg['start'])
    end = tr.midnight(cfg['end']) + DAY
    step = cfg['timeframe'] * MIN
    def cutoff(percent):
        return start + int((end-start)//(5*MIN)*(100-percent)//100) * (5*MIN)
    val_start = cutoff(cfg['validation'] + cfg['calibration'])
    cal_start = cutoff(cfg['calibration'])
    hs, n = tr.HORIZONS, cfg['lookback']
    totals = np.zeros((3, len(cfg['features'])), dtype=float)
    counts = np.zeros((len(hs), 3), dtype=np.int64)
    parts = defaultdict(list)
    sizes = defaultdict(int)
    limits = {}
    instruments = []
    intervals = list(tr.periods(symbols, cfg, cfg))
    with h5py.File(source, 'r') as store:
        for i, (name, left, right) in enumerate(intervals):
            report(f'Данные · {name} · {i+1}/{len(intervals)}', i / len(intervals))
            price, liquid, raw = tr.market(store, name, cfg, left, right)
            for stage, begin, finish in [('train', start, val_start), ('validation', val_start, cal_start),
                                         ('calibration', cal_start, end)]:
                # Обе цены исполнения каждой метки строго внутри своего периода.
                a = max(0, (begin-left)//step)
                b = min(len(price), (finish-left-2*MIN)//step+1)
                if a >= b:
                    continue
                target = np.column_stack([tr.labels(price[a:b], liquid[a:b], h, cfg['margin'], cfg['timeframe'])
                                          for h in hs])
                if cfg['step'] != cfg['timeframe']:
                    target[np.arange(len(target)) % (cfg['step']//cfg['timeframe']) != 0] = -1
                valid = np.flatnonzero((target >= 0).any(1))
                if not len(valid):
                    continue
                last = int(valid[-1]) + 1
                x = raw[a:a + last + n - 1]
                sizes[stage] += len(valid)
                first_time = left + (a + int(valid[0])) * step
                last_time = left + (a + last - 1) * step
                limits[stage+'First'] = min(limits.get(stage+'First', first_time), first_time)
                limits[stage+'Last'] = max(limits.get(stage+'Last', last_time), last_time)
                if stage == 'train':
                    instruments.append(name)
                    for k in range(len(hs)):
                        counts[k] += np.bincount(target[:, k]+1, minlength=4)[1:]
                    if columns is None:
                        for k, col in enumerate(x.T):
                            values = col[np.isfinite(col)].astype(float)
                            totals[:, k] += len(values), values.sum(), (values**2).sum()
                if stage == 'train':
                    paths = path_targets(price[a:b], cfg['timeframe'])
                # Короткие блоки перемешиваем между инструментами. Окно не пересекает границу тикера.
                for j in range(0, last, 32768):
                    size = min(last-j, 32768)
                    path = Path(folder) / f'{stage}-{i}-{j}.npz'
                    extra = dict(path=paths[j:j+size]) if stage == 'train' else {}
                    np.savez(path, x=x[j:j+size+n-1], y=target[j:j+size], **extra)
                    parts[stage].append(path)
            del raw
    if not sizes['train'] or (columns is None and (not sizes['validation'] or not sizes['calibration'] or np.any((counts > 0).sum(1) < 2))):
        raise ValueError('Недостаточно данных или классов для всех горизонтов. Расширьте период или уменьшите нейтральную зону.')
    if columns is None:
        if np.any(totals[0] == 0):
            raise ValueError('Для одного из входов нет наблюдений на обучении.')
        mean = totals[1]/totals[0]
        std = np.sqrt(np.maximum(totals[2]/totals[0] - mean**2, 1e-12))
        columns = [dict(name=k, mean=float(m), std=float(s)) for k, m, s in zip(cfg['features'], mean, std)]
    meta = dict(columns=columns, validation=sizes['validation'], samples=sizes['train'], calibration=sizes['calibration'],
                labelCounts=counts.tolist(), symbols=instruments, horizons=hs, **limits)
    return parts, meta


def tensors(raw, columns, device):
    x = torch.as_tensor(raw, device=device, dtype=torch.float32)
    mean = x.new_tensor([c['mean'] for c in columns])
    std = x.new_tensor([c['std'] for c in columns])
    return ((x - mean)/std).nan_to_num(nan=0.).clamp_(-8, 8)


def batches(paths, cfg, meta, device, *, shuffle):
    auxiliary = shuffle and cfg["architecture"] in ("Linear", "HypeNet")
    files = list(paths)
    if shuffle:
        np.random.shuffle(files)
    # Каждый блок включает свой контекст слева. Индексы выбирают только допустимые начала окон.
    for i in range(0, len(files), 12):
        data, targets, offsets = [], [], []
        extra = []
        offset = 0
        for path in files[i:i+12]:
            with np.load(path) as f:
                x, y = f['x'], f['y']
                if auxiliary:
                    extra.append(f['path'][(y >= 0).any(1)])
            valid = np.flatnonzero((y >= 0).any(1))
            offsets.append(valid + offset)
            targets.append(y[valid])
            offset += len(x)
            data.append(x)
        raw = tensors(np.concatenate(data), meta['columns'], device)
        seq = raw.unfold(0, cfg['lookback'], 1).transpose(1, 2)
        idx = torch.as_tensor(np.concatenate(offsets), device=device)
        y = torch.as_tensor(np.concatenate(targets), dtype=torch.long, device=device)
        aux = torch.as_tensor(np.concatenate(extra), device=device) if auxiliary else None
        if shuffle:
            order = torch.randperm(len(idx), device=device)
            idx, y = idx[order], y[order]
            if auxiliary:
                aux = aux[order]
        for j in range(0, len(idx), cfg['batch']):
            sl = slice(j,j+cfg['batch'])
            yield seq.index_select(0, idx[sl]), y[sl], aux[sl] if auxiliary else None


def prediction(model, x, cfg):
    """Каждая архитектура даёт сопоставимые логиты трёх классов на каждый срок."""
    name = cfg['architecture']
    if name in TABLES:
        return torch.as_tensor(tabular.predict(model, x.numpy())), None
    output = model(x)
    if name == 'Linear':
        # Порог в тех же единицах, что и нормированный прогноз доходности.
        scale = output.new_tensor([(h/30)**.5 for h in tr.HORIZONS])
        limit = cfg['margin'] / (100*scale)
        # Логистическая ошибка с масштабом 0.5. Вероятности трёх интервалов.
        down = torch.sigmoid((-limit-output)*2)
        up = torch.sigmoid((output-limit)*2)
        return torch.stack((down, 1-down-up, up), -1).clamp_min(1e-8).log(), output
    if name == 'HypeNet':
        return output[..., 3:6], output
    return output, None


def objective(name, logits, output, labels, path):
    mask = labels >= 0
    if name == 'Linear':
        return (F.smooth_l1_loss(output, path[...,0], reduction='none') * mask).sum()/mask.sum()
    ce = F.cross_entropy(logits.reshape(-1, 3), labels.flatten(), ignore_index=-1)
    if name != 'HypeNet':
        return ce
    q = output.new_tensor([.1,.5,.9])
    err = path[...,0:1] - output[...,:3]
    quantile = torch.maximum(q*err, (q-1)*err).mean(-1)
    excursion = F.smooth_l1_loss(output[...,6:], path[...,1:], reduction='none').mean(-1)
    return ce + ((.2*quantile + .1*excursion)*mask).sum()/mask.sum()


@torch.inference_mode()
def measure(model, paths, cfg, meta, device, report, *, calibrate):
    if cfg['architecture'] not in TABLES:
        model.eval()
    grid = [.5, .75, 1., 1.25, 1.5, 2., 3., 5., 8.] if calibrate else [1.]
    losses = torch.zeros((len(grid), len(tr.HORIZONS)), device=device, dtype=torch.double)
    total = torch.zeros_like(losses[0])
    correct = torch.zeros_like(total)
    temps = torch.tensor(grid, device=device)[:,None,None,None]
    for j, (x, y, _) in enumerate(batches(paths, cfg, meta, device, shuffle=False)):
        if j % 64 == 0:
            report()
        logits, _ = prediction(model, x, cfg)
        total += (y >= 0).sum(0)
        correct += (logits.argmax(-1) == y).sum(0)
        ids = y.clamp_min(0)[None,:,:,None].expand(len(grid),-1,-1,1)
        logp = (logits.unsqueeze(0)/temps).log_softmax(-1).gather(-1, ids).squeeze(-1)
        losses -= (logp * (y >= 0)).sum(1)
    if (total == 0).any() or not losses.isfinite().all():
        raise ValueError('Недостаточно окон для всех горизонтов или неверный прогноз.')
    if not calibrate:
        return float((losses[0]/total).mean())
    best, choice = losses.min(0)
    return dict(validationAccuracy=(correct/total).tolist(), validationLoss=(best/total).tolist(),
                temperature=[grid[i] for i in choice.tolist()], validationCounts=total.long().tolist())


def _network(parts, cfg, meta, device, report, initial):
    model = build(cfg).to(device)
    if initial is not None:
        model.load_state_dict(initial)
    options = dict(lr=cfg['lr'], weight_decay=cfg['decay'])
    if device == 'cuda':
        options['fused'] = True
    optimizer = getattr(torch.optim, cfg['optimizer'])(model.parameters(), **options)
    losses, validation = [], []
    best = reference = float('inf')
    stale = 0
    reason = 'Лимит эпох'
    epochs = cfg['epochs']
    for epoch in range(epochs):
        model.train()
        seen = 0
        loss_sum = torch.zeros((), device=device)
        stage = f'Эпоха {epoch + 1}/{epochs}'
        for j, (x, y, path) in enumerate(batches(parts['train'], cfg, meta, device, shuffle=True)):
            if j % 64 == 0:
                report(stage, .94 * (epoch + .9*seen/meta['samples']) / epochs)
            optimizer.zero_grad(set_to_none=True)
            logits, output = prediction(model, x, cfg)
            loss = objective(cfg['architecture'], logits, output, y, path)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['clip'])
            optimizer.step()
            seen += len(y)
            loss_sum += loss.detach() * (y >= 0).sum()
        if seen != meta['samples'] or not loss_sum.isfinite():
            raise ValueError('Нарушена выборка или расходится функция потерь.')
        losses.append(loss_sum.item()/sum(map(sum, meta['labelCounts'])))
        if not parts.get('validation'):
            weights, chosen = model.state_dict(), epoch+1
            reason = 'Дообучение по заданному числу эпох'
            continue
        def status():
            report(stage+' · валидация', .94*(epoch+.9)/epochs)
        score = measure(model, parts['validation'], cfg, meta, device, status, calibrate=False)
        validation.append(score)
        if score < best:
            best, chosen = score, epoch+1
            weights = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if score < reference - cfg['minDelta']:
            stale, reference = 0, score
        else:
            stale += 1
        if stale >= cfg['patience']:
            reason = 'Остановка по проверочной потере'
            break
    model.load_state_dict(weights)
    weights = {k:v.detach().cpu() for k,v in weights.items()}
    info = dict(parameters=sum(p.numel() for p in model.parameters()), layers=str(model),
                optimizer=cfg['optimizer'], losses=losses, validationLosses=validation,
                bestEpoch=chosen, stopReason=reason)
    return model, weights, info


def fit(source, config, fingerprint, prepared, report, initial=None, base_temperature=None):
    start = perf_counter()
    parts, meta = prepared
    table = config['architecture'] in TABLES
    device = 'cuda' if not table and torch.cuda.is_available() else 'cpu'
    set_seed(config['seed'])
    if table:
        weights, info = tabular.fit(parts, config, meta, lambda msg,p:report(msg,p*.94), initial)
        model = weights
        info['optimizer'] = 'Табличный алгоритм'
    else:
        model, weights, info = _network(parts, config, meta, device, report, initial)
    if base_temperature is None:
        quality = measure(model, parts['calibration'], config, meta, device,
                          lambda:report('Калибровка',.96), calibrate=True)
    else:
        quality = dict(temperature=base_temperature)
    details = dict(meta, **quality, **info, source=source.name, fingerprint=fingerprint,
                   device=torch.cuda.get_device_name() if device == 'cuda' else 'CPU', torch=str(torch.__version__),
                   elapsed=round(perf_counter()-start, 2), adaptSamples=0)
    return weights, details


def adapt(source, cfg, symbols, weights, meta, test, folder, report):
    """Отдельная копия весов одной монеты. Базовые веса и нормировка неизменны."""
    ticker = cfg['adapt']
    stop = tr.midnight(test['start']) - DAY
    start = max(tr.midnight(cfg['start']), stop - cfg['adaptDays']*DAY)
    # Короткая адаптация использует температуры общей сети. На одном дне
    # нельзя заново откалибровать 12-часовой прогноз без пересечения меток.
    local = dict(cfg, start=tr.iso(start), end=tr.iso(stop-DAY), epochs=cfg['adaptEpochs'],
                 lr=cfg['adaptLr'], calibration=0, validation=0)
    subset = [s for s in symbols if s['name'] == ticker]
    if not subset or tr.midnight(subset[0]['last']) < stop-DAY:
        raise ValueError(f'{ticker} · нет свежих данных перед началом проверки.')
    with TemporaryDirectory(dir=folder) as temp:
        prepared = prepare(source, subset, local, temp, report, columns=meta['columns'])
        if min(map(sum, prepared[1]['labelCounts'])) == 0:
            raise ValueError('Увеличьте период дообучения для длинных горизонтов.')
        tuned, info = fit(source, local, meta['fingerprint'], prepared, report, initial=weights,
                          base_temperature=meta['temperature'])
    info.update(start=local['start'], end=local['end'])
    return tuned, dict(meta, adaptation=info, adaptSamples=info['samples'])

