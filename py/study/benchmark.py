"""Подбор на пяти окнах и оценка зафиксированных финалистов на трёх следующих."""
import argparse
from dataclasses import asdict
from itertools import groupby
import json
import re

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from execution import DAY, MIN
from experiments.payoff import replay, paired_block_interval
from experiments.payoff_study import BASE, STRESS, PORTFOLIO, Window, write_json
from paths import STUDIES_DIR
from study.diagnostics import direction, sensitivity
from study.estimators import grid, fit_predict, inputs, FAMILIES, EPOCHS, BATCH
from study.panel import prepare, read_paths, N_DEV

HURDLES = (20, 40, 80)
RULES = ('Пропуск', 'Лонг', 'Шорт', 'Импульс', 'Откат')


def masks(time, last, window, rolling):
    """Разделяет по времени решения, проверяет полное завершение обеих траекторий."""
    if window.fit_end >= window.begin or np.any(last <= time):
        raise ValueError('Некорректные границы оценки')
    train = last <= window.fit_end
    if rolling:
        train &= time >= window.fit_end - rolling * DAY
    test = (time >= window.begin) & (last <= window.end)
    if not train.any() or not test.any() or last[train].max() >= time[test].min():
        raise ValueError('Некорректные границы оценки')
    return train, test


def score(w, events, paths, direction, priority):
    """Воспроизводит один портфель при двух сценариях с одинаковыми сигналами."""
    result = {}
    for key, spec in [('base', BASE), ('stress', STRESS)]:
        run = replay(events['time'], events['symbol'], direction, priority,
                     paths[key], w.begin, w.end, spec, PORTFOLIO)
        if (run.status == 'missing_path').any():
            raise ValueError('Отсутствует траектория исполнения')
        result[key] = float(run.daily.sum())
        trades = run.trades
        net = float(trades.gross_usdt.sum(skipna=False) - trades.fee_usdt.sum(skipna=False)
                    - trades.spread_impact_usdt.sum(skipna=False) - trades.funding_usdt.sum(skipna=False))
        if (not np.isfinite(run.daily).all() or not np.isfinite(net)
                or not np.isclose(result[key], net, atol=1e-8, rtol=0)
                or not np.isclose(result[key], trades.net_usdt.sum(skipna=False), atol=1e-8, rtol=0)):
            raise ArithmeticError('Расходы, сделки и дневной результат не сходятся')
        if key == 'base':
            result.update(days=run.daily.tolist(), count=len(trades), wins=int((trades.net_usdt > 0).sum()),
                          gross=float(trades.gross_usdt.sum()), long=int((trades.side == 1).sum()),
                          by_symbol=trades.groupby('symbol').net_usdt.sum().to_dict())
    return result


def errors(pred, actual):
    """Считает ошибки по всем исполнимым сигналам до применения торгового порога."""
    pred, actual = np.asarray(pred, dtype=float), np.asarray(actual, dtype=float)
    if (pred.ndim != 1 or pred.shape != actual.shape or not np.isfinite(pred).all()
            or np.isinf(actual).any()):
        raise ValueError('Некорректные прогнозы или метки')
    valid = np.isfinite(actual)
    diff = pred[valid] - actual[valid]
    moving = valid & (actual != 0)
    return dict(n=int(valid.sum()), absolute=float(np.abs(diff).sum()), squared=float(diff @ diff),
                moving=int(moving.sum()), wrong=int((np.sign(pred[moving]) != np.sign(actual[moving])).sum()))


def summarize(rows):
    """Объединяет дни, ошибки и сделки, сохраняя различия между периодами."""
    days = np.concatenate([r['days'] for r in rows])
    net = float(days.sum())
    curve = np.r_[0., days.cumsum()]
    trades = sum(r['count'] for r in rows)
    stats = dict(net=net, daily=net / len(days), count=trades, per_trade=net / trades if trades else None,
                 gross=sum(r['gross'] for r in rows), long=sum(r['long'] for r in rows),
                 win=100 * sum(r['wins'] for r in rows) / trades if trades else None,
                 stress=sum(r['stress'] for r in rows) / len(days),
                 drawdown=float((np.maximum.accumulate(curve) - curve).max()),
                 positive=sum(r['base'] > 0 for r in rows))
    if 'n' in rows[0]:
        n = sum(r['n'] for r in rows)
        moving = sum(r['moving'] for r in rows)
        stats.update(n=n, moving=moving, mae=sum(r['absolute'] for r in rows) / n if n else None,
                     rmse=(sum(r['squared'] for r in rows) / n) ** .5 if n else None,
                     wrong=100 * sum(r['wrong'] for r in rows) / moving if moving else None)
    return stats


def select(rows):
    """Замораживает по одному варианту семейства с минимумом 30 сделок в каждом окне."""
    eligible = [r for r in rows if min(x['count'] for x in r['folds']) >= 30]
    ordered = sorted(eligible, key=lambda r: (r['total']['daily'], r['total']['stress']), reverse=True)
    leaders = {}
    for row in ordered:
        leaders.setdefault(row['family'], row['id'])
    return list(leaders.values())


def predict_window(stage, trials, window, raw, time, last, actual, test):
    """Нормирует один раз для группы одинаковых входов и обучает модели на прошлом."""
    index = 0
    for (rolling, bars, _, _), group in groupby(trials, key=lambda pair: pair[1].input_key):
        train, _ = masks(time, last, window, rolling)
        train &= np.isfinite(actual)
        if not train.any():
            raise ValueError(f'Нет размеченных данных до окна {window.fold}')
        available = train | test
        fit, evaluate = train[available], test[available]
        x = None
        for code, trial in group:
            if x is None:
                x = inputs(raw[available, -bars:], trial, fit)
            if index % 20 == 0:
                print(f'{stage} · окно {window.fold + 1} · {index}/{len(trials)}', flush=True)
            index += 1
            pred, params = fit_predict(trial, x, actual[available], fit, evaluate)
            yield code, pred, params, int(fit.sum())


def evaluate_window(window, rows, events, paths, test, actual, forecasts):
    """Оценивает готовые прогнозы и контрольные правила на одинаковых событиях."""
    ev = {key: values[test] for key, values in events.items()}
    prices = {key: values.select(test) for key, values in paths.items()}
    impulse = ev['impulse']
    ones = np.ones_like(impulse)
    for rule, sign in zip(RULES, (0 * ones, ones, -ones, impulse, -impulse), strict=True):
        rows[rule]['folds'].append(score(window, ev, prices, sign, ones))

    predictions = {'event': np.flatnonzero(test), 'actual': actual}
    for code, pred, params, trained in forecasts:
        diagnostic = errors(pred, actual)
        predictions[code] = pred
        for threshold in HURDLES:
            row = rows.get(f'{code}-{threshold}')
            if row is None:
                continue
            outcome = score(window, ev, prices, direction(pred, threshold), abs(pred))
            row['params'] = params
            row['folds'].append(dict(**outcome, **diagnostic, trained=trained))
    return predictions


def benchmark(folder):
    """Пишет результат подбора до запуска поздней проверки, журнал прогнозов хранит локально."""
    meta = json.loads((folder / 'panel.json').read_bytes())
    raw = np.load(folder / 'x.npy', mmap_mode='r')
    with np.load(folder / 'events.npz') as data:
        events = dict(data)
    paths = {name: read_paths(folder, name) for name in ('base', 'stress')}
    base = paths['base']
    last = paths['stress'].entry + BASE.horizon * MIN
    actual = np.where((base.notional > 0) & (base.reason != 'double_touch'), base.gross[:, 0] * 10000., np.nan)
    configs = {f'{i:03d}': t for i, t in enumerate(grid(), 1)}
    variants = {f'{code}-{h}': dict(id=f'{code}-{h}', **asdict(t), threshold=h)
                for code, t in configs.items() for h in HURDLES}
    variants.update({k: dict(id=k, family=k) for k in RULES})
    results, selected = {}, []
    meta.update(epochs=EPOCHS, batch=BATCH, families=FAMILIES, rules=RULES, thresholds=HURDLES,
                torch_version=str(torch.__version__), cudnn_deterministic=True,
                device=torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu')
    for stage, folds in [('dev', meta['windows'][:N_DEV]), ('check', meta['windows'][N_DEV:])]:
        ids = list(variants) if stage == 'dev' else selected + list(RULES)
        rows = {k: dict(**variants[k], folds=[]) for k in ids}
        trials = sorted(((code, t) for code, t in configs.items() if any(f'{code}-{h}' in rows for h in HURDLES)),
                        key=lambda pair: pair[1].input_key)
        for fold in folds:
            window = Window(**fold)
            train, test = masks(events['time'], last, window, 0)
            targets = actual[test & np.isfinite(actual)]
            fold.update(train=int((train & np.isfinite(actual)).sum()), signals=int(test.sum()),
                        scored=len(targets), zero_mae=float(np.mean(abs(targets))) if len(targets) else None)
            forecasts = predict_window(stage, trials, window, raw, events['time'], last, actual, test)
            predictions = evaluate_window(window, rows, events, paths, test, actual[test], forecasts)
            np.savez(folder / f'predictions-{window.fold}.npz', **predictions)
        for row in rows.values():
            row['total'] = summarize(row['folds'])
        if stage == 'dev':
            selected = select([r for k, r in rows.items() if k not in RULES])
            if not selected:
                raise ValueError('Нет кандидатов с достаточной частотой сделок')
            write_json(folder / 'selection.json', selected)
            print('Зафиксированы', selected, flush=True)
        else:
            control = rows['Лонг']['folds']
            for row in rows.values():
                row['interval'] = paired_block_interval([f['days'] for f in row['folds']], 7)
                delta = [np.subtract(f['days'], ref['days'])
                         for f, ref in zip(row['folds'], control, strict=True)]
                row['vs_long'] = paired_block_interval(delta, 7)
        results[stage] = list(rows.values())
        write_json(folder / f'{stage}.json', results[stage])
    summary = dict(meta=meta, selected=selected, **results)
    sensitivity(folder, summary)
    write_json(folder / 'summary.json', summary)


def main():
    """Запускает полный опыт в новом каталоге или обновляет только HTML."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', help='Имя серии в artifacts/studies')
    parser.add_argument('--report-only', action='store_true', help='Повторно собрать отчёт из итогов')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', args.name):
        parser.error('Недопустимое имя серии')
    folder = STUDIES_DIR / args.name
    if not args.report_only and folder.exists():
        parser.error("Серия уже существует. Укажите другое имя или --report-only.")
    if not args.report_only:
        prepare(folder)
        torch.set_num_threads(2)
        with threadpool_limits(2):
            benchmark(folder)
    from study.report import render
    render(folder)


if __name__ == '__main__':
    main()

