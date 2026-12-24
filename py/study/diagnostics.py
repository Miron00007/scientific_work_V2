"""Проверка зависимости позднего результата от монеты и выбора направления."""
import numpy as np

from experiments.payoff import replay
from experiments.payoff_study import BASE, STRESS, PORTFOLIO
from study.panel import read_paths


def direction(values, threshold):
    """Открывает позицию только при строгом превышении порога в б.п."""
    return np.where(abs(values) > threshold, np.sign(values), 0).astype(int)


def sensitivity(folder, summary):
    """Повторяет исполнения без лучшего тикера и меняет сторону на тех же входах."""
    with np.load(folder / 'events.npz') as data:
        time, symbols = data['time'], data['symbol']
    paths = read_paths(folder, 'base')
    windows = summary['meta']['windows']
    count = len(summary['check'][0]['folds'])
    predictions = []
    for window in windows[-count:]:
        with np.load(folder / f"predictions-{window['fold']}.npz") as data:
            predictions.append(dict(data))
    for row in summary['check']:
        if 'group' not in row:
            continue
        pnl = {}
        for part in row['folds']:
            for symbol, value in part['by_symbol'].items():
                pnl[symbol] = pnl.get(symbol, 0.) + value
        if not pnl:
            continue
        best = max(pnl, key=pnl.get)
        omitted = same_long = same_short = 0.
        fills = 0
        extra_cost = 0.
        for w, pred, fold in zip(windows[-count:], predictions, row['folds']):
            ids = pred['event']
            values = pred[row['id'].split('-')[0]]
            side = direction(values, row['threshold'])
            prices = paths.select(ids)
            args = (w['begin'], w['end'], BASE, PORTFOLIO)
            result = replay(time[ids], symbols[ids], side, abs(values), prices, *args)
            if not np.allclose(result.daily, fold['days'], atol=1e-7, rtol=0):
                raise ValueError(f"Дневной результат {row['id']} расходится с прогнозами")
            ix = result.trades.event.to_numpy(dtype=int)
            extra_cost += prices.notional[ix].sum() * (STRESS.spread - BASE.spread)
            same_long += prices.net[ix, 0] @ prices.notional[ix]
            same_short += prices.net[ix, 1] @ prices.notional[ix]
            keep = symbols[ids] != best
            alternative = replay(time[ids][keep], symbols[ids][keep], side[keep],
                                 abs(values[keep]), prices.select(keep), *args)
            omitted += alternative.daily.sum()
            fills += len(alternative.trades)
        row['sensitivity'] = dict(best=best, contribution=pnl[best], omitted=float(omitted),
                                  count=fills, spread_only=float(row['total']['net'] - extra_cost),
                                  long=float(same_long), short=float(same_short))

