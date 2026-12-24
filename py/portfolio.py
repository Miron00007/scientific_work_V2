"""Один счёт на все инструменты, отдельная проверка каждого горизонта."""
import math
from collections import defaultdict

import numba
import numpy as np

from execution import MIN


_REASONS = ('', 'Лимит времени', 'Смена направления', 'Снижение уверенности',
            'Тейк-профит', 'Стоп-лосс', 'Конец проверки', 'Конец истории',
            'Оценка без оборота')


@numba.njit(cache=True)
def _scores(prices, liquid, prob, h, margin):
    """Будущие наблюдения доступны только здесь, отдельно от принятия решений."""
    scored = correct = 0
    loss = 0.
    for i in range(len(prices) - h):
        for j in range(prices.shape[1]):
            if not (liquid[i, j] and liquid[i+h, j]):
                continue
            start = np.float64(prices[i, j])
            end = prices[i+h, j]
            high = np.float32(round(start*(1 + margin/10000.), 12))
            low = np.float32(round(start*(1 - margin/10000.), 12))
            actual = 2 if end > high else 0 if end < low else 1
            scored += 1
            correct += prob[i, j].argmax() == actual
            loss -= math.log(max(1e-15, prob[i, j, actual]))
    return scored, correct, loss


@numba.njit(cache=True)
def _run(prices, liquid, prob, step, horizon, slots, side_filter, entry, exit_level,
         take, stop, minimum, maximum, fee, spread, funding, excluded):
    ticks, n = prices.shape
    opened = np.full(n, -1, np.int64)
    amounts = np.zeros(n, np.float64)
    sides = np.zeros(n, np.int8)
    candidates = np.empty(slots, np.int64)
    ranks = np.empty(slots, np.float64)
    directions = np.empty(slots, np.int8)
    equity = np.empty(ticks, np.float64)
    events = []
    active = missed = forced = signals = 0
    net = baseline = 0.
    for i in range(ticks):
        # Решения не знают оборот минуты исполнения. Лимит закрытой позиции
        # освобождается только на следующем шаге.
        free = slots - active
        count = 0
        floating = 0.
        for j in range(n):
            if j == excluded:
                continue
            price = np.float64(prices[i, j])
            if np.isnan(price):
                continue
            # Конец доступного интервала — заранее заданная граница проверки
            # инструмента. Оборот последней минуты для выбора границы не используется.
            last = i == ticks - 1 or np.isnan(prices[i+1, j])
            side = sides[j]
            short, flat, long = prob[i, j]
            if (min(short, flat, long) < 0 or max(short, flat, long) > 1
                    or not abs(short + flat + long - 1.) <= 1e-6):
                raise ValueError('Некорректные вероятности модели.')
            signals += 1
            rank = max(short, long)
            leader = 1 if long > max(short, flat) else -1 if short > max(long, flat) else 0

            if side:
                start = opened[j]
                amount = amounts[j]
                elapsed = (i-start) * step
                opened_price = np.float64(prices[start, j])
                change = price / opened_price - 1.
                pnl = side * amount * change
                carry = funding * elapsed / 480.
                reason = 0
                if last:
                    reason = 6 if i == ticks - 1 else 7
                elif stop and side * price <= side * np.float32(opened_price*(1. - side*stop)):
                    reason = 5
                elif take and side * price >= side * np.float32(opened_price*(1. + side*take)):
                    reason = 4
                elif elapsed >= horizon:
                    reason = 1
                elif leader == -side:
                    reason = 2
                elif prob[i, j, 1+side] < exit_level:
                    reason = 3
                if reason and not liquid[i, j]:
                    missed += 1
                    reason = 8 if last else 0
                    forced += last
                if reason:
                    costs = amount * (fee * (2. + change) + spread + carry)
                    net += pnl - costs
                    baseline += amount * change - costs
                    events.append((j, start, i, side, amount, reason, pnl, costs))
                    active -= 1
                    sides[j] = 0
                else:
                    floating += pnl - amount * (fee + spread/2 + carry)
                continue

            if not free or last or not leader or (side_filter and leader != side_filter):
                continue
            if rank < entry or (minimum == 0 and rank == entry and entry < 1):
                continue
            # Только лучшие free сигналов. При равной оценке сохраняем порядок тикеров.
            if count == free and rank <= ranks[count-1]:
                continue
            k = min(count, free - 1)
            while k and rank > ranks[k-1]:
                candidates[k], ranks[k], directions[k] = candidates[k-1], ranks[k-1], directions[k-1]
                k -= 1
            candidates[k], ranks[k], directions[k] = j, rank, leader
            count = min(free, count+1)

        for k in range(count):
            j = candidates[k]
            if not liquid[i, j]:
                missed += 1
                continue
            # Размер определяем один раз. При пороге 100% возможна только
            # максимальная уверенность. Для фиксированного размера границы равны.
            weight = (ranks[k]-entry)/(1.-entry) if entry < 1. else 1.
            amount = minimum + (maximum-minimum)*weight
            amounts[j] = amount
            opened[j], sides[j] = i, directions[k]
            active += 1
            floating -= amount * (fee + spread/2)
        equity[i] = net + floating
    return events, equity, baseline, missed, forced, signals


def evaluate(times, symbols, prices, liquid, prob, horizon, test, margin):
    """Сетка [время исполнения, тикер], оценки снижения, нейтрального класса и роста."""
    ticks, n = len(times), len(symbols)
    if ticks < 2 or not n or len(set(symbols)) != n or prices.shape != (ticks, n) or liquid.shape != prices.shape:
        raise ValueError('Не совпадают время, инструменты и цены.')
    dt = int(times[1] - times[0])
    if dt <= 0 or dt % MIN or np.any(np.diff(times) != dt) or horizon <= 0 or (horizon*MIN) % dt:
        raise ValueError('Нарушена сетка времени или горизонт не кратен свече.')
    step = dt // MIN
    if test['sizing'] not in ('fixed', 'confidence'):
        raise ValueError('Неизвестный способ расчёта позиции.')
    maximum = float(test['amount'])
    minimum = float(test['minimum']) if test['sizing'] == 'confidence' else maximum
    if (np.any(prices <= 0) or np.any(np.isinf(prices)) or np.any(liquid & np.isnan(prices))
            or test['slots'] < 1 or not 0 <= minimum <= maximum or not 0 < maximum < math.inf
            or not 0 <= test['exit'] < test['entry'] <= 1):
        raise ValueError('Проверьте цены и ограничения счёта.')
    if prob is None or prob.shape != (ticks, n, 3):
        raise ValueError('Требуются три оценки каждого прогноза.')
    allowed = {'both': 0, 'long': 1, 'short': -1}[test['side']]
    # Сравниваем с точностью прогноза, в частности при точном попадании в порог.
    thresholds = np.array([test['entry'], test['exit']], dtype=np.result_type(prob.dtype, np.float32))
    args = (
        prices, liquid, prob, step, horizon, min(test['slots'], n), allowed,
        *thresholds, test['take']/10000, test['stop']/10000, minimum, maximum,
        test['fee']/10000, test['spread']/10000, test['funding']/10000)
    events, equity, baseline, missed, forced, signals = _run(*args, -1)
    scored, correct, loss = _scores(prices, liquid, prob, horizon//step, margin)
    trades = []
    for j, a, b, side, amount, reason, pnl, costs in events:
        trades.append(dict(symbol=symbols[j], side='long' if side == 1 else 'short',
                           entry=int(times[a]), exit=int(times[b]), amount=amount,
                           open=float(prices[a, j]), close=float(prices[b, j]),
                           confidence=float(prob[a, j, 1+side]), exitConfidence=float(prob[b, j, 1+side]),
                           entryScores=prob[a, j].tolist(), exitScores=prob[b, j].tolist(),
                           reason=_REASONS[reason], gross=pnl, costs=costs, net=pnl-costs))
    count = len(trades)
    by_symbol = defaultdict(float)
    for trade in trades:
        by_symbol[trade['symbol']] += trade['net']
    best_symbol = max(by_symbol, key=by_symbol.get, default=None)
    # Освободившиеся места меняют все последующие входы. Пересчитываем
    # портфель без лидера с теми же весами, ценами и лимитами.
    without_symbol = float(_run(*args, symbols.index(best_symbol))[1][-1]) if best_symbol else 0.
    gross = math.fsum(t['gross'] for t in trades)
    costs = math.fsum(t['costs'] for t in trades)
    net = float(equity[-1])
    if not math.isclose(net, gross-costs, abs_tol=1e-7):
        raise ArithmeticError('Расходы не сходятся с результатом счёта.')
    peak = np.maximum.accumulate(np.maximum(equity, 0.))
    stats = dict(net=net, gross=gross, costs=costs, count=count, baseline=baseline,
                 long=sum(t['side'] == 'long' for t in trades),
                 win=sum(t['net'] > 0 for t in trades)/count if count else None,
                 drawdown=float(np.max(peak - equity)), signals=signals, scored=scored,
                 accuracy=correct/scored if scored else None, loss=loss/scored if scored else None,
                 symbols=int(np.isfinite(prices).any(axis=0).sum()), tradedSymbols=len(by_symbol),
                 noFill=missed, forced=forced,
                 withoutBest=net-max(0., max((t['net'] for t in trades), default=0.)),
                 bestSymbol=best_symbol, withoutSymbol=without_symbol)
    return dict(stats=stats, points=[[int(t), float(v)] for t, v in zip(times, equity)], trades=trades)

