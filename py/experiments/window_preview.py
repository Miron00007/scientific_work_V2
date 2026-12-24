"""Подсчёт окон из TXT на тех же границах, что и при обучении."""
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import datasets as ds
import workflow as p
import features as u
from execution import DAY, MIN
from presentation import live, progress, show, table


def scan(symbols, move, hype):
    """Анализирует доступную историю и события без записи HDF5."""
    _, fast, slow = p.TIMEFRAMES
    step = fast * MIN
    spans, starts, samples, ranking, skipped = {}, {}, {}, [], []
    eligible_count = event_count = 0
    bar = progress(symbols, desc='Подсчёт окон из TXT', unit='монет')
    for symbol in bar:
        bar.set_postfix_str(f'{symbol} · событий до фильтров {event_count:,}')
        try:
            raw = u.parseSym(symbol)
            bars = u.aggregateNative(raw, fast)
            hours = u.aggregateNative(raw, slow)
            if not len(bars) or not len(hours):
                raise ValueError('нет полных баров')
        except (OSError, ValueError, IndexError) as exc:
            if symbol == 'BTC':
                raise
            skipped.append((symbol, str(exc)))
            continue
        spans[symbol] = int(bars['timestamp'][0]), int(bars['timestamp'][-1])
        starts[symbol] = hours['timestamp'][:p.CTX_LOOKBACK].copy()
        if symbol == 'BTC':
            continue
        frame = pd.DataFrame(bars[['timestamp', 'close', 'turnover']])
        frame['sigma'] = u.event_sigma(frame['close'], fast)
        frame = u.mark_events(frame, fast, move=move, **hype)
        ranking.extend(u.universe_rows(symbol, frame, step))
        eligible_count += int(frame['eligible'].sum())
        indices = np.flatnonzero(frame['event_causal'])
        event_count += len(indices)
        if not len(indices):
            continue
        labels = u.make_execution_labels(pd.DataFrame(raw), frame.iloc[indices], p.HORIZONS, fast)
        sigma = labels['label_sigma_1m'].to_numpy()
        valid = np.isfinite(sigma) & (sigma > 0) & np.isfinite(labels[
            [f'{column}_{h}' for h in p.HORIZONS for column in ('y', 'ret')]
        ]).all(axis=1).to_numpy()
        samples[symbol] = (indices[valid], bars['timestamp'][indices[valid]] + step,
                           labels['entry_traded'].to_numpy()[valid])
    return spans, starts, samples, u.rank_universe(ranking), eligible_count, event_count, skipped


def count_windows(spans, starts, samples, ranking):
    """Считает допустимые примеры по временным выборкам."""
    _, fast, slow = p.TIMEFRAMES
    step, slow_step = fast * MIN, slow * MIN
    duration = max(p.HORIZONS) * MIN
    splits = ds.make_splits(*ds.span_bounds(spans, step), embargo_min=max(p.HORIZONS) + 60)
    top = ranking[ranking['rank'] < p.TOP_N]
    top_days = {symbol: top['day'][top['sym'] == symbol.encode()] for symbol in samples}
    rows = []
    for split in splits:
        limits = ((0, split['tr_end']), (split['va_beg'], split['va_end']),
                  (split['te_beg'], split['te_end']))
        for mode, lookback in (('Табличные', 48), ('Последовательность', p.LOOKBACK),
                               ('С часовым контекстом', p.LOOKBACK)):
            totals = np.zeros(3, dtype=np.int64)
            test_days = set()
            test_coin_days = 0
            for symbol, (indices, decision, traded) in samples.items():
                days = decision // DAY
                allowed = (indices >= lookback - 1) & np.isin(days, top_days[symbol])
                first = spans['BTC'][0] + lookback * step + DAY
                if mode == 'С часовым контекстом':
                    if len(starts[symbol]) < p.CTX_LOOKBACK:
                        continue
                    first = max(first, starts[symbol][-1] + slow_step,
                                starts['BTC'][0] + p.CTX_LOOKBACK * slow_step + DAY)
                for j, (begin, end) in enumerate(limits):
                    mask = allowed & ds.window_mask(decision, begin, end, duration, first)
                    if j == 0:
                        mask &= traded
                    totals[j] += mask.sum()
                    if j == 2:
                        dates = set(days[mask])
                        test_days.update(dates)
                        test_coin_days += len(dates)
            utc = lambda ms: datetime.fromtimestamp(int(ms) / 1000, timezone.utc).strftime('%d.%m.%Y %H:%M')
            rows.append([split['fold'], mode, *totals, len(test_days), test_coin_days,
                         f"{utc(split['te_beg'])} – {utc(split['te_end'])}"])
    return rows


def preview(hype, grid_min):
    """Выводит ожидаемое количество примеров до сборки."""
    symbols = list(dict.fromkeys(['BTC', *u.read_symbols()]))
    before = p.source_manifest(symbols)
    with live(()) as panel:
        panel.status('Предпросмотр окон')
        spans, starts, samples, ranking, eligible, events, skipped = scan(symbols, grid_min // p.TIMEFRAMES[1], hype)
        panel.status('Минутные TXT прочитаны')
    if p.source_manifest(list(dict.fromkeys(['BTC', *u.read_symbols()]))) != before:
        raise ValueError('TXT изменились при подсчёте. Повторите после окончания обновления истории.')
    filters = u.HYPE_DEFAULTS | hype
    show(f"Монет с данными {len(spans) - 1} · подходящих закрытий {eligible:,} · событий до top-{p.TOP_N}, "
         f"меток и прогрева {events:,}. Шаг сетки {grid_min} мин.\n\n"
         + ' · '.join(f'{key}={value}' for key, value in filters.items()))
    if skipped:
        show('Пропуски\n\n' + '\n'.join(f'- {symbol} · {reason}' for symbol, reason in skipped))
    if len(spans) < 2:
        raise ValueError('Нет данных ни по одной монете кроме BTC.')
    show(table(['Фолд', 'Вход', 'Train', 'Val', 'Тест', 'Дат UTC с окном',
                'Пар монета × дата в тесте', 'Тест UTC'],
               count_windows(spans, starts, samples, ranking)))
