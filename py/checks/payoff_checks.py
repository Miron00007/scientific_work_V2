"""Сверка журналов и раздельная диагностика момента входа и стороны."""
import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from execution import DAY, MIN
from experiments.payoff import TRADE_COLUMNS

KEYS = ['fold', 'policy', 'scenario']
EVENT = ['fold', 'event_id']
DECISION = [*KEYS, 'event_id']
SCENARIOS = {'base': 'baseline', 'stress': 'stress'}
FILLED = ('filled', 'partial')
ATTEMPT = (*FILLED, 'no_fill', 'missing_path')
PAIR_COLUMNS = [*EVENT, 'symbol', 'day_ms', 'control_id', 'minutes_earlier']


@dataclass(frozen=True)
class Ledger:
    """Объединяет журналы событий, решений, исполнений и дней."""
    manifest: dict
    events: pd.DataFrame
    decisions: pd.DataFrame
    trades: pd.DataFrame
    daily: pd.DataFrame
    summary: pd.DataFrame


@dataclass(frozen=True)
class MatchSpec:
    """Ограничивает различия между сопоставляемыми событиями."""
    max_gap_min: int = 120
    factor: float = 2.

    def __post_init__(self):
        """Проверяет допустимость параметров при создании."""
        if type(self.max_gap_min) is not int or self.max_gap_min <= 0 or not math.isfinite(self.factor) or self.factor < 1:
            raise ValueError('Нужны положительный интервал и конечный коэффициент сравнения не меньше единицы.')


def read_ledger(directory):
    """Загружает журналы из каталога исследования."""
    directory = Path(directory)
    with (directory / 'manifest.json').open(encoding='utf8') as stream:
        manifest = json.load(stream)
    frames = {name: pd.read_csv(directory / f'{name}.csv.gz', dtype={'symbol': str})
              for name in ('events', 'decisions', 'trades', 'daily')}
    if frames['trades'].empty:
        # У ранних прогонов пустой журнал записывался сокращённым набором колонок.
        columns = [*TRADE_COLUMNS[1:], *DECISION]
        text = {'symbol', 'exit_reason', 'policy', 'scenario'}
        integers = {'decision_ms', 'entry_ms', 'exit_ms', 'side', 'fold', 'event_id'}
        frames['trades'] = pd.DataFrame({
            name: pd.Series(dtype=str if name in text else 'int64' if name in integers else 'float64')
            for name in columns
        })
    return Ledger(manifest, **frames, summary=pd.read_json(directory / 'summary.json'))


def require(condition, label):
    """Прерывает сверку при нарушении указанного условия."""
    if not condition:
        raise ValueError(f'Проверка журнала · {label}')


def verify(data):
    """Проверяет границы времени, связи между строками, лимиты и баланс каждой политики."""
    manifest, events, decisions, trades, daily, summary = (
        data.manifest, data.events, data.decisions, data.trades, data.daily, data.summary)
    windows = sorted(manifest['windows'], key=lambda row: row['begin'])
    require(bool(windows) and len({w['fold'] for w in windows}) == len(windows)
            and all(0 <= w['fit_end'] <= w['begin'] < w['end'] and w['begin'] % DAY == w['end'] % DAY == 0
                    for w in windows)
            and all(left['end'] <= right['begin'] for left, right in zip(windows, windows[1:])),
            'нарушен календарь обучений и оценок')
    dates = {w['fold']: np.arange(w['begin'], w['end'], DAY) for w in windows}
    bounds = pd.DataFrame(windows).set_index('fold')
    policies = summary['policy'].drop_duplicates().tolist()
    groups = pd.MultiIndex.from_product([dates.keys(), policies, SCENARIOS], names=KEYS).sort_values()

    require(not events.duplicated(EVENT).any() and set(events['fold']) == set(dates),
            'события повторяются или отсутствует окно')
    event_index = pd.MultiIndex.from_frame(events[EVENT])
    require(not summary.duplicated(KEYS).any() and summary.set_index(KEYS).index.sort_values().equals(groups),
            'сводка не покрывает все политики, окна и сценарии')
    require(not daily.duplicated([*KEYS, 'day_ms']).any() and
            daily.set_index(KEYS).index.unique().sort_values().equals(groups), 'неполный календарь дневного результата')
    for (fold, _, _), chunk in daily.groupby(KEYS, observed=True):
        require(np.array_equal(np.sort(chunk['day_ms']), dates[fold]), f'пропущен день UTC в календаре окна {fold}')

    aligned = bounds.loc[events['fold']]
    require((events['close_ms'].to_numpy() >= aligned['begin'].to_numpy()).all(),
            'событие до начала окна оценки')
    for scenario, settings in SCENARIOS.items():
        spec = manifest[settings]
        entry = ((events['close_ms'] + spec['feed_delay_ms'] + spec['latency_ms']) // MIN
                 + 1 + spec['extra_minutes']) * MIN
        require(np.array_equal(entry, events[f'{scenario}_entry_ms']) and
                (entry.to_numpy() + spec['horizon'] * MIN <= aligned['end'].to_numpy()).all(),
                f'вход или горизонт выходит за границы окна · {scenario}')

    expected = decisions.groupby(KEYS, observed=True).size().reindex(groups)
    require(not decisions.duplicated(DECISION).any()
            and decisions.set_index(KEYS).index.unique().sort_values().equals(groups)
            and expected.eq(np.array([int((events['fold'] == f).sum()) for f, _, _ in groups])).all()
            and pd.MultiIndex.from_frame(decisions[EVENT]).isin(event_index).all(),
            'решения не покрывают события один к одному')
    require(decisions['direction'].isin([-1, 0, 1]).all() and
            decisions['direction'].eq(0).equals(decisions['status'].eq('abstain')),
            'статус отказа расходится с направлением решения')

    picks = decisions.loc[decisions['status'].isin(FILLED), [*DECISION, 'direction', 'status']]
    require(not trades.duplicated(DECISION).any() and len(picks) == len(trades),
            'число исполнений расходится с журналом решений')
    booked = trades.merge(picks, on=DECISION, how='left', validate='one_to_one')
    require(booked['side'].eq(booked['direction']).all(), 'у сделки отсутствует решение с той же стороной')
    require((booked['notional_usdt'] > 0).all() and
            (booked['notional_usdt'] <= booked['requested_usdt'] + 1e-8).all() and
            booked['status'].eq('partial').equals(booked['notional_usdt'] < booked['requested_usdt']),
            'исполненный размер или статус частичного исполнения')
    for scenario in SCENARIOS:
        selected = trades[trades['scenario'] == scenario]
        keys = ['symbol', 'close_ms', *(f'{scenario}_{key}' for key in
                                        ('entry_ms', 'exit_ms', 'outcome', 'requested_usdt', 'possible_fill_usdt'))]
        priced = selected.merge(events[[*EVENT, *keys]], on=EVENT, validate='many_to_one',
                                how='left', suffixes=('', '_event'))
        require(priced['symbol'].eq(priced['symbol_event']).all() and
                priced['decision_ms'].eq(priced['close_ms']).all() and
                priced['entry_ms'].eq(priced[f'{scenario}_entry_ms']).all() and
                priced['exit_ms'].eq(priced[f'{scenario}_exit_ms']).all() and
                priced['exit_reason'].eq(priced[f'{scenario}_outcome']).all(),
                f'вход, выход или инструмент сделки расходится с минутным путём · {scenario}')
        require(np.allclose(priced['requested_usdt'], priced[f'{scenario}_requested_usdt'], atol=1e-8, rtol=0.)
                and np.allclose(priced['notional_usdt'], priced[f'{scenario}_possible_fill_usdt'], atol=1e-8, rtol=0.),
                f'размер сделки расходится с минутным путём · {scenario}')

    ordered = trades.sort_values('entry_ms')
    previous = ordered.groupby(KEYS + ['symbol'], observed=True)['exit_ms'].shift()
    require(not (ordered['entry_ms'] < previous).any(), 'позиции одного инструмента пересекаются')
    portfolio = manifest['portfolio']
    attempts = decisions[decisions['status'].isin(ATTEMPT)][[*DECISION]].merge(
        events[[*EVENT, 'base_entry_ms', 'stress_entry_ms']], on=EVENT, validate='many_to_one')
    attempts['entry_day'] = np.where(attempts['scenario'].eq('base'), attempts['base_entry_ms'],
                                     attempts['stress_entry_ms']) // DAY
    require(attempts.groupby([*KEYS, 'entry_day'], observed=True).size().le(portfolio['attempts_per_day']).all(),
            'превышен дневной лимит попыток')
    exposure = pd.concat([trades[[*KEYS, stamp, 'notional_usdt']].rename(columns={stamp: 'when'}).assign(
        change=lambda f: sign * f['notional_usdt'])
        for stamp, sign in [('entry_ms', 1), ('exit_ms', -1)]], ignore_index=True)
    path = exposure.groupby([*KEYS, 'when'], observed=True)['change'].sum().sort_index()
    opened = path.groupby(level=KEYS, observed=True).cumsum()
    cap = portfolio['starting_capital'] * portfolio['gross_limit']
    require(opened.between(-1e-8, cap + 1e-8).all(), 'превышен общий лимит номинала')

    net = trades['gross_usdt'] - trades[['fee_usdt', 'spread_impact_usdt', 'funding_usdt']].sum(axis=1, skipna=False)
    require(np.allclose(trades['net_usdt'], net, atol=1e-8, rtol=0.), 'комиссии и чистый результат сделки')
    days = daily.groupby(KEYS, observed=True)['net_usdt']
    total = days.sum().reindex(groups)
    actual = trades.groupby(KEYS, observed=True)['net_usdt']
    output = summary.set_index(KEYS).reindex(groups)
    require(np.isfinite(daily['net_usdt']).all() and output['days'].equals(days.size().reindex(groups))
            and np.array_equal(output['fills'], actual.size().reindex(groups, fill_value=0)),
            'число дней или сделок расходится со сводкой')
    require(np.allclose(total, actual.sum().reindex(groups, fill_value=0.), atol=1e-8, rtol=0.) and
            np.allclose(total, output['net_usdt'], atol=1e-8, rtol=0.) and
            np.allclose(total / output['days'] * 10000. / portfolio['starting_capital'],
                        output['bps_per_day'], atol=1e-8, rtol=0.), 'баланс сделок, дневного PnL и сводки')
    return {'окон': len(windows), 'дней UTC': sum(map(len, dates.values())), 'политик': len(policies),
            'событий': len(events), 'решений': len(decisions), 'сделок': len(trades)}


def direction_control(data, policy, scenario):
    """Сравнивает стороны на строго одинаковых исполнениях, номиналах и выходах."""
    trades = data.trades.loc[data.trades['policy'].eq(policy) & data.trades['scenario'].eq(scenario)]
    columns = [f'{scenario}_net_long_bps', f'{scenario}_net_short_bps']
    paired = trades.merge(data.events[[*EVENT, *columns]], on=EVENT, how='left', validate='many_to_one')
    result = paired[[*EVENT, 'symbol', 'entry_ms', 'side', 'notional_usdt']].copy()
    result['day_ms'] = result['entry_ms'] // DAY * DAY
    result['model_usdt'] = paired['net_usdt']
    result['long_usdt'] = paired[columns[0]] * paired['notional_usdt'] / 10000.
    result['short_usdt'] = paired[columns[1]] * paired['notional_usdt'] / 10000.
    chosen = np.where(result['side'].eq(1), result['long_usdt'], result['short_usdt'])
    require(np.allclose(chosen, result['model_usdt'], atol=1e-8, rtol=0.),
            f'выбранная сторона не воспроизводит журнал · {policy} / {scenario}')
    saved = data.summary.loc[data.summary['policy'].eq(policy) & data.summary['scenario'].eq(scenario)]
    by_fold = result.groupby('fold')['long_usdt'].sum().reindex(saved['fold'], fill_value=0.)
    require(np.allclose(by_fold, saved['same_entries_long_usdt'], atol=1e-8, rtol=0.),
            f'фиксированный лонг не воспроизводит сводку · {policy} / {scenario}')
    return result


def compare_timing(data, policy, scenario, spec=MatchSpec()):
    """Сравнивает попытку с более ранним отказом по той же монете в те же сутки UTC."""
    visible = [*EVENT, 'symbol', 'close_ms', 'sigma', 'to_24h_log', 'features_ready',
               f'{scenario}_requested_usdt']
    decisions = data.decisions.loc[data.decisions['policy'].eq(policy) & data.decisions['scenario'].eq(scenario),
                                   [*EVENT, 'direction', 'status']]
    joined = data.events[visible].merge(decisions, on=EVENT, validate='one_to_one')
    joined['day_ms'] = joined['close_ms'] // DAY * DAY
    attempts = joined[joined['status'].isin(ATTEMPT)]
    available = joined.loc[joined['direction'].eq(0) & joined['features_ready'] & joined['sigma'].gt(0)
                           & joined[f'{scenario}_requested_usdt'].gt(0)]
    keys = ['fold', 'symbol', 'day_ms']
    alternatives = {key: points.sort_values(['close_ms', 'event_id']) for key, points in available.groupby(keys)}
    tolerance = math.log10(spec.factor)
    result = []
    for key, chosen in attempts.groupby(keys):
        if key not in alternatives:
            continue
        control = alternatives[key]
        control_times = control['close_ms'].to_numpy()
        control_ids = control['event_id'].to_numpy()
        vols = control['sigma'].to_numpy()
        turnovers = control['to_24h_log'].to_numpy()
        sizes = control[f'{scenario}_requested_usdt'].to_numpy()
        used = np.zeros(len(control), dtype=bool)
        cols = ['close_ms', 'event_id', 'sigma', 'to_24h_log', f'{scenario}_requested_usdt']
        for stamp, event, vol, turnover, size in chosen.sort_values(['close_ms', 'event_id'])[cols].itertuples(index=False, name=None):
            begin = np.searchsorted(control_times, stamp - spec.max_gap_min * MIN)
            end = np.searchsorted(control_times, stamp)
            valid = np.flatnonzero(~used[begin:end] &
                                   (vols[begin:end] >= vol / spec.factor) & (vols[begin:end] <= vol * spec.factor) &
                                   (np.abs(turnovers[begin:end] - turnover) <= tolerance) &
                                   (sizes[begin:end] >= size / spec.factor) & (sizes[begin:end] <= size * spec.factor))
            if len(valid):
                index = begin + valid[-1]
                used[index] = True
                fold, symbol, day = key
                result.append((fold, event, symbol, day, control_ids[index], (stamp - control_times[index]) / MIN))
    pairs = pd.DataFrame.from_records(result, columns=PAIR_COLUMNS)
    # Исходы присоединяются после фиксации пар. Неисполнение остаётся нулём, неизвестный путь остаётся NaN.
    outcomes = data.events[[*EVENT, f'{scenario}_possible_fill_usdt',
                            f'{scenario}_net_long_bps', f'{scenario}_net_short_bps']]
    for side, index in [('entry', 'event_id'), ('control', 'control_id')]:
        priced = pairs[['fold', index]].rename(columns={index: 'event_id'}).merge(
            outcomes, on=EVENT, how='left', validate='many_to_one')
        pairs[f'{side}_notional_usdt'] = priced[f'{scenario}_possible_fill_usdt']
        weight = priced[f'{scenario}_possible_fill_usdt'] / data.manifest[SCENARIOS[scenario]]['max_notional']
        for direction in ('long', 'short'):
            pairs[f'{side}_{direction}_bps'] = weight * priced[f'{scenario}_net_{direction}_bps']
    pairs.attrs['attempts'] = len(attempts)
    return pairs


def main():
    """Запускает команду с аргументами терминала."""
    parser = argparse.ArgumentParser(description='Сверка журналов эксперимента на чистую выплату.')
    parser.add_argument('directory', type=Path, help='Каталог с журналами payoff-study')
    args = parser.parse_args()
    try:
        result = verify(read_ledger(args.directory))
    except (OSError, KeyError, ValueError) as err:
        parser.exit(1, f'{err}\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
