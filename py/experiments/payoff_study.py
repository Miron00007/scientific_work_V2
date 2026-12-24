"""Хронологическое сравнение на фиксированном двухчасовом горизонте."""
import argparse
from dataclasses import asdict, dataclass, fields, replace
from hashlib import blake2b, file_digest, sha256
import json
from pathlib import Path
import re

import h5py
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import datasets as ds
from execution import DAY, MIN, ExecutionSpec, TradePaths, entry_ms, trade_paths
from experiments.payoff import PortfolioSpec, action, first_events, paired_block_interval, replay
from experiments.protocol import CALENDAR, Calendar, UsedWindow, protected_start, utc
from workflow import evaluation_inputs
from paths import ACTIVE_DATASET, STUDIES_DIR
from prospective.cli import staging


FOLDS = (0, 1, 2)
TOP_N = 15
HORIZON = 120
FAST_STEP = 5 * MIN
FEATURES = ('ret_1h', 'ret_6h', 'ret_24h', 'sigma', 'atr_rel', 'to_24h_log',
            'btc_ret_24h', 'hype_ret', 'log_hype_to', 'episode_age_hours')
SEED = 228
LOGREG_C = 3.
THRESHOLD = .15
RIDGE_ALPHA = 10.
BOOSTING = dict(max_iter=80, max_leaf_nodes=7, min_samples_leaf=100,
                l2_regularization=2., early_stopping=False, random_state=SEED)
RANDOM_ENTRY_RATE = .25
BASE = ExecutionSpec(HORIZON)
STRESS = replace(BASE, extra_minutes=1, spread=2 * BASE.spread)
PORTFOLIO = PortfolioSpec()


@dataclass(frozen=True)
class Window:
    """Задаёт границу обучения и интервал оценки в UTC."""
    fold: int
    fit_end: int
    begin: int
    end: int


def development_windows(source):
    """Выделяет полные сутки в трёх окнах подбора."""
    windows = []
    for row in ds.load_splits(source):
        fold = int(row['fold'])
        if fold not in FOLDS:
            continue
        fit_end, first, last = map(int, (row['tr_end'], row['te_beg'], row['te_end']))
        begin, end = (first + DAY - 1) // DAY * DAY, last // DAY * DAY
        if not 0 < fit_end < begin < end:
            raise ValueError(f'Некорректное окно подбора · фолд {fold}')
        windows.append(Window(fold, fit_end, begin, end))
    if (tuple(w.fold for w in windows) != FOLDS
            or any(left.end > right.begin for left, right in zip(windows, windows[1:]))):
        raise ValueError('Нужны три хронологических непересекающихся окна разработки.')
    return windows


def walk_forward_windows(history_begin, research_end):
    """Расширяющееся обучение и полные 28-суточные окна до защитной границы."""
    initial_days, block_days = 270, 28
    start = ((history_begin + DAY - 1) // DAY + initial_days) * DAY
    block = block_days * DAY
    last = research_end // DAY * DAY
    windows = [Window(i, begin, begin, begin + block)
               for i, begin in enumerate(range(start, last - block + 1, block))]
    if not windows:
        raise ValueError('Мало истории до защитной границы для последовательных окон.')
    return windows


def gather(source, windows):
    """Готовит общие события и минутные ряды для обучения, контролей и стресс-проверки."""
    ranks = ds.load_universe(source, TOP_N)
    frames, base, stress = [], [], []
    with h5py.File(source, 'r') as cache:
        ds.check_schema(cache)
        first_btc = int(cache['BTC/5min/timestamp'][0]) + DAY
        for symbol in ds.load_symbols(source):
            if symbol == 'BTC':
                continue
            fast = cache[symbol]['5min']
            close = fast['timestamp'][:] + FAST_STEP
            available = np.isin(close // DAY, ranks['day'][ranks['sym'] == symbol])
            eligible = (fast['eligible'][:] > 0) & available
            candidates = (fast['event_causal'][:] > 0) & eligible
            first = first_events(eligible, candidates)
            ends = entry_ms(close + STRESS.feed_delay_ms, STRESS) + HORIZON * MIN
            used = ends <= max(window.fit_end for window in windows)
            for window in windows:
                used |= (close >= window.begin) & (ends <= window.end)
            ids = np.flatnonzero(candidates & used & (close >= first_btc) & (np.arange(len(close)) >= 47))
            if not len(ids):
                continue
            age = np.arange(len(close)) - np.maximum.accumulate(
                np.where(eligible, -1, np.arange(len(close)))) - 1
            values = {key: fast[key][:][ids] for key in FEATURES
                      if key not in ('log_hype_to', 'episode_age_hours')}
            values.update(log_hype_to=np.log1p(fast['hype_to'][:][ids]),
                          episode_age_hours=age[ids] / 12.)
            frame = pd.DataFrame(dict(symbol=symbol, close_ms=close[ids], first=first[ids], **values))
            # События с пропусками в контексте BTC остаются видны в журнале.
            frame['features_ready'] = np.isfinite(frame[list(FEATURES)].to_numpy()).all(axis=1)
            minute = cache[symbol]['1min']
            time = minute['timestamp'][:]
            stop = int(np.searchsorted(time, ends[ids[-1]]))
            data = [time[:stop], *(minute[key][:stop] for key in ('open', 'high', 'low', 'close', 'turnover'))]
            base.append(trade_paths(*data, close[ids], BASE))
            stress.append(trade_paths(*data, close[ids], STRESS))
            frames.append(frame)
    if not frames:
        raise ValueError('Нет событий в окнах разработки.')

    def combine(items):
        """Объединяет траектории инструментов в порядке событий."""
        return TradePaths(*(np.concatenate([getattr(item, column.name) for item in items])
                            for column in fields(TradePaths)))

    events = pd.concat(frames, ignore_index=True)
    return events, {'base': combine(base), 'stress': combine(stress)}


def fit_models(features, paths, known):
    """Обучает классификатор касаний и регрессоры выплат."""
    y = (paths.net[known] * paths.notional[known, None] / BASE.max_notional) * 10000.
    x = features[known]
    label = paths.direction[known]
    if len(x) < 100 or np.unique(label).size < 2:
        raise ValueError('Для табличных моделей мало размеченных событий.')
    barrier = make_pipeline(StandardScaler(), LogisticRegression(C=LOGREG_C, max_iter=500))
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
    boosting = [HistGradientBoostingRegressor(**BOOSTING).fit(x, side) for side in y.T]
    return barrier.fit(x, label), ridge.fit(x, y), boosting


def predictions(models, features, ready):
    """Получает оценки сторон для событий с готовыми входами."""
    barrier, ridge, boosting = models
    s = np.zeros(len(features))
    rid = np.full((len(features), 2), np.nan)
    boosted = rid.copy()
    if ready.any():
        x = features[ready]
        prob = barrier.predict_proba(x)
        s[ready] = prob @ barrier.classes_
        rid[ready] = ridge.predict(x)
        boosted[ready] = np.column_stack([model.predict(x) for model in boosting])
    return s, rid, boosted


def policies(events, models, features):
    """Формирует решения моделей и контрольных правил."""
    N = len(events)
    sign = np.sign(events['hype_ret'].to_numpy()).astype(int)
    valid = events['features_ready'].to_numpy()
    first = events['first'].to_numpy()
    ones = np.ones(N)
    uniform = np.fromiter((int.from_bytes(blake2b(f'{SEED}:{sym}:{ts}'.encode(), digest_size=8).digest(),
                                         'big') / 2**64
                           for sym, ts in zip(events['symbol'], events['close_ms'])), dtype=float, count=N)
    yield 'flat', np.zeros(N, dtype=int), ones, None
    yield 'long_all', np.ones(N, dtype=int), ones, None
    yield 'long_first', first.astype(int), ones, None
    yield 'short_first', -first.astype(int), ones, None
    yield 'momentum_first', first * sign, ones, None
    yield 'reversal_first', first * -sign, ones, None
    yield 'random_sign_first', first * np.where(uniform < .5, 1, -1), ones, None
    yield 'random_subset_long', (uniform < RANDOM_ENTRY_RATE).astype(int), ones, None
    score, ridge, boosting = predictions(models, features, valid)
    direction = np.where(np.abs(score) > THRESHOLD, np.sign(score), 0).astype(int)
    yield 'logreg', direction, np.abs(score), None
    for model, expected in (('ridge', ridge), ('boosting', boosting)):
        safe = np.where(valid[:, None], expected, 0)
        side = action(safe[:, 0], safe[:, 1])
        magnitude = safe.max(axis=1)
        yield model, side, magnitude, expected
        yield f'{model}_first', side * first, magnitude, expected


def ledger_frame(events, paths):
    """Связывает события с исходами двух сценариев."""
    records = events.copy()
    for scenario, result in paths.items():
        records[f'{scenario}_entry_ms'] = result.entry
        records[f'{scenario}_exit_ms'] = result.exit
        records[f'{scenario}_outcome'] = result.reason
        records[f'{scenario}_requested_usdt'] = result.requested
        records[f'{scenario}_possible_fill_usdt'] = result.notional
        for column, side in enumerate(('long', 'short')):
            records[f'{scenario}_net_{side}_bps'] = 10000. * result.net[:, column]
    return records


def metrics(trades, status, daily, same_long):
    """Считает доход, издержки и просадку портфеля."""
    equity = PORTFOLIO.starting_capital + np.r_[0., daily.cumsum()]
    peaks = np.maximum.accumulate(equity)
    return dict(days=len(daily), fills=len(trades), partial=int((status == 'partial').sum()),
                missing=int((status == 'missing_path').sum()), no_fill=int((status == 'no_fill').sum()),
                net_usdt=float(daily.sum()), bps_per_day=float(daily.mean() / PORTFOLIO.starting_capital * 10000.),
                gross_usdt=float(trades['gross_usdt'].sum()), fee_usdt=float(trades['fee_usdt'].sum()),
                spread_impact_usdt=float(trades['spread_impact_usdt'].sum()),
                funding_usdt=float(trades['funding_usdt'].sum()),
                turnover_usdt=float(trades['turnover_usdt'].sum()),
                same_entries_long_usdt=same_long, worst_day_usdt=float(daily.min()),
                drawdown_pct=float(((peaks - equity) / peaks).max() * 100.))


def run_fold(window, all_events, all_paths, *, omit_symbol=None):
    """Обучает и проверяет правила на одном календарном окне."""
    close_ms = all_events['close_ms'].to_numpy()
    base, stress = all_paths['base'], all_paths['stress']
    features = all_events[list(FEATURES)].to_numpy()
    ready = all_events['features_ready'].to_numpy()
    label_limit = stress.entry + BASE.horizon * MIN
    known = ready & (label_limit <= window.fit_end) & np.isfinite(base.net).all(axis=1)
    choose = (close_ms >= window.begin) & (label_limit <= window.end)
    if omit_symbol is not None:
        # Обучение и рейтинг сохраняются. Повторно распределяются сделки и лимиты.
        choose &= all_events['symbol'].to_numpy() != omit_symbol
    if not choose.any():
        raise ValueError(f'Пустое окно оценки · {window.fold}')
    models = fit_models(features, base, known)
    events = all_events.loc[choose].reset_index(names='event_id')
    events.insert(0, 'fold', window.fold)
    prices = {scenario: result.select(choose) for scenario, result in all_paths.items()}
    scans, fills, equity, results = [], [], [], []
    for name, direction, priority, expected in policies(events, models, features[choose]):
        for scenario, spec in (('base', BASE), ('stress', STRESS)):
            paths = prices[scenario]
            replayed = replay(events['close_ms'].to_numpy(), events['symbol'].to_numpy(),
                              direction, priority, paths, window.begin, window.end, spec, PORTFOLIO)
            decisions = events[['fold', 'event_id']].assign(policy=name, scenario=scenario,
                                                           direction=direction, priority=priority,
                                                           status=replayed.status)
            if expected is not None:
                decisions = decisions.assign(expected_long_bps=expected[:, 0], expected_short_bps=expected[:, 1])
            scans.append(decisions)
            traded = replayed.trades
            loc = traded['event'].to_numpy(dtype=int)
            same_long = float(np.sum(paths.net[loc, 0] * paths.notional[loc]))
            result = metrics(traded, replayed.status, replayed.daily, same_long)
            if not np.isclose(result['net_usdt'], traded['net_usdt'].sum(), atol=1e-8, rtol=0.):
                raise ArithmeticError('Дневная кривая не сходится с журналом сделок.')
            if len(traded):
                fills.append(traded.drop(columns='event').assign(fold=window.fold, policy=name, scenario=scenario,
                                                                 event_id=events['event_id'].to_numpy()[loc]))
            equity.append(pd.DataFrame(dict(fold=window.fold, scenario=scenario, policy=name,
                                           day_ms=np.arange(window.begin, window.end, DAY),
                                           net_usdt=replayed.daily)))
            results.append(dict(fold=window.fold, scenario=scenario, policy=name, **result))
    print(f'Фолд {window.fold} · train {known.sum():,} · оценка {choose.sum():,} · {utc(window.begin)}',
          flush=True)
    return ledger_frame(events, prices), scans, fills, equity, results


def concentration(daily, trades):
    """Оценивает вклад инструментов и разницу с постоянным лонгом."""
    diagnostics = {}
    for name in ('base', 'stress'):
        paired = daily.loc[daily['scenario'] == name].pivot(index=['fold', 'day_ms'],
                                                          columns='policy', values='net_usdt').sort_index()
        scale = 10000. / PORTFOLIO.starting_capital
        delta = (paired['boosting'] - paired['long_all']) * scale
        intervals = {days: paired_block_interval([f.to_numpy() for _, f in delta.groupby(level='fold')], days)
                     for days in (3, 7)}
        by_coin = trades.loc[(trades['policy'] == 'boosting') & (trades['scenario'] == name)].groupby('symbol')
        contribution = by_coin['net_usdt'].sum().sort_values(ascending=False)
        total = float(paired['boosting'].sum())
        best_coin = str(contribution.index[0]) if len(contribution) else None
        best_value = float(contribution.iloc[0]) if len(contribution) else 0.
        diagnostics[name] = dict(delta_vs_long_all=intervals, best_coin=best_coin,
                                 best_coin_usdt=best_value, best_day_usdt=float(paired['boosting'].max()),
                                 net_without_best_coin_usdt=total - best_value)
    return diagnostics


def render_report(rows, diagnostics, mode, omit_symbol=None):
    """Собирает сводку по сценариям исполнения."""
    frame = pd.DataFrame(rows)
    short = mode == 'folds_0_2'
    calendar = ('Фолды 0–2.' if short else
                'Расширяющееся обучение после первых 270 суток. Дальше идут последовательные полные окна по 28 суток.')
    lines = ['# Чистая выплата на горизонте 120 минут', '',
             f'Историческая разработка. {calendar} У каждой политики свой счёт с одинаковыми лимитами и стартовым капиталом.',
             'Чистая доходность выражена в базисных пунктах стартового капитала за сутки UTC.', '',
             ('| Политика | Сделок, базовый | Окно 0 | Окно 1 | Окно 2 | Среднее, базовый | Среднее, стресс |'
              if short else '| Политика | Сделок, базовый | Окон в плюсе, базовый | Худшее окно | Лучшее окно | Среднее, базовый | Среднее, стресс |'),
             '|---|---:|---:|---:|---:|---:|---:|']
    for name, group in frame.groupby('policy', sort=False):
        base, stress = (group[group['scenario'] == tag].sort_values('fold') for tag in ('base', 'stress'))
        nums = base['bps_per_day']
        detail = (' | '.join(f'{v:+.2f}' for v in nums) if short else
                  f'{(nums > 0).sum()}/{len(nums)} | {nums.min():+.2f} | {nums.max():+.2f}')
        mean = lambda part: part['net_usdt'].sum() * 10000. / (part['days'].sum() * PORTFOLIO.starting_capital)
        lines.append(f"| {name} | {base['fills'].sum()} | {detail} | {mean(base):+.2f} | {mean(stress):+.2f} |")
    lines.extend(['', 'В стрессе вход позже на минуту, а сценарный спред удвоен. Минутный оборот ограничивает размер исполнения.',
                  'Базовая LogReg оценивает класс касания. Ridge и бустинг оценивают чистую выплату long и short.',
                  'Политики с first ограничены первым сигналом в непрерывном эпизоде. Файлы CSV содержат исходы, решения, '
                  'сделки и ежедневную переоценку. Данные по стакану и ставкам funding заменены сценариями.', ''])
    lines.extend(['## Устойчивость бустинга', '',
                  '| Сценарий | Прибавка к постоянному лонгу, б.п./сутки | Парный 95% интервал, блок 7 дней | Лучший тикер | Его вклад, USDT |',
                  '|---|---:|---|---|---:|'])
    for name, result in diagnostics.items():
        low, mean, high = result['delta_vs_long_all'][7]
        lines.append(f"| {'Базовый' if name == 'base' else 'Стресс'} | {mean:+.2f} | "
                     f"{low:+.2f} … {high:+.2f} | {result['best_coin'] or '—'} | {result['best_coin_usdt']:+.2f} |")
    lines.extend(['', 'Интервал описывает разброс в исторических окнах разработки. '
                  'Вклад тикера рассчитан по фактическим сделкам этой симуляции. Исключение тикера с повторным отбором '
                  'могло бы изменить распределение дневных лимитов.', ''])
    if omit_symbol is not None:
        lines.extend([f'При оценке портфеля исключён тикер {omit_symbol}. Обучение и дневной рейтинг '
                      'сохранены для сравнения чувствительности. Все сделки и лимиты рассчитаны заново.', ''])
    return '\n'.join(lines)


def run(source, output, *, walk_forward=False, omit_symbol=None):
    """Запускает сравнение и публикует проверенные журналы."""
    if output.exists():
        raise FileExistsError(f'Имя исследования уже использовано · {output}')
    inputs = evaluation_inputs(source)
    train_begin, _ = ds.bar_bounds(source, ds.load_symbols(source), '5min')
    if walk_forward:
        cutoff, _ = protected_start(source)
        windows = walk_forward_windows(int(train_begin), cutoff)
    else:
        windows = development_windows(source)
    mode = 'walk_forward' if walk_forward else 'folds_0_2'
    metadata = dict(**inputs, type='development', horizon=HORIZON, calendar=mode, omitted_at_replay=omit_symbol)
    uses = [UsedWindow(int(train_begin), windows[-1].fit_end, 'training', str(output), metadata)]
    uses.extend(UsedWindow(w.begin, w.end, 'development', str(output), metadata) for w in windows)
    Calendar(CALENDAR).observe(uses, enforce_pending=True)
    paths = [source, *(source.parent / name for name in inputs['funding_files'])]

    def version(path):
        """Возвращает размер и время изменения источника."""
        stat = path.stat()
        return stat.st_size, stat.st_mtime_ns

    versions = {path: version(path) for path in paths}
    with source.open('rb') as stream:
        snapshot_sha256 = file_digest(stream, 'sha256').hexdigest()
    output.parent.mkdir(exist_ok=True, parents=True)
    files = ('manifest.json', 'events.csv.gz', 'decisions.csv.gz', 'trades.csv.gz', 'daily.csv.gz',
             'summary.json', 'diagnostics.json', 'report.md')
    with staging(output.parent, 'payoff', files) as draft:
        relative_code = (Path(__file__), Path(__file__).with_name('payoff.py'),
                         Path(__file__).parents[1] / 'execution.py', Path(ds.__file__))
        manifest = dict(**metadata, source=str(source), snapshot_sha256=snapshot_sha256,
                         windows=[asdict(w) for w in windows], seed=SEED,
                         columns=FEATURES, code={p.name: sha256(p.read_bytes()).hexdigest() for p in relative_code},
                         portfolio=asdict(PORTFOLIO), baseline=asdict(BASE), stress=asdict(STRESS),
                         models=dict(logreg_c=LOGREG_C, logreg_threshold=THRESHOLD, ridge_alpha=RIDGE_ALPHA,
                                     boosting=BOOSTING, net_hurdle_bps=0.),
                         market='fixed_symbol_list', funding='adverse_time_proportional',
                         random_entry_rate=RANDOM_ENTRY_RATE)
        write_json(draft / 'manifest.json', manifest)
        print(f'Панель 120 мин · {inputs["dataset_id"][:12]} · {source}', flush=True)
        events, scenarios = gather(source, windows)
        if omit_symbol is not None and omit_symbol not in set(events['symbol']):
            raise ValueError(f'В выбранной панели нет тикера {omit_symbol}.')
        trials = [run_fold(window, events, scenarios, omit_symbol=omit_symbol) for window in windows]
        traded = [row for t in trials for row in t[2]]
        ledger = pd.concat(traded, ignore_index=True) if traded else pd.DataFrame(
            columns=['policy', 'scenario', 'symbol', 'net_usdt'])
        daily = pd.concat([row for t in trials for row in t[3]], ignore_index=True)
        for name, table in (('events', pd.concat([t[0] for t in trials], ignore_index=True)),
                            ('decisions', pd.concat([row for t in trials for row in t[1]], ignore_index=True)),
                            ('trades', ledger), ('daily', daily)):
            table.to_csv(draft / f'{name}.csv.gz', index=False)
        results = [row for trial in trials for row in trial[4]]
        diagnostics = concentration(daily, ledger)
        write_json(draft / 'summary.json', results)
        write_json(draft / 'diagnostics.json', diagnostics)
        (draft / 'report.md').write_text(render_report(results, diagnostics, mode, omit_symbol), encoding='utf8')
        if evaluation_inputs(source) != inputs or any(version(p) != v for p, v in versions.items()):
            raise ValueError('Снимок изменился во время эксперимента.')
        draft.rename(output)
    print(f'Отчёт · {output / "report.md"}', flush=True)
    return output


def write_json(path, data):
    """Записывает JSON без неопределённых чисел."""
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')


def main():
    """Запускает команду с аргументами терминала."""
    parser = argparse.ArgumentParser(description='Сравнение простых правил и прогнозов чистой выплаты на 120 мин.')
    parser.add_argument('--dataset', type=Path, default=ACTIVE_DATASET)
    parser.add_argument('--name', required=True)
    parser.add_argument('--walk-forward', action='store_true',
                        help='Последовательные 28-суточные окна до зарезервированного периода')
    parser.add_argument('--omit-symbol', help='Исключить тикер из исполнения при тех же обучении и рейтинге')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', args.name):
        parser.error('Имя серии должно содержать латиницу, цифры, дефис или подчёркивание.')
    try:
        run(args.dataset.resolve(), STUDIES_DIR / args.name, walk_forward=args.walk_forward,
            omit_symbol=args.omit_symbol.strip().upper() if args.omit_symbol else None)
    except (OSError, ValueError) as err:
        parser.exit(1, f'{err}\n')


if __name__ == '__main__':
    main()
