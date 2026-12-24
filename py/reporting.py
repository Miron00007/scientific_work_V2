"""Таблицы исследования, контрольные метрики и сохранение результатов."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import train as t
from presentation import net, show, table


REFERENCE_STRATEGIES = ('always_long', 'always_short', 'random_sign')


# -------------------------------
# 1. Метрики и таблицы
# -------------------------------
def metric(value, fmt):
    """Форматирует числовой показатель."""
    return format(value, fmt) if value is not None and np.isfinite(value) else '—'


def validation_report(rows, horizons, emit=show):
    """Строит сводку подбора по окнам."""
    def available_mean(values):
        finite = [v for v in values if v is not None and np.isfinite(v)]
        return np.mean(finite) if finite else None

    ranked = sorted(rows, key=t.selection_key, reverse=True)
    performance, diagnostics, by_horizon = [], [], []
    for row in ranked:
        results = row['econ']
        last = results[-1]
        by_horizon.append([row['name'], *(net(result) for result in results)])
        refs = [np.mean([result[key] if result['trades'] else 0. for result in results])
                for key in REFERENCE_STRATEGIES]
        performance.append([
            row['name'],
            metric(1000 * t.mean_daily_pnl(row), '+.2f'),
            metric(row['score'], '+.3%'),
            *(metric(value, '+.3%') for value in refs),
            f"{sum(result['trades'] > 0 for result in results)}/{len(results)}",
        ])
        diagnostics.append([
            row['name'],
            metric(row.get('params'), ',d'),
            metric(available_mean(row['ic']), '+.3f'),
            metric(available_mean(row['auc']), '.3f'),
            last['trades'],
            metric(last['hit'], '.1%'),
            metric(last['sharpe'], '+.2f'),
        ])
    emit('## Валидация · лучшие настройки каждой архитектуры\n\n'
         'Чистая доходность на исполненную сделку. Прочерк — сделок нет или оценка недоступна.\n\n' +
         table(['Модель', *(f'{h} мин' for h in horizons)], by_horizon) + '\n\n' +
         'Отбор по USD/день при $1 000 на вход. Для каждого горизонта делим net PnL на длительность '
         'окна в сутках, включая простой. Затем усредняем четыре отдельные стратегии. '
         'Score — среднее чистой доходности сделки по горизонтам. Горизонт без входов даёт вклад 0. '
         'Настройки с исполненными сделками ранжируются первыми. Ориентир без сделок — $0/день. '
         'Контрольные стратегии используют входы каждой модели.\n\n' +
         table(['Модель', 'USD/день', 'Score', 'Лонг', 'Шорт', 'Случ. знак', 'Горизонты со сделками'], performance) +
         f'\n\nIC и AUC усреднены по доступным горизонтам. Сделки, Hit и Sharpe ниже относятся к {horizons[-1]} мин. '
         'Прочерк означает, что оценка недоступна.\n\n' +
         table(['Модель', 'Параметры', 'IC', 'AUC', 'Сделки', 'Hit', 'Sharpe'], diagnostics))


def test_report(fold, result, horizons, split="Тест", emit=show):
    """Строит сводку проверки по горизонтам."""
    money, diagnostics = [], []
    for horizon, ic, auc, touches, stats in zip(
        horizons, result['ic'], result['auc'], result['auc_events'], result['econ'],
    ):
        money.append([
            horizon,
            stats['trades'],
            stats.get('entry_days', '—'),
            stats.get('symbols', '—'),
            metric(stats['per_trade'], '+.3%'),
            *(metric(stats[key], '+.3%') for key in REFERENCE_STRATEGIES),
            metric(1000 * stats['pnl'], '+,.2f'),
        ])
        diagnostics.append([
            horizon,
            metric(ic, '+.3f'),
            metric(auc, '.3f'),
            touches,
            f"{stats.get('threshold_passed', '—')}/{stats.get('signal_candidates', '—')}",
            metric(stats['longs'], '.1%'),
            metric(stats['hit'], '.1%'),
            metric(stats['sharpe'], '+.2f'),
            stats['no_fill'],
            stats['funding_proxy'],
        ])
    first = result['econ'][0]
    days = first['days']
    period = (f"{days:g} суток, {first['calendar_dates']} дат UTC" if 'calendar_dates' in first
              else f'{days} календарных дат UTC')
    blocks = [f"## {split} · фолд {fold}",
              f"**Score {result['score']:+.3%}** · {result['events']:,} событий · {period}.",
              'Каждая строка — отдельный горизонт. Net — среднее на исполненную сделку после издержек. '
              'Лонг, шорт и ожидание случайного знака используют те же входы. '
              'USD — сумма при $1 000 на вход без реинвестирования.',
              table(['Мин', 'Сделки', 'Даты входа', 'Монеты', 'Net', 'Лонг', 'Шорт', 'Случ. знак', 'USD модели'], money)]
    blocks.append(f"По критерию отбора · {1000 * t.mean_daily_pnl(result):+.2f} USD/день "
                  "при $1 000 на вход, среднее четырёх самостоятельных стратегий.")
    control = result.get('direction_control')
    if control:
        sides = ' / '.join(control['sides'])
        blocks.append(f'Сторона большинства на валидации в порядке горизонтов — {sides}.')
        if control['score'] is not None:
            blocks.append(f"**Контроль {control['score']:+.3%} · "
                          f"добавка модели {100 * (result['score'] - control['score']):+.3f} п.п.**")
        if control.get('daily_pnl') is not None:
            blocks.append(f"Тот же контроль · {1000*control['daily_pnl']:+.2f} USD/день.")
    blocks.extend([table(['Мин', 'IC', 'AUC', 'Касания', 'Сигналы > порога', 'Лонги', 'Hit', 'Sharpe',
                          'Без исполнения', 'Фандинг по сценарию'], diagnostics),
                   'IC — ранговая корреляция ' + ('по исполнимым однозначным событиям до порога. '
                    if 'ic_events' in result else 'по всем событиям. ') + 'AUC — различение верхнего и нижнего '
                   'касаний. Hit — доля прибыльных сделок. Sharpe рассчитан по дневным результатам. '
                   'Последние два столбца показывают неисполненные попытки и сделки со сценарным фандингом. '
                   'Спред и проскальзывание вместе — 6 б.п. за оборот.'])
    if 'sharpe_days' in first:
        blocks.append(f"Для годового Sharpe использованы только полные сутки UTC ({first['sharpe_days']}). "
                      "Доход за сутки учитывает весь период, включая неполные даты.")
    emit('\n\n'.join(blocks))


def direction_control(validation, test):
    """Берёт сторону большинства на валидации для каждого горизонта."""
    sides, returns = [], []
    for val, observed in zip(validation['econ'], test['econ']):
        if not val['trades']:
            sides.append('—')
            returns.append(np.nan if observed['trades'] else 0.)
            continue
        is_long = val['longs'] >= .5
        sides.append('long' if is_long else 'short')
        ref = observed['always_long' if is_long else 'always_short']
        returns.append(ref if observed['trades'] else 0.)
    score = float(np.mean(returns))
    daily = np.mean([ref * e['trades'] / e['days'] for ref, e in zip(returns, test['econ'])])
    return dict(sides=sides, score=score if np.isfinite(score) else None,
                daily_pnl=float(daily) if np.isfinite(daily) else None)


# -------------------------------
# 2. Сохранение JSON
# -------------------------------
def save_report(path, data):
    # Недоступная метрика в JSON обозначается null.
    """Сохраняет метрики запуска."""
    def clean(x):
        """Приводит значения к формату сериализации."""
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items() if k not in ('equity', 'rows')}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, np.generic):
            return clean(x.item())
        if isinstance(x, float) and not np.isfinite(x):
            return None
        return x
    with TemporaryDirectory(prefix='report-', dir=path.parent) as temp:
        draft = Path(temp) / path.name
        draft.write_text(json.dumps(clean(data), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
        draft.replace(path)
