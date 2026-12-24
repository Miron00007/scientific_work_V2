"""Сравнение исторических окон без повторного обучения и чтения финального теста."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

from datasets import SCHEMA_VERSION
from paths import RESEARCH_DIR
from presentation import show, table
from features import REQUIRED_PRICE_CYCLES


def daily(result):
    """Усредняет дневной результат отдельных горизонтов."""
    return 1000 * mean(e['pnl'] / e['days'] for e in result['econ'])


def diagnostics(folds):
    """Проверяет активность и устойчивость результатов по окнам."""
    values = list(map(daily, folds))
    counts = [sum(e['trades'] for e in r['econ']) for r in folds]
    def fixed_side(key):
        """Вычисляет доход фиксированной стороны на тех же входах."""
        return 1000 * mean(e[key] * e['trades'] / e['days'] if e['trades'] else 0.
                           for r in folds for e in r['econ'])

    controls = [r['direction_control']['daily_pnl'] for r in folds]
    delta = None if None in controls else mean(values) - 1000 * mean(controls)
    reasons = []
    if mean(values) <= 0:
        reasons.append('среднее ≤ 0')
    if median(values) <= 0:
        reasons.append('медиана ≤ 0')
    if delta is None or delta <= 1e-9:
        reasons.append('нет контроля' if delta is None else 'Δ ≤ 0')
    if min(counts) < 2:
        reasons.append('окно с 0–1 сделкой')
    return dict(daily_usd=values, mean_usd=mean(values), median_usd=median(values),
                long_usd=fixed_side('always_long'), short_usd=fixed_side('always_short'),
                validation_usd=[daily(r['validation']) for r in folds],
                trades_by_fold=counts, control_delta_usd=delta, warnings=reasons)


def rank_key(row):
    """Задаёт порядок сравнения настроек."""
    return (not row['warnings'], any(row['trades_by_fold']), row['median_usd'], row['mean_usd'])


def comparison_table(rows, folds):
    """Собирает таблицу результатов по окнам."""
    def fmt(value):
        """Форматирует значение для ячейки отчёта."""
        return '—' if value is None else f'{value:+.2f}'

    return table(['Модель', '№', 'Val ср.', *[f'Окно {f}' for f in folds], 'Среднее',
                  'Медиана', 'Long', 'Short', 'Δ к контролю', 'Сделки по окнам', 'Замечания'],
                 [[r['name'], r['trial'], fmt(mean(r['validation_usd'])),
                   *map(fmt, r['daily_usd']), fmt(r['mean_usd']), fmt(r['median_usd']),
                   fmt(r['long_usd']), fmt(r['short_usd']),
                   fmt(r['control_delta_usd']), ' / '.join(map(str, r['trades_by_fold'])),
                   ', '.join(r['warnings']) or '—'] for r in rows])


def read_batch(root, since=''):
    """Последняя последовательность совместимых завершённых запусков, по одному на модель."""
    reference = None
    names, rows, sources = set(), [], []
    for path in sorted(root.glob('*/summary.json'), reverse=True):
        directory = path.parent
        if directory.name < since:
            break
        raw = (directory / 'settings.json').read_bytes()
        settings = json.loads(raw)
        if (settings.get('dataset_schema') != SCHEMA_VERSION
                or settings.get('required_price_cycles') != list(REQUIRED_PRICE_CYCLES)):
            continue
        name = settings['model']
        signature = {k: v for k, v in settings.items() if k not in ('model', 'grid', 'dataset')}
        if reference is not None and (signature != reference or name in names):
            if since:
                raise ValueError(f'{directory.name}: повтор модели или разные условия сравнения.')
            break
        reference = signature
        summary = json.loads(path.read_bytes())
        folds = [s['fold'] for s in settings['splits']]
        if (summary['settings_id'] != sha256(raw).hexdigest() or summary['model'] != name
                or summary['folds'] != folds or summary['horizons'] != settings['horizons']
                or folds != [0, 1, 2] or not settings['grid']):
            raise ValueError(f'{directory.name}: сводка не соответствует настройкам.')
        names.add(name)
        sources.append(directory.name)
        for i, config in enumerate(settings['grid'], 1):
            results = []
            for f in folds:
                file = directory / f'fold{f}-config{i}.json'
                result = json.loads(file.read_bytes())
                if (result['name'] != name or result['fold'] != f or result['config'] != config
                        or result['horizons'] != settings['horizons']
                        or any(len(r['econ']) != len(settings['horizons'])
                               for r in (result, result['validation']))):
                    raise ValueError(f'{file}: результат не соответствует настройкам.')
                results.append(result)
            rows.append(dict(name=name, trial=i, results=results, **diagnostics(results)))
    if not rows:
        raise ValueError('Нет завершённых исследований для сравнения.')
    return reference, sorted(rows, key=rank_key, reverse=True), sources


def render(settings, rows, sources):
    """Формирует представление результатов."""
    folds = [s['fold'] for s in settings['splits']]
    results = [r for row in rows for r in row['results']]
    horizons = []
    for h, group in zip(settings['horizons'], zip(*(r['econ'] for r in results))):
        count = sum(e['trades'] for e in group)
        def pooled(key):
            """Взвешивает метрику по количеству сделок."""
            total = sum(e[key] * e['trades'] for e in group if e['trades'])
            return f'{total / count:+.3%}' if count else '—'
        horizons.append([h, count, sum(e['funding_proxy'] for e in group),
                         sum(e['pnl'] > 0 for e in group), sum(e['trades'] > 0 for e in group),
                         *map(pooled, ('per_trade', 'always_long', 'always_short', 'random_sign'))])
    return '\n\n'.join([
        '# Сравнение моделей на окнах подбора',
        f"Снимок `{settings['dataset_id']}`. Моделей {len(sources)}, настроек {len(rows)}, "
        f"проверок {len(results)}. Без замечаний {sum(not r['warnings'] for r in rows)}. "
        'Финальный тест в сравнении не участвует.',
        'USD в день при $1 000 на вход, среднее по самостоятельным горизонтам. '
        'Long и Short держат одну сторону на тех же входах. '
        'Δ — среднее превышение над стороной большинства на внутренней валидации '
        'на тех же входах. Пропуск контроля хотя бы в одном окне даёт прочерк. '
        'Отсутствие замечаний не доказывает прибыльность.',
        comparison_table(rows, folds),
        '## Горизонты по всем настройкам',
        'Net и контроли взвешены по числу сделок. Одна сделка может повторяться у разных моделей. '
        'Столбцы «В плюсе» и «Активны» считают пары настройка–окно.',
        table(['Мин', 'Сделки', 'Сценарный фандинг', 'В плюсе', 'Активны', 'Net', 'Long',
               'Short', 'Случайная сторона'], horizons),
        '## Исходные запуски', '\n'.join(f'- `{s}`' for s in reversed(sources))])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--since', default='', help='Начало серии UTC, например 20261205T051551')
    parser.add_argument('--output', type=Path, help='Сохранить копию таблиц в новый файл')
    args = parser.parse_args()
    try:
        report = render(*read_batch(RESEARCH_DIR, args.since))
        if args.output:
            with args.output.open('x', encoding='utf8') as stream:
                stream.write(report + '\n')
        show(report)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f'{exc}\n')
