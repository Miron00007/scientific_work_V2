"""Автономный HTML для просмотра подбора и поздней проверки без сервера."""
import json
from pathlib import Path
from statistics import median


def effects(rows):
    """Сравнивает изменение параметра или набора регуляризации при прочих равных."""
    result = []
    axes = dict(bars=48, group='context', size=24, rolling=0, seed=228, lr=.001, regularized=False)
    for axis, ref in axes.items():
        keys = ['family', 'threshold', *(a for a in axes if a != axis)]
        pairs = {}
        for r in rows:
            if axis in r:
                key = tuple(r.get(k, axes.get(k)) for k in keys)
                pairs.setdefault(key, {})[r[axis]] = r['total']
        values = sorted({v for group in pairs.values() for v in group if v != ref})
        for v in values:
            matched = [(g[v], g[ref]) for g in pairs.values() if v in g and ref in g]
            changes = [a['daily'] - b['daily'] for a, b in matched]
            if not changes:
                continue
            errors = [a['mae'] - b['mae'] for a, b in matched if None not in (a['mae'], b['mae'])]
            result.append(dict(axis=axis, ref=ref, value=v, pairs=len(matched),
                               improved=sum(x > 0 for x in changes), daily=median(changes),
                               mae=median(errors) if errors else None))
    return result


def compact(row, late):
    """Оставляет агрегаты и только необходимые для графика дневные значения."""
    total = row['total']
    view = dict(row, folds=[])
    symbols = {}
    for r in row['folds']:
        item = {key: r[key] for key in ('base', 'stress', 'count', 'wins')}
        if 'n' in r:
            item.update(mae=r['absolute'] / r['n'] if r['n'] else None,
                        wrong=100 * r['wrong'] / r['moving'] if r['moving'] else None)
        view['folds'].append(item)
        if late:
            for name, value in r['by_symbol'].items():
                symbols[name] = symbols.get(name, 0.) + value
    if late:
        view['days'] = [round(x, 6) for r in row['folds'] for x in r['days']]
        if symbols:
            top = max(symbols, key=symbols.get)
            view.update(top=top, without=total['net'] - symbols[top])
    return view


def render(folder):
    """Встраивает сводку в шаблон без абсолютных путей и внешних зависимостей."""
    source = json.loads((folder / 'summary.json').read_bytes())
    source['effects'] = effects(source['dev'])
    for stage in ('dev', 'check'):
        source[stage] = [compact(row, stage == 'check') for row in source[stage]]
    payload = json.dumps(source, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    template = Path(__file__).with_name('report.template.html').read_text('utf8')
    path = folder / 'report.html'
    path.write_text(template.replace('<!--DATA-->', payload.replace('<', r'\u003c')), encoding='utf8')
    print(path)

