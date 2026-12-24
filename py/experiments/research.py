"""Сборка датасета, подбор настроек и проверка фиксированного кандидата."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader

import workflow as p
from experiments.compare import comparison_table, diagnostics, rank_key
from paths import RESEARCH_DIR
from presentation import RunReport, live, net, table


# -------------------------------
# 1. Фолды, настройки и обучение
# -------------------------------
FOLDS = (0, 1, 2)
GRID = {**p.GRID, **{name: [dict(lr=lr) for lr in (1e-4, 3e-4, 1e-3)]
                    for name in ('01_linear', '02_logit')}}


def datasets(row, name, price_cycles):
    """Создаёт выборки для сравнения моделей."""
    inputs = p.dataset_inputs(row, name, price_cycles)
    return tuple(p.make_ds(s, int(row['fold']), name, inputs)
                 for s in ('train', 'val', 'test'))


def study_fold(name, row, epochs, directory, log, panel, price_cycles):
    """Обучает настройки одной архитектуры в одном окне."""
    fold = int(row['fold'])
    spec = p.m.ZOO[name]
    log.status(f'{name} · фолд {FOLDS.index(fold)+1}/{len(FOLDS)} (ID {fold}) · нормировка и окна')
    train, val, outer = datasets(row, name, price_cycles)
    if not all(map(len, (train, val, outer))):
        raise ValueError(f'Пустая выборка в фолде {fold}: {len(train)}, {len(val)}, {len(outer)}')
    def utc(key):
        """Форматирует момент времени в UTC."""
        return datetime.fromtimestamp(int(row[key])/1000, timezone.utc).strftime('%Y-%m-%d %H:%M')
    log.write(f"Фолд {fold} · train до {utc('tr_end')} UTC · следующее окно "
              f"{utc('te_beg')} — {utc('te_end')} UTC. События train / val / окно "
              f'{len(train)} / {len(val)} / {len(outer)}.')
    static = train.static_columns if spec['mode'] == 'tab' or train.use_context else []
    log.write(f"Размеры входов: {train.dims}. Колонки признаков: "
              f"{', '.join(train.columns + static)}."
              + (f" Контекст 60 мин: {', '.join(train.ctx_columns)}." if train.use_context else ''))
    scores = []
    tree = spec['loss'] == 'tree'
    if tree:
        matrices = [p.t.materialize(dataset, f'Таблица признаков · {label}')
                    for dataset, label in ((train, 'train'), (val, 'val'), (outer, 'следующее окно'))]
        for dataset in (train, val, outer):
            dataset._cache.clear()
        train_matrix, val_matrix, outer_matrix = matrices
    with TemporaryDirectory(dir=directory) as tmp:
        weights = Path(tmp) / 'epoch.pth'
        for i, kw in enumerate(GRID[name], 1):
            current = FOLDS.index(fold)*len(GRID[name])+i
            title = (f'{name} · {current}/{len(FOLDS)*len(GRID[name])} прогонов · '
                     f'фолд {fold} · конф. {i}/{len(GRID[name])}')
            log.status(f'{title} · обучение · {kw}')
            options = dict(kw)
            if tree:
                fitted = p.m.build_model(name, train.dims, random_state=p.SEED, **options)
                X, _, classes, weights_train, _ = train_matrix
                fitted.fit(X, classes, weights_train, horizons=p.HORIZONS)
                validation = p.t.evaluate_tree(fitted, val, p.HORIZONS, p.TOP_N, val_matrix)
            else:
                validation, fitted = p.t.run_model(
                    name, train, val, p.DEVICE, p.HORIZONS, epochs=epochs, batch=p.BATCH_SIZE,
                    lr=options.pop('lr', p.LEARNING_RATE), wd=p.WEIGHT_DECAY, patience=p.PATIENCE,
                    top_k=p.TOP_N, checkpoint=weights, seed=p.SEED,
                    on_evaluation=lambda msg, res: panel.result(f'Val · {msg}', res), **options)
            log.status(f'{title} · проверка на следующем окне')
            if tree:
                result = p.t.evaluate_tree(fitted, outer, p.HORIZONS, p.TOP_N, outer_matrix)
            else:
                model = p.m.build_model(name, train.dims, lookback=train.lookback, **options).to(p.DEVICE)
                state = torch.load(weights, map_location='cpu', weights_only=True)
                model.load_state_dict(state['model'])
                fit_info = {'epoch': state['epoch'], 'params': validation['params']}
                del state
                result = p.t.evaluate(model, DataLoader(outer, batch_size=p.BATCH_SIZE),
                                      p.m.build_loss(spec['loss']).to(p.DEVICE), p.DEVICE,
                                      p.HORIZONS, p.TOP_N, stage='Следующее окно')
                del model
            result['direction_control'] = p.direction_control(validation, result)
            result['fit'] = fit_info if not tree else {}
            result['validation'] = {k: validation[k] for k in ('loss', 'events', 'econ')}
            del fitted
            panel.result(f'Фолд {fold} · конф. {i} · следующее окно', result, remember=True)
            log.status(f'{title} · готово · {1000 * p.t.mean_daily_pnl(result):+.2f} USD/день')
            if not tree:
                log.write(f"По внутренней val выбрана эпоха {fit_info['epoch']}/{epochs}. "
                          f"Параметров модели {fit_info['params']:,}.")
            p.report_test(fold, result, split=f'Исследование · конфигурация {i}', emit=log.write)
            p.save_report(directory / f'fold{fold}-config{i}.json',
                          dict(name=name, config=kw, horizons=p.HORIZONS, fold=fold, **result))
            scores.append(result)
    return scores


# -------------------------------
# 2. Границы выборок и кандидат на финальный тест
# -------------------------------
def research_windows(splits):
    """Разделяет окна подбора и резерва."""
    rows = [r for r in splits if int(r['fold']) in FOLDS]
    if tuple(int(r['fold']) for r in rows) != FOLDS:
        raise ValueError('В data_v2.h5 нужны исторические фолды 0, 1, 2.')
    gap = max(p.HORIZONS) * 60_000
    holdout = splits[-1]
    if int(holdout['fold']) <= FOLDS[-1] or max(r['te_end'] for r in rows) + gap > holdout['va_beg']:
        raise ValueError('Для финального фолда нужна отдельная валидация после всех окон подбора.')
    for row in [*rows, holdout]:
        if not (row['tr_end'] + gap <= row['va_beg'] < row['va_end']
                and row['va_end'] + gap <= row['te_beg'] < row['te_end']):
            raise ValueError('Разрыв между выборками короче горизонта или нарушен порядок времени.')
    if any(left['te_end'] > right['te_beg'] for left, right in zip(rows, rows[1:])):
        raise ValueError('Окна оценки фолдов пересекаются.')
    return rows, holdout


def fold_record(row):
    """Сохраняет границы и показатели окна."""
    return {key: int(row[key]) for key in row.dtype.names}


def confirmation_spec(directory, path, *, diagnostic=False):
    """Проверяет соответствие кандидата условиям подбора."""
    directory = Path(directory).resolve()
    settings_raw = (directory / 'settings.json').read_bytes()
    summary_raw = (directory / 'summary.json').read_bytes()
    settings, summary = json.loads(settings_raw), json.loads(summary_raw)
    if not isinstance(settings, dict) or not isinstance(summary, dict):
        raise ValueError('Ожидались объекты в settings.json и summary.json.')
    inputs = p.evaluation_inputs(path)
    expected = dict(dataset_schema=p.ds.SCHEMA_VERSION, **inputs, seed=p.SEED,
                    horizons=list(p.HORIZONS), threshold=p.SIGNAL_THRESHOLD, top_n=p.TOP_N,
                    required_price_cycles=list(p.u.REQUIRED_PRICE_CYCLES))
    if any(settings.get(key) != value for key, value in expected.items()):
        raise ValueError('Отчёт подбора относится к другому снимку, фандингу или версии оценки.')
    settings_id = sha256(settings_raw).hexdigest()
    if summary.get('settings_id') != settings_id:
        raise ValueError('settings.json и summary.json относятся к разным прогонам. Повторите подбор.')

    rows, holdout = research_windows(p.ds.load_splits(path))
    holdout = fold_record(holdout)
    if (settings.get('splits') != [fold_record(row) for row in rows]
            or settings.get('reserved_fold') != holdout):
        raise ValueError('Границы фолдов в отчёте подбора расходятся со снимком.')

    name = settings.get('model')
    grid, ranking = settings.get('grid'), summary.get('ranking')
    if (not isinstance(name, str) or name not in p.m.ZOO or summary.get('model') != name
            or summary.get('folds') != list(FOLDS)
            or summary.get('horizons') != list(p.HORIZONS) or not isinstance(grid, list)
            or not isinstance(ranking, list) or not ranking or len(ranking) != len(grid)
            or not isinstance(ranking[0], dict)):
        raise ValueError('Отчёт подбора неполный или использует неизвестную модель.')

    best = ranking[0]
    trial, median = best.get('trial'), best.get('median_usd')
    epochs, price_cycles = settings.get('epochs'), settings.get('price_cycles')
    if (type(trial) is not int or not 1 <= trial <= len(grid) or not isinstance(grid[trial - 1], dict)
            or best.get('config') != grid[trial - 1] or type(epochs) is not int or epochs < 1
            or type(price_cycles) is not bool or not isinstance(median, (int, float)) or not np.isfinite(median)):
        raise ValueError('Настройка победителя не совпадает с параметрами исследования.')

    if not isinstance(best.get('warnings'), list):
        raise ValueError('В отчёте подбора отсутствуют результаты проверки настройки.')
    if best['warnings'] and not diagnostic:
        raise ValueError('Нет настройки без замечаний для подтверждения. См. report.md. '
                         'Для исторической диагностики добавьте --diagnostic.')
    return dict(model=name, config=grid[trial - 1], trial=trial, median_usd=median,
                diagnostic=diagnostic,
                epochs=epochs, price_cycles=price_cycles, fold=holdout['fold'], evaluation_inputs=inputs,
                directory=str(directory), report_id=sha256(settings_raw + b'\0' + summary_raw).hexdigest())


# -------------------------------
# 3. Отбор настроек одной модели
# -------------------------------
def study(name, epochs, price_cycles=True, *, output_root=None):
    """Выполняет подбор одной архитектуры на исторических окнах."""
    from experiments.protocol import Calendar, CALENDAR, UsedWindow

    path = p.require_dataset()
    inputs_at_start = p.evaluation_inputs(path)
    splits = p.ds.load_splits(path)
    rows, holdout = research_windows(splits)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    directory = (output_root or RESEARCH_DIR) / f'{stamp}-{name}'
    windows = (('va_beg', 'va_end'), ('te_beg', 'te_end'))
    train_begin, _ = p.ds.bar_bounds(path, p.ds.load_symbols(path), p.WORK_TF)
    uses = [UsedWindow(int(train_begin), int(rows[-1]['tr_end']), 'training', str(directory), inputs_at_start)]
    uses.extend(UsedWindow(int(row[begin]), int(row[end]), 'development', str(directory), inputs_at_start)
                for row in rows for begin, end in windows)
    Calendar(CALENDAR).observe(uses, enforce_pending=True)
    directory.mkdir(parents=True)
    log = RunReport(directory)
    with live(p.HORIZONS, log.path) as panel:
        log.write(f'# {name} · исследование настроек\n\n'
                  'Эпоха выбирается на внутренней val. Каждая конфигурация проверяется на следующем '
                  '21-дневном окне. Сначала идут настройки без замечаний, затем сравниваются '
                  'медианы USD/день активных настроек. '
                  'Все три окна участвуют в подборе. База без сделок даёт $0/день. '
                  f'Циклы цены 1 и 2: {"включены" if price_cycles else "выключены"}. '
                  'Циклы 3 и 4 входят во все конфигурации.')
        settings_path = directory / 'settings.json'
        p.save_report(settings_path, dict(model=name, grid=GRID[name], epochs=epochs,
                      seed=p.SEED, threshold=p.SIGNAL_THRESHOLD, horizons=p.HORIZONS, top_n=p.TOP_N,
                      dataset=str(path), **inputs_at_start, dataset_schema=p.ds.SCHEMA_VERSION,
                      required_price_cycles=p.u.REQUIRED_PRICE_CYCLES,
                      price_cycles=price_cycles, selection_metric='screen_then_median_v1',
                      splits=[fold_record(row) for row in rows], reserved_fold=fold_record(holdout)))
        settings_id = sha256(settings_path.read_bytes()).hexdigest()
        results = []
        for row in rows:
            if p.evaluation_inputs(path) != inputs_at_start:
                raise RuntimeError('Датасет или фандинг изменились во время прогона.')
            results.append(study_fold(name, row, epochs, directory, log, panel, price_cycles))
        if p.evaluation_inputs(path) != inputs_at_start:
            raise RuntimeError('Датасет или фандинг изменились во время прогона.')
        ranking = []
        for i, folds in enumerate(zip(*results), 1):
            pooled = []
            for entries in zip(*(r['econ'] for r in folds)):
                trades = sum(e['trades'] for e in entries)
                value = sum(e['pnl'] for e in entries) / trades if trades else None
                usd_days = [1000 * e['pnl'] / e['days'] for e in entries]
                shorts = sum(e['always_short'] * e['trades'] for e in entries if e['trades'])
                pooled.append(dict(per_trade=value, trades=trades, daily_usd=usd_days,
                                   median_usd=float(np.median(usd_days)), always_short=shorts/trades if trades else None))
            ranking.append(dict(name=name, trial=i, config=GRID[name][i-1], econ=pooled,
                                **diagnostics(folds)))
        ranking.sort(key=rank_key, reverse=True)
        p.save_report(directory / 'summary.json', dict(model=name, folds=FOLDS, horizons=p.HORIZONS,
                                                       settings_id=settings_id, ranking=ranking))
        log.write('## Сравнение настроек\n\nUSD/день при $1 000 на вход, среднее четырёх горизонтов. '
                  'Δ — среднее превышение над стороной большинства валидации на тех же входах.\n\n' +
                  comparison_table(ranking, FOLDS))
        if ranking[0]['warnings']:
            log.write('Нет кандидата для подтверждения. Подробности в столбце «Замечания».')
        horizon_rows = [[r['trial'], h, net(e), e['trades'], f"{e['median_usd']:+.2f}",
                         p.metric(e['always_short'], '+.3%')]
                        for r in ranking for h, e in zip(p.HORIZONS, r['econ'])]
        log.write('## Каждый горизонт отдельно\n\n' +
                  table(['Конф.', 'Мин', 'Net', 'Сделок', 'Медиана USD/день', 'Шорт на тех же входах'], horizon_rows))
        panel.result(f"{name} · конф. {ranking[0]['trial']} · сводка трёх окон", ranking[0])
        outcome = 'нет кандидата' if ranking[0]['warnings'] else 'есть кандидат для проверки'
        panel.status(f'Исследование завершено · {outcome} · отчёт {log.path.name}')
    return directory


# -------------------------------
# 4. Команда из терминала
# -------------------------------
def main(argv=None):
    """Запускает команду с аргументами терминала."""
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--model', choices=sorted(GRID), help='Исследовать одну архитектуру')
    action.add_argument('--list-models', action='store_true', help='Показать все архитектуры и число настроек')
    action.add_argument('--build-data', action='store_true', help='Собрать data_v2.h5 из TXT')
    action.add_argument('--preview-windows', action='store_true', help='Посчитать окна из TXT без записи HDF5')
    action.add_argument('--confirm-run', type=Path, help='Проверить лидера из папки исследования на финальном фолде')
    parser.add_argument('--dataset', type=Path, help='Путь к отдельному снимку .h5 для сборки или обучения')
    parser.add_argument('--diagnostic', action='store_true', help='Разрешить историческую проверку лидера с замечаниями')
    parser.add_argument('--hype-move-pct', type=float, help='Минимальное изменение цены в процентах (10)')
    parser.add_argument('--hype-turnover-multiple', type=float, help='Минимальный оборот в долях медианы (2)')
    parser.add_argument('--hype-lookback-hours', type=int, help='Окно изменения цены и оборота в часах (24)')
    parser.add_argument('--hype-baseline-days', type=int, help='Длина окна медианы оборота в днях (7)')
    parser.add_argument('--hype-direction', choices=('both', 'up', 'down'), help='Знак изменения цены (both)')
    parser.add_argument('--hype-sampler', choices=('both', 'grid', 'cusum'), help='Сетка, CUSUM или оба (both)')
    parser.add_argument('--hype-grid-min', type=int, help='Шаг сетки UTC в минутах (30, кратен 5)')
    parser.add_argument('--hype-cusum-sigma', type=float, help='Порог CUSUM в сигмах предыдущего бара (2)')
    parser.add_argument('--hype-min-gap-min', type=int, help='Минимальный интервал между событиями монеты (0)')
    parser.add_argument('--rebuild', action='store_true', help='Пересобрать кэш при --build-data')
    parser.add_argument('--epochs', type=int, help='Лимит эпох для нейросетей (по умолчанию 12)')
    parser.add_argument('--no-price-cycles', action='store_true', help='Исключить только циклы цены порядков 1 и 2')
    args = parser.parse_args(argv)
    if args.dataset is not None and (args.dataset.suffix.lower() != '.h5'
                                     or not (args.build_data or args.model or args.confirm_run)):
        parser.error('--dataset принимает путь .h5 для --build-data, --model или --confirm-run')
    options = dict(min_move=None if args.hype_move_pct is None else args.hype_move_pct / 100,
                   min_to_ratio=args.hype_turnover_multiple, lookback_hours=args.hype_lookback_hours,
                   baseline_days=args.hype_baseline_days, direction=args.hype_direction,
                   sampler=args.hype_sampler, cusum_sigma=args.hype_cusum_sigma, min_gap_min=args.hype_min_gap_min)
    specified = any(value is not None for value in options.values())
    hype = {key: value for key, value in options.items()
            if value is not None and value != p.u.HYPE_DEFAULTS[key]}
    grid_min = args.hype_grid_min if args.hype_grid_min is not None else p.MOVE * p.TIMEFRAMES[1]
    if (specified or args.hype_grid_min is not None) and not (args.build_data or args.preview_windows):
        parser.error('Параметры --hype-* используются с --preview-windows или --build-data')
    if grid_min <= 0 or grid_min % p.TIMEFRAMES[1]:
        parser.error('Шаг сетки должен быть положительным и кратным 5 мин')
    rules = p.u.HYPE_DEFAULTS | hype
    if (not np.isfinite([rules['min_move'], rules['min_to_ratio'], rules['cusum_sigma']]).all()
            or min(rules['min_move'], rules['min_to_ratio'], rules['min_gap_min']) < 0
            or min(rules['lookback_hours'], rules['baseline_days'], rules['cusum_sigma']) <= 0
            or rules['lookback_hours'] > 24 * rules['baseline_days']):
        parser.error('Проверьте пороги и длины периодов хайпа')
    if args.diagnostic and not args.confirm_run:
        parser.error('--diagnostic используется вместе с --confirm-run')
    if args.rebuild and not args.build_data:
        parser.error('--rebuild используется вместе с --build-data')
    if (args.epochs is not None or args.no_price_cycles) and not args.model:
        parser.error('--epochs и --no-price-cycles используются вместе с --model')
    previous = p.TITLE
    try:
        if args.dataset is not None:
            p.TITLE = args.dataset.resolve()
        execute(args, parser, hype, grid_min, specified)
    finally:
        p.TITLE = previous


def execute(args, parser, hype, grid_min, specified):
    """Выполняет команду с временными настройками снимка."""
    if args.list_models:
        print(table(['Модель', 'Конфигураций'], [[name, len(GRID[name])] for name in sorted(GRID)]))
        print('Горизонты для каждой конфигурации, мин: ' + ', '.join(map(str, p.HORIZONS)))
    elif args.build_data:
        filename = p.TITLE.with_suffix('.h5')
        try:
            with live(p.HORIZONS, filename) as panel:
                panel.status('Сборка датасета из TXT')
                existed = filename.exists()
                p.prepare_dataset(rebuild=args.rebuild, hype=hype if specified else None, grid_min=args.hype_grid_min)
                panel.status('Используется готовый датасет' if existed and not args.rebuild else 'Датасет готов')
        except (ValueError, OSError) as exc:
            parser.exit(1, f'{exc}\n')
    elif args.preview_windows:
        from experiments.window_preview import preview
        try:
            preview(hype, grid_min)
        except (ValueError, OSError) as exc:
            parser.exit(1, f'{exc}\n')
    elif args.confirm_run:
        try:
            confirmation = confirmation_spec(args.confirm_run, p.require_dataset(), diagnostic=args.diagnostic)
            p.main(confirmation=confirmation)
        except (ValueError, OSError) as exc:
            parser.exit(1, f'{exc}\n')
    elif args.epochs is not None and args.epochs < 1:
        parser.error('--epochs должно быть положительным')
    else:
        study(args.model, args.epochs or 12, price_cycles=not args.no_price_cycles)


if __name__ == '__main__':
    main()
