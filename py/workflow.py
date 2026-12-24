"""Настройки обучения, подготовка снимка и проверка модели."""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

import datasets as ds
import models as m
import train as t
import features as u
from execution import EXECUTION_REVISION, SIGNAL_THRESHOLD
from funding import cache_files
from paths import ACTIVE_DATASET, RUNS_DIR
from presentation import RunReport, live, net, show
from reporting import direction_control, metric, save_report, test_report, validation_report


# -------------------------------
# 1. Параметры конфигурации
# -------------------------------
# Минутки нужны для меток и исполнения, 5 мин и 1 ч — для входов.
TITLE = ACTIVE_DATASET.with_suffix('')
TIMEFRAMES = (1, 5, 60)
WORK_TF, CTX_TF = '5min', '60min'
HORIZONS = (30, 120, 360, 720)      # 0.5h / 2h / 6h / 12h
LOOKBACK = 288                      # 288 x 5min = сутки: импульс внутри окна
CTX_LOOKBACK = 168                  # 168 x 60min = неделя режима
MOVE = 6                            # шаг сетки событий 30 мин
TOP_N = 15                          # столько монет берём в день
BATCH_SIZE = 256
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.01
NUM_EPOCHS = 30
PATIENCE = 8
SEED = 228
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATASET_MANIFEST = 'source_manifest'

# При запуске main без подбора используем один фолд и 12 эпох.
FAST_DEV = True
FOLDS = (4,) if FAST_DEV else (0, 1, 2, 3, 4)

DS_PARAMS = dict(timeframe=WORK_TF, ctx_tf=CTX_TF,
                 lookback=LOOKBACK, ctx_lookback=CTX_LOOKBACK,
                 horizons=HORIZONS, top_n=TOP_N, cache_size=None, seed=SEED)

# Настройки архитектур для сравнения.
GRID = {
    '01_linear':     [dict()],
    '02_logit':      [dict()],
    '03_extratrees': [dict(max_depth=12, min_samples_leaf=40, n_estimators=200),
                      dict(max_depth=8, min_samples_leaf=80, max_features=.35, n_estimators=300)],
    '04_boosting':   [dict(max_iter=120, max_leaf_nodes=7, learning_rate=.04,
                           min_samples_leaf=120, l2_regularization=10.),
                      dict(max_iter=180, max_leaf_nodes=15, learning_rate=.03,
                           min_samples_leaf=80, l2_regularization=5.)],
    '05_mlp':        [dict(width=64, depth=1, p=.15), dict(width=64, depth=2, p=.30)],
    '06_cnn':        [dict(c=24, p=.15), dict(c=32, blocks=3, p=.25)],
    '07_tcn':        [dict(c=24, dil=(1, 2, 4, 8, 16, 32), p=.15),
                      dict(c=40, dil=(1, 2, 4, 8, 16, 32, 64), p=.20)],
    '08_gru':        [dict(hidden=48, layers=1), dict(hidden=48, layers=2, p=.25)],
    '09_convgru':    [dict(hidden=48, layers=1), dict(hidden=48, layers=2, p=.25)],
    '10_patchtst':   [dict(d=32, depth=2, patch=12, stride=6),
                      dict(d=32, depth=1, patch=24, stride=12, p=.25)],
    '11_rf':        [dict(n_estimators=200, max_depth=depth, min_samples_leaf=leaf)
                       for depth, leaf in [(8, 80), (12, 50)]],
    '12_lstm':      [dict(hidden=48, layers=1, p=.15), dict(hidden=48, layers=2, p=.25)],
    '13_logreg':    [dict(C=c) for c in (.003, .03, .3)],
    '14_tsmixer':   [dict(width=32, depth=2, patch=12), dict(width=48, depth=2, patch=24)],
    '15_context_gru': [dict(hidden=32), dict(hidden=64)],
    '99_hypenet':    [dict(c=24, p=.15), dict(c=40, p=.20)],
}


# -------------------------------
# 2. Входы моделей
# -------------------------------
def input_kind(name):
    """Определяет представление входа и необходимость часового контекста."""
    spec = m.ZOO[name]
    return spec['mode'], spec.get('context', False)


def dataset_inputs(row, name, price_cycles=True, norms=None):
    """Подбирает колонки и нормировку по обучающей части окна."""
    path = TITLE.with_suffix('.h5')
    cols = u.feature_cols(WORK_TF)
    context = input_kind(name)[1]
    ctx_cols = u.feature_cols(CTX_TF) if context else []
    if not price_cycles:
        cols = [c for c in cols if c not in u.OPTIONAL_PRICE_CYCLES]
        ctx_cols = [c for c in ctx_cols if c not in u.OPTIONAL_PRICE_CYCLES]
    cutoff = int(row['tr_end'])
    norms = {} if norms is None else norms

    def fit(tf, columns):
        """Кеширует масштаб признаков до границы обучения."""
        key = tf, tuple(columns), cutoff
        if key not in norms:
            norms[key] = ds.fold_norm_stats(path, ds.load_symbols(path), tf, columns, cutoff)
        return norms[key]

    fast = fit(WORK_TF, cols + u.STATIC_FEATURES)
    slow = fit(CTX_TF, ctx_cols) if context else {}
    return dict(columns=cols, ctx_columns=ctx_cols, fold_norms=(fast, slow))


def make_ds(split, fold, name, inputs):
    """Создаёт выборку с входами нужной архитектуры."""
    mode, context = input_kind(name)
    return m.HypeDataset(filename=TITLE.with_suffix('.h5'), split=split, fold=fold,
                         mode=mode, use_context=context, **inputs, **DS_PARAMS)


# -------------------------------
# 3. Снимок данных
# -------------------------------
def source_manifest(symbols, hype=None, grid_min=None):
    """Фиксирует параметры сборки и версии исходных TXT."""
    files = {}
    for symbol in symbols:
        try:
            stat = u.sym_path(symbol).stat()
        except FileNotFoundError:
            files[symbol] = None
        else:
            files[symbol] = [stat.st_size, stat.st_mtime_ns]
    step = TIMEFRAMES[1]
    manifest = dict(schema=ds.SCHEMA_VERSION, timeframes=TIMEFRAMES, horizons=HORIZONS,
                    move=MOVE if grid_min is None else grid_min // step,
                    top_n=TOP_N, symbols=symbols, files=files)
    if hype:
        manifest['hype'] = hype
    return json.dumps(manifest, sort_keys=True)


def dataset_snapshot(filename):
    """Проверяет схему и читает манифест снимка."""
    with h5py.File(filename, 'r') as cache:
        ds.check_schema(cache)
        snapshot = cache.attrs.get(DATASET_MANIFEST)
        if not isinstance(snapshot, str):
            raise ValueError(f'{filename}: отсутствует манифест снимка. Запустите research --build-data --rebuild.')
        return snapshot


def require_dataset(hype=None, grid_min=None):
    """Сверяет снимок с исходными файлами и правилами отбора."""
    filename = TITLE.with_suffix('.h5')
    if not filename.is_file():
        raise ValueError(f'Нет {filename.name}. Запустите research --build-data.')
    snapshot = dataset_snapshot(filename)
    stored = json.loads(snapshot)
    if (hype is not None and hype != stored.get('hype', {})
            or grid_min is not None and grid_min != stored['move'] * TIMEFRAMES[1]):
        raise ValueError(f'{filename.name}: отличаются условия хайпа. Для пересборки добавьте --rebuild.')
    expected = source_manifest(list(dict.fromkeys(['BTC', *u.read_symbols()])), stored.get('hype'),
                               stored['move'] * TIMEFRAMES[1])
    if snapshot != expected:
        raise ValueError(f'{filename.name} не соответствует текущим TXT. '
                         'Запустите research --build-data --rebuild.')
    return filename


def prepare_dataset(rebuild=False, hype=None, grid_min=None):
    """Собирает и заменяет снимок после повторной сверки источников."""
    filename = TITLE.with_suffix('.h5')
    if filename.exists() and not rebuild:
        return require_dataset(hype, grid_min)
    symbols = list(dict.fromkeys(['BTC', *u.read_symbols()]))
    before = source_manifest(symbols, hype, grid_min)
    move = MOVE if grid_min is None else grid_min // TIMEFRAMES[1]
    filename.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='dataset-', dir=filename.parent) as temp:
        built = Path(u.build_dataset(Path(temp) / filename.stem, TIMEFRAMES, HORIZONS,
                                     move=move, symbols=symbols, hype=hype))
        with h5py.File(built, 'r+') as cache:
            cache.attrs[DATASET_MANIFEST] = before
        if source_manifest(list(dict.fromkeys(['BTC', *u.read_symbols()])), hype, grid_min) != before:
            raise RuntimeError('TXT изменились во время сборки. Запустите её после окончания Go-парсера.')
        built.replace(filename)
    return filename


def dataset_id(filename):
    """Вычисляет идентификатор манифеста данных."""
    return sha256(dataset_snapshot(filename).encode('utf-8')).hexdigest()


def evaluation_inputs(filename):
    """Фиксирует версии данных, симулятора и ставок."""
    return dict(dataset_id=dataset_id(filename), execution_revision=EXECUTION_REVISION,
                funding_files={path.name: sha256(path.read_bytes()).hexdigest()
                               for path in cache_files(filename)})


# -------------------------------
# 4. Обучение и финальная проверка
# -------------------------------
def report(rows, emit=show):
    """Выводит сводку результатов."""
    validation_report(rows, HORIZONS, emit=emit)


def report_test(fold, result, split="Тест", emit=show):
    """Показывает результаты выбранного периода."""
    test_report(fold, result, HORIZONS, split=split, emit=emit)


def main(confirmation=None, *, output_root=None):
    """Запускает команду с аргументами терминала."""
    parent = output_root or RUNS_DIR
    if confirmation is None:
        run_dir = parent / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        run_dir.mkdir(parents=True)
        run_experiment(run_dir, confirmation)
        return run_dir

    from experiments.protocol import WindowUsed, lock_run, project_calendar

    filename = require_dataset()
    inputs = evaluation_inputs(filename)
    if inputs != confirmation['evaluation_inputs']:
        raise ValueError('Данные или фандинг изменились после чтения отчёта подбора.')
    fold = confirmation['fold']
    row, = (r for r in ds.load_splits(filename) if int(r['fold']) == fold)
    diagnostic = confirmation['diagnostic']
    mode = 'diagnostic' if diagnostic else 'confirmation'
    run_dir = parent / f"{mode}-{confirmation['report_id'][:24]}"
    owner = str(run_dir.resolve())
    code = {file: sha256(Path(__file__).with_name(file).read_bytes()).hexdigest()
            for file in ('workflow.py', 'models.py', 'datasets.py', 'features.py', 'train.py', 'execution.py', 'funding.py')}
    calendar = project_calendar()
    state = calendar.reserve(int(row['te_beg']), int(row['te_end']), owner,
                             dict(**inputs, candidate=confirmation, code=code, validation_begin_ms=int(row['va_beg'])),
                             diagnostic=diagnostic)
    run_dir.mkdir(parents=True, exist_ok=True)
    result = run_dir / f'test_{fold}.json'
    with lock_run(run_dir):
        if result.is_file():
            calendar.complete(owner)
            return run_dir
        if state == 'complete':
            raise WindowUsed(f'Календарь уже отмечает тест как завершённый. Итоговый файл отсутствует · {result}')
        run_experiment(run_dir, confirmation)
        if not result.is_file():
            raise ValueError(f'Тест завершился без результата · {run_dir}')
        calendar.complete(owner)
    return run_dir


def run_experiment(run_dir, confirmation):
    """Запускает обучение с журналом и панелью прогресса."""
    log = RunReport(run_dir)
    with live(HORIZONS, log.path) as panel:
        log.write(f'# Исследование Bybit · {run_dir.name}\n\nОтчёт обновляется по ходу запуска.')
        try:
            experiment(run_dir, log, panel, confirmation=confirmation)
        except KeyboardInterrupt:
            log.status('Запуск остановлен пользователем.')
            raise
        except Exception as exc:
            log.status(f'Ошибка · {type(exc).__name__} · {exc}')
            raise


def experiment(run_dir, log, panel, confirmation=None):
    """Обучает варианты и оценивает сохранённые веса."""
    def epoch_result(message, result):
        """Выводит промежуточную оценку эпохи."""
        label = f'Валидация · фолд {fold} · {message.split(" · loss")[0]}'
        panel.result(label, result)
        values = ' / '.join(f'{h} мин {net(e)}' for h, e in zip(HORIZONS, result['econ']))
        log.write(f'{message} · {values}')

    grid, fold = GRID, FOLDS[0]
    epochs = 12 if FAST_DEV else NUM_EPOCHS
    price_cycles = True
    if confirmation is not None:
        grid = {confirmation['model']: [confirmation['config']]}
        fold = confirmation['fold']
        epochs = confirmation['epochs']
        price_cycles = confirmation['price_cycles']

    def fit(name, train, val, config, checkpoint):
        """Обучает модель на переданных примерах."""
        options = dict(config)
        return t.run_model(name, train, val, DEVICE, HORIZONS, epochs=epochs, batch=BATCH_SIZE,
                           lr=options.pop('lr', LEARNING_RATE), wd=WEIGHT_DECAY, patience=PATIENCE,
                           top_k=TOP_N, seed=SEED, on_evaluation=epoch_result,
                           checkpoint=checkpoint, **options)

    # Шаг 1. Готовим данные и фиксируем условия запуска.
    t.set_seed(SEED)
    total = sum(map(len, grid.values()))
    log.status(f'Данные · {DEVICE} · {len(grid)} архитектур · '
               f'{total} конфигураций · фолд {fold}')
    filename = require_dataset() if confirmation is not None else prepare_dataset()
    inputs_at_start = evaluation_inputs(filename)
    splits = {int(r['fold']): r for r in ds.load_splits(filename)}
    if fold not in splits:
        raise ValueError(f'В датасете нет фолда {fold}.')
    if confirmation is not None:
        if inputs_at_start != confirmation['evaluation_inputs']:
            raise ValueError('Данные или фандинг изменились после чтения отчёта подбора.')
        if confirmation.get('diagnostic'):
            log.write('Историческая диагностика. Фильтр кандидатов отключён для этой проверки.')
        log.write(f"Фиксированная конфигурация из `{confirmation['directory']}` · "
                  f"настройка {confirmation['trial']} · фолд {fold} · "
                  f"медиана подбора {confirmation['median_usd']:+.2f} USD/день.")
    else:
        from experiments.protocol import Calendar, CALENDAR, UsedWindow

        bounds = splits[fold]
        start, _ = ds.bar_bounds(filename, ds.load_symbols(filename), WORK_TF)
        Calendar(CALENDAR).observe(
            [UsedWindow(int(start), int(bounds['tr_end']), 'training', str(run_dir), inputs_at_start),
             UsedWindow(int(bounds['va_beg']), int(bounds['va_end']), 'development', str(run_dir), inputs_at_start)],
            enforce_pending=True)
    save_report(run_dir / 'settings.json', dict(grid=grid, seed=SEED, folds=(fold,),
                 selection_metric='trades_then_daily_pnl' if confirmation is None else 'fixed_research_config',
                 dataset=str(filename), **inputs_at_start,
                 dataset_schema=ds.SCHEMA_VERSION, selection_fold=fold, threshold=SIGNAL_THRESHOLD,
                 required_price_cycles=u.REQUIRED_PRICE_CYCLES,
                 horizons=HORIZONS, top_n=TOP_N, fast_dev=FAST_DEV, device=str(DEVICE), epochs=epochs,
                 price_cycles=price_cycles, confirmation=confirmation,
                torch=str(torch.__version__), numpy=np.__version__))

    purpose = 'сравнение архитектур' if confirmation is None else 'фиксированная конфигурация'
    log.status(f'Валидация · {purpose} · фолд {fold}')
    position = 0
    # Шаг 2. Обучаем конфигурации и проверяем их на валидации.
    rows = []
    previous_input = None
    input_specs = {}
    norms = {}
    for name in grid:
        kind = input_kind(name)
        mode = kind[0]
        if kind != previous_input:
            if kind not in input_specs:
                input_specs[kind] = dataset_inputs(splits[fold], name, price_cycles, norms=norms)
            tr_ds = make_ds('train', fold, name, input_specs[kind])
            va_ds = make_ds('val', fold, name, input_specs[kind])
            previous_input = kind
            log.status(f"{mode} · train {len(tr_ds):,} · val {len(va_ds):,} · {DEVICE}")
        best = None
        for trial, kw in enumerate(grid[name]):
            min_train, min_val = (1, 1) if confirmation is not None else (500, 100)
            if len(tr_ds) < min_train or len(va_ds) < min_val:
                position += len(grid[name])
                log.status(f"[{name}] мало событий: train {len(tr_ds)}, val {len(va_ds)} - пропуск")
                break
            position += 1
            log.status(f'[{position}/{total}] {name} · {kw or "базовая конфигурация"}')
            res, fitted = fit(name, tr_ds, va_ds, kw, run_dir / f'{name}_{trial}.pth')
            del fitted
            save_report(run_dir / f'{name}_{trial}.json', dict(fold=fold, config=kw, **res))
            panel.result(f'Валидация · {name} · конфигурация {trial + 1}', res)
            counts = [e['trades'] for e in res['econ']]
            log.status(f"{name} · готово · val score {res['score']:+.3%} · "
                       f"сделки по горизонтам {list(HORIZONS)} мин — {counts}")
            if best is None or t.selection_key(res) > t.selection_key(best):
                suffix = 'joblib' if m.ZOO[name]['loss'] == 'tree' else 'pth'
                best = dict(res, config=kw, checkpoint=f'{name}_{trial}.{suffix}')
        if best is not None:
            rows.append(best)
            panel.result(f'Val · {name}', best, remember=True)
    if evaluation_inputs(filename) != inputs_at_start:
        raise RuntimeError('Датасет или фандинг изменились во время прогона.')
    report(rows, log.write)
    save_report(run_dir / 'validation.json', rows)
    if confirmation is None:
        log.status('Валидация завершена. Итоговое окно открывается отдельной командой.')
        return

    # Шаг 3. Проверяем зафиксированную модель.
    if not rows:
        raise ValueError('Недостаточно событий для проверки фиксированной конфигурации.')
    winner = rows[0]
    del tr_ds, va_ds
    final_inputs = input_specs[input_kind(winner['name'])]
    te_ds = make_ds('test', fold, winner['name'], final_inputs)
    if not len(te_ds):
        raise ValueError('В зарезервированном тесте нет событий.')
    source = run_dir / winner['checkpoint']
    fitted = run_dir / f'final_{fold}{source.suffix}'
    shutil.copyfile(source, fitted)
    mode = 'diagnostic' if confirmation['diagnostic'] else 'confirmation'
    stage = 'Историческая диагностика' if confirmation['diagnostic'] else 'Финальный тест'
    log.status(f'{stage} · фолд {fold} · {len(te_ds)} событий · {source.name}')
    if source.suffix == '.joblib':
        import joblib
        test = t.evaluate_tree(joblib.load(fitted), te_ds, HORIZONS, TOP_N)
    else:
        model = m.build_model(winner['name'], te_ds.dims, lookback=LOOKBACK, **winner['config']).to(DEVICE)
        model.load_state_dict(torch.load(fitted, map_location=DEVICE, weights_only=True)['model'])
        criterion = m.build_loss(m.ZOO[winner['name']]['loss']).to(DEVICE)
        test = t.evaluate(model, DataLoader(te_ds, batch_size=BATCH_SIZE), criterion, DEVICE,
                          HORIZONS, TOP_N, stage=stage)
    test['direction_control'] = direction_control(winner, test)
    if evaluation_inputs(filename) != inputs_at_start:
        raise RuntimeError('Датасет или фандинг изменились во время прогона.')
    panel.result(f"{stage} · {winner['name']} · фолд {fold}", test, remember=True)
    report_test(fold, test, split=stage, emit=log.write)
    save_report(run_dir / f'test_{fold}.json', dict(model=winner['name'], config=winner['config'],
                                                   fold=fold, horizons=HORIZONS, window_use=mode, **test))
    log.status(f"Готово · {winner['name']} · {stage.lower()} завершён")


# -------------------------------
# 5. Просмотр сохранённого запуска
# -------------------------------
def show_saved(directory=None):
    """Показывает завершенный запуск без загрузки набора данных или обучения модели."""
    if directory is None:
        for path in sorted(RUNS_DIR.glob('*/validation.json'), reverse=True):
            settings = path.with_name('settings.json')
            if not settings.is_file():
                continue
            saved = json.loads(settings.read_text(encoding='utf8'))
            if saved.get('dataset_schema') != ds.SCHEMA_VERSION:
                continue
            folds = saved['folds']
            if folds and all(path.with_name(f'test_{fold}.json').is_file() for fold in folds):
                directory = path.parent
                break
        if directory is None:
            show('Пока нет завершённых прогонов для текущих входных данных.')
            return
    directory = Path(directory)
    def read(path):
        """Читает сохранённые результаты."""
        return json.loads(path.read_text(encoding='utf8'))
    settings = read(directory / 'settings.json')
    if settings.get('dataset_schema') != ds.SCHEMA_VERSION:
        raise ValueError(f'{directory}: отчёт относится к другому снимку данных.')
    horizons = settings['horizons']
    with live(horizons, directory / 'report.md') as panel:
        for row in read(directory / 'validation.json'):
            panel.result(f"Val · {row['name']}", row, remember=True, refresh=False)
        for path in sorted(directory.glob('test_*.json')):
            result = read(path)
            panel.result(f"Тест · {result['model']} · фолд {result['fold']}", result, remember=True, refresh=False)
        panel.heading = f'Сохранённый запуск {directory.name}'


if __name__ == "__main__":
    main()
