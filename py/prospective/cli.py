"""Регистрация, сбор и оценка проспективной бумажной проверки Bybit."""
import argparse
from collections import defaultdict
from contextlib import closing, contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from importlib.metadata import version
from pathlib import Path
import re
import sqlite3
import sys
import time
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import joblib
import numpy as np

import features as u
from workflow import MOVE, TOP_N
from paths import ACTIVE_DATASET, ARTIFACTS_DIR
from . import live, model as fit, portfolio as sim
from .archive import run_archived


DEFAULT_RUN = ARTIFACTS_DIR / 'prospective' / 'logreg-price-volume'
PYTHON_ROOT = Path(__file__).resolve().parents[1]
CODE = ('prospective/__init__.py', 'prospective/cli.py', 'prospective/archive.py',
        'prospective/live.py', 'prospective/model.py', 'prospective/portfolio.py',
        'features.py', 'datasets.py', 'models.py', 'workflow.py', 'train.py', 'execution.py', 'paths.py',
        'funding.py', 'presentation.py', 'reporting.py')


def json_bytes(value):
    """Сериализует данные в стабильной форме для хеширования."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode('utf-8')


def digest(path):
    """Считает контрольную сумму файла."""
    return sha256(path.read_bytes()).hexdigest()


def code_ids():
    """Фиксирует контрольные суммы исходников протокола."""
    return {name: digest(PYTHON_ROOT / name) for name in CODE}


def registered_rules():
    """Описывает зафиксированные правила проверки."""
    names = ('HORIZONS', 'STEP', 'DEADLINE', 'LATENCY', 'STARTING_CAPITAL_USDT', 'SIZE',
             'SLEEVE_LIMIT', 'SYMBOL_LIMIT',
             'GROSS_LIMIT', 'DAILY_ATTEMPTS', 'DELTA', 'POWER_MARGIN', 'MAX_DRAWDOWN',
             'MIN_COVERAGE', 'BLOCK_DAYS', 'ALPHA', 'POWER', 'MIN_TEST_DAYS', 'MAX_TEST_DAYS',
             'DRAWS', 'SEED', 'PRIMARY',
             'TAKER', 'SPREAD', 'FUNDING', 'SIGNAL_THRESHOLD')
    return dict({name.lower(): getattr(sim, name) for name in names},
                top_n=TOP_N, move=MOVE, warmup_days=fit.WARMUP_DAYS, pilot_ready=fit.PILOT_READY,
                funding_model='adverse_time_proportional', stress_spread_multiplier=2,
                stress_extra_delay_minutes=1, btc_beta_limit=1., random_entry_seed=sim.SEED,
                poll_delay_ms=live.POLL_DELAY, api_attempts=live.API_ATTEMPTS,
                api_timeout_seconds=live.API_TIMEOUT, api_request_interval_seconds=live.REQUEST_INTERVAL)


def connect(run, read_only=False):
    """Открывает базу наблюдений."""
    path = run / 'signals.sqlite'
    if read_only:
        return sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
    if not path.exists():
        raise ValueError('Журнал отсутствует. Нужен зарегистрированный тест.')
    return sqlite3.connect(path, timeout=20)


def register(run, source, research, start=None):
    """Обучает и регистрирует модель до начала наблюдений."""
    if run.exists():
        raise FileExistsError(f'Тест уже зарегистрирован: {run}')
    research_id = fit.provenance(research, source)
    symbols = sorted(set(['BTC', *u.read_symbols()]))
    if len(symbols) < 2 or not all(re.fullmatch(r'[A-Z0-9]+', sym) for sym in symbols):
        raise ValueError('Нужен список тикеров Bybit из symbols/.symbols.txt.')
    before = code_ids()
    package, days, pilot = fit.train_and_plan(source)
    if code_ids() != before:
        raise RuntimeError('Код изменился во время подготовки.')
    return publish_registration(run, research, research_id, symbols, package, days, pilot, before, start)


@contextmanager
def staging(parent, name, files):
    # При публикации каталога в Windows сохраняем права доступа родительского каталога.
    """Создаёт временный каталог для согласованной публикации файлов."""
    path = parent / f'.{name}-{uuid4().hex}'
    path.mkdir()
    try:
        yield path
    finally:
        if path.exists():
            for file in files:
                (path / file).unlink(missing_ok=True)
            path.rmdir()


def publish_registration(run, research, research_id, symbols, package, days, pilot, code, start=None):
    """Сохраняет веса, архив исходников и манифест регистрации."""
    if run.exists():
        raise FileExistsError(f'Тест уже зарегистрирован: {run}')
    if not sim.MIN_TEST_DAYS <= days <= sim.MAX_TEST_DAYS:
        raise ValueError('Длительность за пределами календарных ограничений.')
    run.parent.mkdir(parents=True, exist_ok=True)
    files = ('model.joblib', 'source.zip', 'manifest.json', 'signals.sqlite', 'signals.sqlite-journal')
    with staging(run.parent, 'prospective', files) as draft:
        joblib.dump(package, draft / 'model.joblib')
        with ZipFile(draft / 'source.zip', 'w', compression=ZIP_DEFLATED) as archive:
            for name in CODE:
                content = (PYTHON_ROOT / name).read_bytes()
                if sha256(content).hexdigest() != code[name]:
                    raise RuntimeError('Код изменился во время подготовки.')
                archive.writestr(f'py/{name}', content)
        registered = live.now_ms()
        begin = (registered // sim.DAY + 1) * sim.DAY if start is None else start
        if begin <= registered or begin % sim.DAY:
            raise ValueError('Начало должно быть будущей полуночью UTC.')
        training = package.get('training')
        if training is not None and not (
                training['begin'] <= training['first_signal'] <= training['last_signal']
                and training['last_signal'] + max(sim.HORIZONS) * sim.MIN <= training['end'] <= registered):
            raise ValueError('Метки финального обучения должны быть известны до регистрации.')
        end = begin + days * sim.DAY
        spec = dict(version=1, registered=registered, begin=begin, end=end, days=days,
                    last_signal=sim.last_signal(end), universe=symbols, model=fit.MODEL,
                    config=fit.CONFIG, input_columns=fit.FAST, static_columns=fit.STATIC, rules=registered_rules(),
                    code=code, source_archive=digest(draft / 'source.zip'),
                    checkpoint=digest(draft / 'model.joblib'), research_id=research_id,
                    research=str(research.resolve()), training=training, pilot=pilot, explored_fold=4,
                    software={'python': sys.version.split()[0],
                              **{lib: version(lib) for lib in ('numpy', 'pandas', 'scikit-learn', 'joblib', 'numba')}})
        path = draft / 'manifest.json'
        path.write_bytes(json_bytes(spec) + b'\n')
        with closing(sqlite3.connect(draft / 'signals.sqlite')) as db, db:
            db.execute('CREATE TABLE protocol (id TEXT PRIMARY KEY)')
            db.execute('INSERT INTO protocol VALUES (?)', (digest(path),))
            db.execute('CREATE TABLE batches (close INTEGER PRIMARY KEY, payload BLOB NOT NULL)')
        # Веса, правила и связанный журнал публикуем вместе. Предыдущий тест остаётся в своём каталоге.
        draft.rename(run)
    return spec


def load(run, *, check_code=True):
    """Проверяет целостность пакета и читает манифест."""
    manifest = run / 'manifest.json'
    spec = json.loads(manifest.read_bytes())
    with closing(connect(run, read_only=True)) as db:
        row = db.execute('SELECT id FROM protocol').fetchall()
    if row != [(digest(manifest),)]:
        raise ValueError('Журнал относится к другому манифесту.')
    if check_code and (spec['code'] != code_ids() or spec['checkpoint'] != digest(run / 'model.joblib')
                       or json_bytes(spec['rules']) != json_bytes(registered_rules())):
        raise ValueError('Код, параметры или веса отличаются от зарегистрированного протокола.')
    return spec


def append(db, batch):
    """Записывает пакет наблюдений в журнал."""
    with db:
        result = db.execute('INSERT OR IGNORE INTO batches VALUES (?, ?)',
                            (batch['close'], json_bytes(batch)))
    return result.rowcount == 1


def utc(stamp):
    """Форматирует момент времени в UTC."""
    return datetime.fromtimestamp(stamp / 1000, timezone.utc).isoformat(timespec='minutes')


def wait_for(stamp):
    """Ждёт указанного момента по системным часам."""
    while (delay := (stamp - live.now_ms()) / 1000) > 0:
        time.sleep(min(delay, 30))


def collect(run, spec):
    """Собирает решения на закрытиях свечей."""
    package = joblib.load(run / 'model.joblib')
    client = live.Bybit()
    runner = live.Collector(client, package['model'], package['norm'], set(spec['universe']))
    with closing(connect(run)) as db:
        newest, = db.execute('SELECT max(close) FROM batches').fetchone()
        resume = newest + sim.STEP if newest is not None else spec['begin']
        while True:
            now = live.now_ms()
            next_close = max(resume, ((now - sim.DEADLINE) // sim.STEP + 1) * sim.STEP)
            if next_close > spec['last_signal']:
                return
            if not runner.history:
                # Перед первым решением загружаем историю из уже закрытых свечей.
                wait_for(next_close - sim.STEP + live.POLL_DELAY)
                try:
                    runner.refresh_pool(next_close)
                    runner.update(next_close, warm=True)
                except (OSError, ValueError, KeyError) as err:
                    print(f'{utc(next_close)} · подготовка · {err}', flush=True)
            wait_for(next_close + live.POLL_DELAY)
            if live.now_ms() > next_close + sim.DEADLINE:
                resume = next_close + sim.STEP
                continue
            try:
                batch = runner.observe(next_close)
            except (OSError, ValueError, KeyError) as err:
                ready = live.now_ms()
                batch = dict(close=next_close, ready=ready, errors={'collector': str(err)}, rows=[])
            if append(db, batch):
                print(f"{utc(next_close)} · {'пропуск' if batch['errors'] else 'записано'} · "
                      f"{sum(r['decision'] == 'scored' for r in batch['rows'])} прогнозов", flush=True)
            resume = next_close + sim.STEP


def quality(run, spec, *, take_signals=False):
    """Оценивает своевременность и полноту наблюдений."""
    expected = (spec['last_signal'] - spec['begin']) // sim.STEP + 1
    valid, errors, signals = 0, 0, []
    whitelist = set(spec['universe'])
    with closing(connect(run, read_only=True)) as db:
        for close, payload in db.execute('SELECT close, payload FROM batches ORDER BY close'):
            batch = json.loads(payload)
            if (close != batch['close'] or close % sim.STEP
                    or not spec['begin'] <= close <= spec['last_signal']):
                raise ValueError('В журнале найдена запись вне зарегистрированного окна.')
            if (batch['errors'] or not close <= batch['ready'] <= min(close + sim.DEADLINE, live.now_ms())):
                errors += 1
                continue
            pool, received = set(batch['pool']), batch['received']
            fully_open = {sym for sym, launch in batch['pool'].items()
                          if (launch + sim.STEP - 1) // sim.STEP * sim.STEP + sim.STEP <= close}
            if (not {'BTC'} <= pool <= whitelist or set(received) != fully_open
                    or not all(close <= t <= batch['ready'] for t in received.values())
                    or not spec['registered'] <= batch['universe_received'] <= batch['ready']
                    or sim.entry_at(batch['ready']) != batch['first_entry']
                    or not set(batch['rank']) <= pool - {'BTC'}
                    or len(batch['rank']) != len(set(batch['rank'])) or len(batch['rank']) > TOP_N
                    or batch['rank'] != [r['symbol'] for r in batch['rows']]):
                raise ValueError(f'Нарушена целостность записи {utc(close)}.')
            valid += 1
            if take_signals:
                for row in batch['rows']:
                    if row['decision'] != 'scored':
                        if row['decision'] not in ('no_event', 'warmup'):
                            raise ValueError(f'Неизвестный результат расчёта {utc(close)}.')
                        continue
                    scores = np.asarray(row['scores'])
                    features = np.asarray(row['features'])
                    feature_count = len(fit.FAST) + 3 * len(fit.SUMMARY) + len(fit.STATIC)
                    if (scores.shape != (len(sim.HORIZONS),) or features.shape != (feature_count,)
                            or not np.isfinite(scores).all() or not np.isfinite(features).all()
                            or np.any(np.abs(scores) > 1.) or not np.isfinite(row['beta'])
                            or row['sides'] != np.where(np.abs(scores) > sim.SIGNAL_THRESHOLD,
                                                        np.sign(scores), 0).astype(int).tolist()):
                        raise ValueError(f'Некорректный прогноз в записи {utc(close)}.')
                    signals.append(sim.Signal(close, batch['ready'], row['symbol'], row['beta'], tuple(scores)))
    return dict(expected=expected, observed=valid + errors, valid=valid, errors=errors,
                coverage=valid / expected), signals


class TxtMarket:
    """Читает минутные свечи для воспроизведения решений."""
    def __init__(self, begin, end):
        """Задаёт параметры и начальное состояние."""
        self.begin, self.end = begin, end
        self.sources, self.bars = {}, {}

    @staticmethod
    def version(symbol):
        """Возвращает размер и время изменения источника."""
        stat = u.sym_path(symbol).stat()
        return stat.st_size, stat.st_mtime_ns

    def __call__(self, symbol):
        """Загружает историю указанного инструмента."""
        if symbol not in self.bars:
            try:
                version = self.version(symbol)
                raw = u.parseSym(symbol)
                if self.version(symbol) != version:
                    raise ValueError('TXT изменился во время чтения')
                begin, end = np.searchsorted(raw['timestamp'], [self.begin - 7 * sim.DAY, self.end])
                data = raw[begin:end].copy()
                self.bars[symbol] = sim.MinuteBars(symbol, data)
                self.sources[symbol] = dict(version=version, sha256=sha256(data.tobytes()).hexdigest())
            except (OSError, ValueError) as err:
                raise sim.MarketGap(f'{symbol}: {err}') from err
        return self.bars[symbol]

    def check_versions(self):
        """Проверяет неизменность источников за время расчёта."""
        if any(self.version(sym) != record['version'] for sym, record in self.sources.items()):
            raise ValueError('TXT изменились во время расчёта.')


def shuffled_entries(signals):
    # Для диагностики перемешиваем полные векторы оценок между допустимыми событиями одних суток.
    """Формирует контроль со случайным порядком входов."""
    by_day = defaultdict(list)
    for row in signals:
        by_day[row.close // sim.DAY].append(row)
    rng = np.random.default_rng(sim.SEED)
    for rows in by_day.values():
        for row, i in zip(rows, rng.permutation(len(rows))):
            yield replace(row, scores=rows[i].scores)


def evaluate(spec, signals, market):
    """Сопоставляет прогнозы с исходами и считает метрики."""
    begin, end = spec['begin'], spec['end']
    daily, by_horizon, trades, skips = sim.replay(signals, market, begin, end)
    stress, _, stress_trades, stress_skips = sim.replay(signals, market, begin, end, stress=True, controls=False)
    sensitivity = {block: sim.joint_interval(sim.paired(daily), block) for block in sim.BLOCK_DAYS}
    interval = sensitivity[sim.BLOCK_DAYS[0]]
    dd = sim.drawdown(daily[:, 0])
    stress_net = float(stress[:, 0].mean())
    diagnostic = {}
    try:
        random, _, random_trades, random_skips = sim.replay(
            shuffled_entries(signals), market, begin, end, controls=False)
        diagnostic = dict(net_by_day=random[:, 0].tolist(), fills=len(random_trades), skips=random_skips)
    except sim.MarketGap as err:
        diagnostic['reason'] = str(err)
    return dict(decision=sim.decision(interval, stress_net, dd, True), intervals=sensitivity,
                drawdown=dd, stress_mean=stress_net, mean_by_horizon=by_horizon.mean(0).tolist(),
                columns=['model', 'always_long', 'always_short', 'btc_beta', 'random_side',
                         'stress', *[str(h) for h in sim.HORIZONS]],
                daily=np.column_stack((daily, daily[:, 1:3].mean(axis=1), stress[:, 0], by_horizon)).tolist(),
                trades=trades, skips=skips, stress_fills=len(stress_trades),
                stress_skips=stress_skips, random_entries=diagnostic)


def report(run, spec):
    """Выводит сводку результатов."""
    target = run / 'report.json'
    if target.exists():
        return json.loads(target.read_bytes())
    if live.now_ms() < spec['end']:
        return dict(decision='pending', end=utc(spec['end']), reason='Календарное окно ещё открыто.')
    data_quality, signals = quality(run, spec, take_signals=True)
    if data_quality['coverage'] < sim.MIN_COVERAGE:
        result = dict(decision='open', reason='Меньше 99% предусмотренных решений записано вовремя.')
    else:
        market = TxtMarket(spec['begin'], spec['end'])
        try:
            result = evaluate(spec, signals, market)
            market.check_versions()
        except sim.MarketGap as err:
            return dict(decision='open', reason=str(err), quality=data_quality, report_saved=False)
        result['minute_sources'] = market.sources
    result.update(begin=utc(spec['begin']), end=utc(spec['end']), quality=data_quality,
                  manifest_id=digest(run / 'manifest.json'))
    with staging(run, 'report', (target.name,)) as folder:
        draft = folder / target.name
        draft.write_bytes(json_bytes(result) + b'\n')
        draft.rename(target)
    return result


def probe(spec=None):
    """Проверяет доступность данных до запуска наблюдений."""
    api = live.Bybit()
    api.check_clock()
    pool, _ = api.active_symbols(set(spec['universe']) if spec else {'BTC', 'ETH'})
    close = live.now_ms() // sim.STEP * sim.STEP
    bars, received = api.klines('BTC', close - 2 * sim.STEP, close)
    if not np.array_equal(bars['timestamp'], np.arange(close - 2 * sim.STEP, close, sim.STEP)):
        raise ValueError('Не получены две последние закрытые свечи BTCUSDT.')
    print(f'Bybit · действующих контрактов в списке {len(pool)} · BTC · свечи до {utc(close)} · '
          f'получены {utc(received)}', flush=True)


def main():
    """Запускает команду с аргументами терминала."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('register', 'status', 'collect', 'report', 'probe'))
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--dataset', type=Path, default=ACTIVE_DATASET)
    parser.add_argument('--research', type=Path, help='Каталог подбора LogReg на текущем снимке для регистрации')
    parser.add_argument('--start', type=lambda value: int(datetime.strptime(value, '%Y-%m-%d')
                                                           .replace(tzinfo=timezone.utc).timestamp() * 1000))
    args = parser.parse_args()
    if args.action == 'register' and args.research is None:
        parser.error('Для register укажите каталог подбора LogReg через --research')
    run = args.run.resolve()
    try:
        if args.action != 'register' and (run / 'manifest.json').is_file():
            saved = load(run, check_code=False)
            if saved['code'] != code_ids():
                raise SystemExit(run_archived(run, saved, args.action))
        if args.action == 'register':
            spec = register(run, args.dataset.resolve(), args.research.resolve(), args.start)
            print(f"Зарегистрирован · {utc(spec['begin'])} … {utc(spec['end'])} · {spec['days']} дней · {run}")
        elif args.action == 'probe':
            probe(load(run) if run.exists() else None)
        else:
            spec = load(run, check_code=args.action != 'status')
            if args.action == 'collect':
                collect(run, spec)
            elif args.action == 'report':
                result = report(run, spec)
                print(json.dumps({k: result[k] for k in ('decision', 'reason', 'end', 'quality') if k in result},
                                 ensure_ascii=False))
            else:
                stats, _ = quality(run, spec)
                print(json.dumps(dict(begin=utc(spec['begin']), end=utc(spec['end']),
                                      days=spec['days'], **stats), ensure_ascii=False))
    except (OSError, ValueError, KeyError, sqlite3.Error) as err:
        parser.exit(1, f'{err}\n')
    except KeyboardInterrupt:
        parser.exit(130, 'Сбор остановлен. Журнал сохранён.\n')


if __name__ == '__main__':
    main()
