"""Локальный интерфейс моделей V2. Данные и веса остаются на компьютере."""
import argparse
from collections import OrderedDict
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from pickle import UnpicklingError
from urllib.request import urlopen
import webbrowser

import torch

from execution import DAY
from experiments.protocol import UsedWindow, project_calendar, protected_start
from paths import ACTIVE_DATASET, ARTIFACTS_DIR
from uuid import uuid4

import inputs
import trading as tr
import learning
import backtest

WEB = Path(__file__).with_name('web')
ASSETS = {'/': ('index.html', 'text/html'), '/app.js': ('app.js', 'text/javascript'),
          '/compare.js': ('compare.js', 'text/javascript'),
          '/style.css': ('style.css', 'text/css')}


class Studio:
    def __init__(self, source=ACTIVE_DATASET, folder=ARTIFACTS_DIR / 'lab'):
        self.source, self.folder = source, folder
        self.lock = Lock()
        self.job = self.error = None
        self.cache = OrderedDict()
        self.results = OrderedDict()
        self.matrix = {}
        self.cancel = Event()
        self.read_lock = Lock()
        self.eval_lock = Lock()
        self.favorites = {}
        self.skipped = []
        self.records = {}
        self.symbols = []
        self.config = self.test = None
        if not source.is_file():
            self.error = 'Снимок data_v2.h5 не найден. Подготовьте данные по инструкции в README.'
            return
        try:
            self.version = self.file_version()
            self.symbols, self.fingerprint = tr.catalog(source)
            self.config, self.test = tr.defaults(self.symbols)
            self.refresh()
            self.load_matrix()
            self.load_favorites()
        except (OSError, ValueError, KeyError, RuntimeError) as err:
            self.error = f'Не удалось открыть историю. {err}'

    def refresh(self):
        # Веса публикуются одним rename. Видны и модели, обученные отдельным процессом.
        with self.read_lock:
            for path in sorted(self.folder.glob('market-*.pt')):
                if path.stem in self.records or path.name in self.skipped:
                    continue
                try:
                    record = torch.load(path, map_location='cpu', weights_only=True)['record']
                    if path.stem != record['id']:
                        raise ValueError('Неверный идентификатор')
                    tr.validate(record['config'], record['test'], self.symbols)
                    if record['meta']['horizons'] != tr.HORIZONS:
                        raise ValueError('Неверные горизонты')
                    self.records = {path.stem: record, **self.records}
                except (OSError, EOFError, RuntimeError, KeyError, TypeError, ValueError, UnpicklingError):
                    self.skipped.append(path.name)

    def file_version(self):
        stat = self.source.stat()
        return stat.st_size, stat.st_mtime_ns

    def load_matrix(self):
        """Для быстрого открытия достаточно одной итоговой таблицы на стандартных условиях."""
        code = sha256()
        for file in ('studio', 'backtest', 'portfolio', 'learning', 'models', 'trading', 'features', 'inputs', 'tabular'):
            code.update(Path(__file__).with_name(file+'.py').read_bytes())
        self.signature = [self.fingerprint, *self.version, code.hexdigest(), self.test]
        try:
            data = json.loads((self.folder / 'comparison.json').read_bytes())
            if data['signature'] == self.signature and isinstance(data['matrix'], dict):
                self.matrix = data['matrix']
        except (OSError, KeyError, TypeError, ValueError):
            pass

    def write_json(self, filename, data):
        self.folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.folder) as temp:
            path = Path(temp) / filename
            path.write_text(json.dumps(data, allow_nan=False, ensure_ascii=False), encoding='utf8')
            path.replace(self.folder / filename)

    def load_favorites(self):
        path = self.folder / 'favorites.json'
        if path.exists():
            saved = json.loads(path.read_bytes())
            self.favorites = {k:v for k,v in saved.items() if k in self.records}

    def favorite(self, key, name, test):
        if key not in self.records or not isinstance(name, str) or len(name.strip()) > 64:
            raise ValueError('Выберите модель и укажите имя до 64 знаков.')
        with self.read_lock:
            updated = self.favorites.copy()
            if name.strip():
                self.verify_test(self.records[key], test)
                updated[key] = dict(name=name.strip(), test=test)
            else:
                updated.pop(key, None)
            self.write_json('favorites.json', updated)
            self.favorites = updated
        return dict(favorites=updated)

    def weight_version(self, key):
        stat = (self.folder / (key + '.pt')).stat()
        return [stat.st_size, stat.st_mtime_ns]

    def state(self):
        if not self.error:
            self.refresh()
        results = {k:v['results'] for k,v in self.matrix.copy().items()
                   if k in self.records and self.weight_version(k) == v['version']}
        presets = {'Базовые': inputs.BASE, 'Расширенные': inputs.CORE, 'Циклы цены': list(inputs.PRICE_CYCLE)}
        return dict(symbols=self.symbols, features=inputs.FEATURES, groups=inputs.GROUPS,
                    help=inputs.HELP, presets=presets, architectures=tr.ARCHITECTURES,
                    config=self.config, test=self.test, models=list(self.records.values()),
                    horizons=tr.HORIZONS, matrix=results, favorites=self.favorites,
                    job=self.job, error=self.error, skipped=self.skipped)

    def verify(self, config, test):
        if self.error:
            raise ValueError(self.error)
        tr.validate(config, test, self.symbols)
        if self.version != self.file_version():
            raise ValueError('Снимок изменён. Перезапустите V2.')
        if tr.midnight(test['end']) + DAY > protected_start(self.source)[0]:
            raise ValueError('Проверка пересекает защищённый период.')

    def observe(self, key, period, kind):
        use = UsedWindow(tr.midnight(period['start']), tr.midnight(period['end']) + DAY,
                         kind, 'studio/' + key, {'dataset_id': self.fingerprint})
        project_calendar().observe([use], enforce_pending=True)

    def package(self, key):
        record = self.records[key]
        if record['meta']['fingerprint'] != self.fingerprint:
            raise ValueError('Модель относится к другому снимку.')
        package = torch.load(self.folder / (key + '.pt'), map_location='cpu', weights_only=True)
        if package['record'] != record:
            raise ValueError('Пакет модели изменился. Перезапустите V2.')
        return package

    def train(self, config, test, architectures, timeframes, feature_sets):
        self.verify(config, test)
        for items, valid in ((architectures, tr.ARCHITECTURES), (timeframes, (1, 5))):
            if (not isinstance(items, list) or not items or len(set(items)) != len(items)
                    or any(k not in valid for k in items)):
                raise ValueError('Проверьте архитектуры и интервалы свечей.')
        if not isinstance(feature_sets, list) or not 1 <= len(feature_sets) <= 3:
            raise ValueError('Укажите от одного до трёх наборов входов.')
        batches = []
        seen, names = set(), set()
        for item in feature_sets:
            title, features = item['name'].strip(), item['features']
            if not 1 <= len(title) <= 32 or title in names or frozenset(features) in seen:
                raise ValueError('Нужны разные имена и составы наборов входов.')
            names.add(title)
            seen.add(frozenset(features))
            for tf in timeframes:
                group = []
                for arch in architectures:
                    name = config['name'] if len(architectures) == 1 else arch
                    if len(feature_sets) > 1:
                        name = name[:45-len(title)] + ' · ' + title
                    cfg = tr.settings(dict(config, name=name, architecture=arch, features=features), tf)
                    tr.validate(cfg, test, self.symbols)
                    group.append(cfg)
                batches.append(group)
        return self.start(batches, test)

    def adapt(self, key, symbol, days, epochs, lr, test):
        if key not in self.records or not symbol:
            raise ValueError('Выберите модель рынка и монету.')
        base = self.records[key]['config']
        cfg = dict(base, adapt=symbol, adaptDays=days, adaptEpochs=epochs, adaptLr=lr)
        self.verify(cfg, test)
        return self.start([[cfg]], test, key)

    def start(self, batches, test, parent=None):
        if not self.lock.acquire(blocking=False):
            raise ValueError('Дождитесь завершения текущего обучения.')
        try:
            self.cancel.clear()
            self.job = dict(busy=True, progress=0, message='Подготовка', error=None, id=None,
                            total=sum(map(len, batches)), completed=0, test=test, matrix={}, series=uuid4().hex)
            Thread(target=self._train, args=(batches, test, parent)).start()
        except Exception:
            self.lock.release()
            raise
        return dict(ok=True)

    def _train(self, batches, test, parent):
        def report(message, fraction):
            if self.cancel.is_set():
                raise InterruptedError('Обучение остановлено. Готовые модели сохранены.')
            progress = (self.job['completed'] + fraction) / self.job['total']
            self.job = dict(self.job, message=message, progress=progress)

        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            if not parent:
                self.observe('market', batches[0][0], 'training')
            for group in batches:
                with TemporaryDirectory(dir=self.folder) as temp:
                    if not parent:
                        data = learning.prepare(self.source, self.symbols, group[0], temp,
                                                lambda msg,p: report(msg, p*.15))
                    for cfg in group:
                        def stage(msg, fraction):
                            report(f"{cfg['name']} · {cfg['timeframe']} мин · {msg}", .15+.75*fraction)

                        stage('Подготовка', 0)
                        if parent:
                            package = self.package(parent)
                            weights, meta = package['weights'], package['record']['meta']
                        else:
                            weights, meta = learning.fit(self.source, cfg, self.fingerprint, data, stage)
                        tuned = None
                        if cfg['adapt']:
                            last = tr.midnight(test['start']) - DAY
                            period = dict(start=max(cfg['start'], tr.iso(last-cfg['adaptDays']*DAY)),
                                          end=tr.iso(last-DAY))
                            self.observe('adapt/'+cfg['adapt'], period, 'training')
                            tuned, meta = learning.adapt(self.source, cfg, self.symbols, weights, meta, test,
                                                         self.folder, lambda msg,p: stage(cfg['adapt']+' · '+msg, p))
                            meta['parent'] = parent
                        self.verify(cfg, test)
                        stage('Проверка на истории', 1)
                        key = learning.save(self.folder, cfg, test, weights, meta, tuned, self.job['series'])['id']
                        self.refresh()
                        results = self.evaluate(key, test)['results']
                        self.job = dict(self.job, id=key, completed=self.job['completed']+1,
                                        matrix={**self.job['matrix'], key:results})
            self.job = dict(self.job, busy=False, progress=1, message='Готово')
        except Exception as err:
            self.job = dict(self.job, busy=False, message='Расчёт прерван', error=str(err))
        finally:
            self.lock.release()

    def verify_test(self, record, test):
        self.verify(record['config'], test)
        if record['meta']['fingerprint'] != self.fingerprint:
            raise ValueError('Модель относится к другому снимку.')
        if record['config']['adapt']:
            if tr.midnight(record['meta']['adaptation']['end']) + 2*DAY > tr.midnight(test['start']):
                raise ValueError('Период пересекается с дообучением.')

    def evaluate(self, key, test, horizon=None):
        if key not in self.records:
            raise ValueError('Выберите сохранённую модель.')
        with self.eval_lock:
            self.verify_test(self.records[key], test)
            version = self.weight_version(key)
            if horizon is None and test == self.test and key in self.matrix:
                row = self.matrix[key]
                if row['version'] == version:
                    return dict(results=row['results'])
            scenario = (key, str(version), tuple(sorted(test.items())))
            if horizon is None and scenario in self.results:
                return self.results[scenario]
            identity = (key, str(version), test['start'], test['end'], test['symbol'])
            if identity not in self.cache:
                self.observe(key, test, 'development')
                data = backtest.predict(self.source, self.symbols, test,
                                        self.package(key), self.folder)
                if self.version != self.file_version():
                    raise ValueError('Снимок изменился во время проверки.')
                self.cache[identity] = data
                def size():
                    return sum(x.nbytes for d in self.cache.values() for x in d.values() if hasattr(x, 'nbytes'))
                while len(self.cache) > 1 and size() > 700*1024**2:
                    self.cache.popitem(last=False)
            self.cache.move_to_end(identity)
            data = self.cache[identity]
            if horizon is not None:
                return backtest.replay(data, horizon, test)
            result = {h: backtest.replay(data, h, test)['stats'] for h in data['horizons']}
            if test == self.test:
                self.matrix[key] = dict(version=version, results=result)
                self.write_json('comparison.json', dict(signature=self.signature, matrix=self.matrix))
            self.results[scenario] = dict(results=result)
            if len(self.results) > 128:
                self.results.popitem(last=False)
            return self.results[scenario]

    def candles(self, symbol, entry, exit):
        if self.error or self.file_version() != self.version or exit >= protected_start(self.source)[0]:
            raise ValueError('Минуты вне доступного периода.')
        return backtest.candles(self.source, self.symbols, symbol, entry, exit)


class Handler(BaseHTTPRequestHandler):
    def send(self, code, payload, mime='application/json'):
        if not isinstance(payload, bytes):
            payload = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()
        self.send_response(code)
        self.send_header('Content-Type', mime + '; charset=utf-8')
        self.send_header('Content-Length', str(len(payload)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.headers.get('Host') != self.server.address:
            return self.send(403, dict(error='Используйте локальный адрес V2.'))
        if self.path == '/api/state':
            return self.send(200, self.server.studio.state())
        if self.path in ASSETS:
            name, mime = ASSETS[self.path]
            return self.send(200, (WEB/name).read_bytes(), mime)
        self.send(404, dict(error='Страница не найдена.'))

    def do_POST(self):
        if (self.headers.get('Host') != self.server.address or self.headers.get('X-V2') != '1'
                or self.headers.get('Origin', self.server.url) != self.server.url):
            return self.send(403, dict(error='Запрос разрешён только из V2.'))
        try:
            size = int(self.headers.get('Content-Length', 0))
            if not 0 < size <= 16384 or self.headers.get_content_type() != 'application/json':
                raise ValueError('Ожидался JSON с настройками модели.')
            body = json.loads(self.rfile.read(size))
            app = self.server.studio
            if self.path == '/api/train':
                result = app.train(body['config'], body['test'], body['architectures'],
                                   body['timeframes'], body['featureSets'])
            elif self.path == '/api/favorite':
                result = app.favorite(body['id'], body['name'], body['test'])
            elif self.path == '/api/adapt':
                result = app.adapt(body['id'], body['symbol'], body['days'], body['epochs'], body['lr'], body['test'])
            elif self.path == '/api/cancel':
                app.cancel.set()
                result = dict(ok=True)
            elif self.path == '/api/test':
                result = app.evaluate(body['id'], body['test'])
            elif self.path == '/api/detail':
                result = app.evaluate(body['id'], body['test'], body['horizon'])
            elif self.path == '/api/candles':
                result = app.candles(body['symbol'], body['entry'], body['exit'])
            else:
                return self.send(404, dict(error='Неизвестный запрос.'))
            self.send(200, result)
        except (KeyError, TypeError, ValueError, OverflowError) as err:
            self.send(400, dict(error=str(err)))
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            return
        except Exception as err:
            self.send(500, dict(error=f'Не удалось выполнить расчёт. {err}'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8787)
    parser.add_argument('--open', action='store_true', help='Открыть в браузере')
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.open:
        url = f'http://127.0.0.1:{args.port}'
        try:
            with urlopen(url + '/api/state', timeout=1) as response:
                if 'architectures' in json.load(response):
                    webbrowser.open(url)
                    return
        except (OSError, ValueError):
            pass
    with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as server:
        server.address = f'127.0.0.1:{server.server_port}'
        server.url = 'http://' + server.address
        server.studio = Studio()
        print('V2 ·', server.url, flush=True)
        if args.open:
            webbrowser.open(server.url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()


