"""Календарь использованных данных и резервирование окон независимой проверки."""
import argparse
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import time

import datasets as ds
from paths import ARTIFACTS_DIR, RESEARCH_DIR, STUDIES_DIR

CALENDAR = ARTIFACTS_DIR / 'protocols' / 'used_windows.sqlite'
HISTORICAL = Path(__file__).with_name('historical_windows.json')


def overlaps(begin_ms, end_ms, used):
    """Проверяет пересечение полуоткрытых интервалов."""
    if type(begin_ms) is not int or type(end_ms) is not int or not 0 <= begin_ms < end_ms:
        raise ValueError('Нужны возрастающие границы окна в UTC мс.')
    return any(begin_ms < end and start < end_ms for start, end in used)


class WindowUsed(ValueError):
    """Сообщает о повторном использовании периода проверки."""
    pass


@dataclass(frozen=True)
class UsedWindow:
    """Описывает назначение периода и источник записи."""
    begin: int
    end: int
    kind: str
    source: str
    metadata: dict


class Calendar:
    """Хранит историю использования дат и резервы проверок в SQLite."""
    def __init__(self, path):
        """Задаёт путь к журналу."""
        self.path = Path(path)

    @contextmanager
    def connect(self):
        """Открывает базу наблюдений."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute('''CREATE TABLE IF NOT EXISTS windows (
                owner TEXT PRIMARY KEY, begin INTEGER NOT NULL, end INTEGER NOT NULL,
                kind TEXT NOT NULL, state TEXT NOT NULL, source TEXT NOT NULL,
                opened_ms INTEGER NOT NULL, metadata TEXT NOT NULL)''')
            yield db

    def observe(self, uses, *, enforce_pending=False):
        """Регистрирует использование интервалов для исследования."""
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            for use in uses:
                overlaps(use.begin, use.end, ())
                if enforce_pending:
                    row = db.execute("""SELECT source FROM windows WHERE kind='confirmation'
                        AND state='reserved' AND begin < ? AND end > ? LIMIT 1""",
                                     (use.end, use.begin)).fetchone()
                    if row is not None:
                        raise WindowUsed(f'Период пересекается с зарезервированной проверкой · {row["source"]}')
                owner = f'{use.kind}:{use.source}:{use.begin}:{use.end}'
                db.execute('''INSERT INTO windows VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(owner) DO UPDATE SET metadata=excluded.metadata''',
                           (owner, use.begin, use.end, use.kind, 'complete', use.source,
                            time.time_ns() // 1_000_000, json.dumps(use.metadata, sort_keys=True)))

    def reserve(self, begin, end, owner, metadata, *, diagnostic=False):
        """Закрепляет проверку за запуском с указанными параметрами."""
        overlaps(begin, end, ())
        payload = json.dumps(metadata, sort_keys=True, allow_nan=False)
        kind = 'diagnostic' if diagnostic else 'confirmation'
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            earlier = db.execute('SELECT * FROM windows WHERE owner=?', (owner,)).fetchone()
            if earlier is not None:
                saved = tuple(earlier[key] for key in ('begin', 'end', 'kind', 'metadata'))
                if saved == (begin, end, kind, payload):
                    return earlier['state']
                raise WindowUsed(f'Календарь уже привязан к другой версии запуска · {owner}')
            conflict = db.execute(
                """SELECT begin, end, source FROM windows WHERE begin < ? AND end > ?
                AND (? = 'confirmation' OR (kind='confirmation' AND state='reserved'))
                ORDER BY CASE kind WHEN 'historical_test' THEN 0 ELSE 1 END, begin, source LIMIT 1""",
                (end, begin, kind)).fetchone()
            if conflict is not None:
                start, stop, source = conflict
                raise WindowUsed(f'Окно уже использовано или зарезервировано · {utc(start)} — {utc(stop)} · {source}')
            db.execute('INSERT INTO windows VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
                       (owner, begin, end, kind, 'reserved', owner, time.time_ns() // 1_000_000, payload))
            return 'reserved'

    def complete(self, owner):
        """Отмечает завершение зарезервированной проверки."""
        with self.connect() as db:
            result = db.execute("UPDATE windows SET state='complete' WHERE owner=?", (owner,))
            if result.rowcount != 1:
                raise ValueError(f'В календаре нет запуска {owner}')

    def records(self):
        """Читает историю использования периодов."""
        with self.connect() as db:
            return [dict(row) | {'metadata': json.loads(row['metadata'])}
                    for row in db.execute('SELECT * FROM windows ORDER BY begin, end, source')]


def protected_start(source):
    """Находит начало защищённого периода по снимку, журналу и резервам."""

    current = [int(row['va_beg']) for row in ds.load_splits(source) if int(row['fold']) == 4]
    evidence = [{'source': Path(source).name, 'start': start} for start in current]
    evidence.extend(dict(source=row['source'], start=row['metadata'].get('validation_begin_ms', row['begin']))
                    for row in project_calendar().records() if row['kind'] in ('historical_test', 'confirmation'))
    reports = (*RESEARCH_DIR.glob('*/settings.json'), *STUDIES_DIR.glob('*/research/*/settings.json'))
    for path in sorted(reports):
        settings = json.loads(path.read_bytes())
        if settings.get('dataset_schema') != ds.SCHEMA_VERSION:
            continue
        reserved = settings.get('reserved_fold')
        if reserved and reserved['fold'] == 4:
            evidence.append({'source': str(path), 'start': int(reserved['va_beg'])})
    if not evidence:
        raise ValueError('Не найдены границы уже проверенного фолда 4.')
    return min(x['start'] for x in evidence), evidence


def project_calendar():
    """Дополняет календарь историческими записями и регистрациями."""
    calendar = Calendar(CALENDAR)
    uses = [UsedWindow(**row) for row in json.loads(HISTORICAL.read_bytes())]
    for path in sorted(ARTIFACTS_DIR.glob('prospective/*/manifest.json')):
        spec = json.loads(path.read_bytes())
        if train := spec.get('training'):
            uses.append(UsedWindow(train['begin'], train['end'], 'training',
                                   path.relative_to(ARTIFACTS_DIR.parent).as_posix(),
                                   {'dataset_id': train['dataset_id'], 'model': spec['model']}))
    calendar.observe(uses)
    return calendar


@contextmanager
def lock_run(directory):
    """При сбое процесса блокировка снимается. Резервирование окна сохраняется в SQLite."""
    with (directory / '.run.lock').open('a+b') as handle:
        try:
            if os.name == 'nt':
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as err:
            raise WindowUsed(f'Запуск уже выполняется · {directory}') from err
        yield


def utc(stamp):
    """Форматирует момент времени в UTC."""
    return datetime.fromtimestamp(stamp / 1000, timezone.utc).isoformat()


def main():
    """Запускает команду с аргументами терминала."""
    parser = argparse.ArgumentParser(description='Просмотр календаря использованных периодов.')
    parser.parse_args()
    for row in project_calendar().records():
        print(json.dumps(dict(**row, begin_utc=utc(row['begin']), end_utc=utc(row['end'])),
                         ensure_ascii=False))


if __name__ == '__main__':
    main()
