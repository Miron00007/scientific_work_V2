"""Покрытие действующего проспективного эксперимента."""
import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

from paths import ARTIFACTS_DIR


def coverage_budget(expected, due, valid_due, minimum):
    """Оценивает запас допустимых пропусков наблюдений."""
    if not 0 <= valid_due <= due <= expected or expected <= 0 or not 0 < minimum <= 1:
        raise ValueError('Некорректный календарь покрытия.')
    required = ceil(expected * Fraction(str(minimum)))
    missed = due - valid_due
    remaining = expected - required - missed
    return dict(required=required, due=due, valid_due=valid_due, missed_due=missed,
                remaining_allowance=remaining, max_coverage=(expected - missed) / expected,
                possible=remaining >= 0)


def journal_status(run, now_ms, validated_status):
    """Сверяет записи и подробный отчёт с проверенным статусом архивного протокола."""
    manifest = (run / 'manifest.json').read_bytes()
    spec = json.loads(manifest)
    begin, last = spec['begin'], spec['last_signal']
    step, deadline, min_coverage = (spec['rules'][key] for key in ('step', 'deadline', 'min_coverage'))
    if not (0 <= begin <= last and 0 <= deadline < step and begin % step == last % step == 0):
        raise ValueError('Некорректное расписание в манифесте.')
    expected = (last - begin) // step + 1

    db_path = (run / 'signals.sqlite').resolve().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(db_path, uri=True)) as db:
        for _ in range(3):
            version, = db.execute('PRAGMA data_version').fetchone()
            checked = validated_status()
            now = now_ms() if callable(now_ms) else now_ms
            started = min(expected, max(0, (now - begin) // step + 1))
            # Решение принимается вплоть до момента close + deadline включительно.
            due = min(expected, max(0, (now - begin - deadline - 1) // step + 1))
            if db.execute('SELECT id FROM protocol').fetchall() != [(sha256(manifest).hexdigest(),)]:
                raise ValueError('Журнал относится к другому манифесту.')
            valid = observed = valid_due = invalid_open = 0
            last_valid = None
            reasons = Counter()
            for close, payload in db.execute('SELECT close, payload FROM batches ORDER BY close'):
                observed += 1
                batch = json.loads(payload)
                expired = close < begin + due * step
                errors = batch['errors']
                if errors or not close <= batch['ready'] <= min(close + deadline, now):
                    reasons.update(errors.keys() if errors else ('deadline_or_clock',))
                    invalid_open += not expired
                else:
                    valid += 1
                    valid_due += expired
                    last_valid = close
            if (version,) == db.execute('PRAGMA data_version').fetchone():
                break
        else:
            raise ValueError('Журнал меняется во время расчёта. Повторите проверку покрытия.')
    stats = dict(expected=expected, observed=observed, valid=valid, errors=observed - valid)
    if any(checked[key] != value for key, value in stats.items()):
        raise ValueError('Подробности журнала расходятся с проверенным статусом протокола.')
    budget = coverage_budget(expected, due + invalid_open, valid_due, min_coverage)
    budget.update(due=due, missed_due=due - valid_due, invalid_open=invalid_open)
    index = expected - budget['required'] + valid
    latest_if_silent = begin + index * step + deadline if index < expected and budget['possible'] else None
    return dict(**stats, **budget, future=expected - started, open=started - due,
                min_coverage=min_coverage, last_valid_ms=last_valid,
                latest_if_silent_ms=latest_if_silent, errors_by_source=dict(reasons))


def utc(stamp):
    """Форматирует момент времени в UTC."""
    return datetime.fromtimestamp(stamp / 1000, timezone.utc).isoformat() if stamp is not None else None


def main():
    """Запускает команду с аргументами терминала."""
    parser = argparse.ArgumentParser(description='Бюджет пропусков зарегистрированной проверки.')
    parser.add_argument('--run', type=Path, default=ARTIFACTS_DIR / 'prospective' / 'logreg-price-volume')
    run = parser.parse_args().run.resolve()

    def archived_status():
        """Запрашивает состояние по архивным правилам серии."""
        runner = Path(__file__).resolve().parents[1] / 'run.py'
        result = subprocess.run([sys.executable, '-B', str(runner), 'prospective', 'status', '--run', str(run)],
                                encoding='utf8', env={**os.environ, 'PYTHONIOENCODING': 'utf-8'},
                                capture_output=True, check=False)
        if result.returncode:
            raise ValueError(result.stderr.strip() or result.stdout.strip())
        return json.loads(result.stdout)

    try:
        report = journal_status(run, lambda: time.time_ns() // 1_000_000, archived_status)
    except (OSError, sqlite3.Error, ValueError, KeyError) as err:
        parser.exit(1, f'{err}\n')
    print(json.dumps({**report, 'last_valid_utc': utc(report['last_valid_ms']),
                      'latest_if_silent_utc': utc(report['latest_if_silent_ms'])}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
