"""Сверка рабочего датасета с TXT."""
import argparse
from datetime import date, datetime, timedelta, timezone

import h5py
import numpy as np

import datasets as ds
from workflow import require_dataset
import features as u
from presentation import progress

MSK = timezone(timedelta(hours=3))
DAY = 86_400_000


def last_txt_ms(path):
    """Возвращает время последней записи TXT в миллисекундах UTC."""
    with path.open('rb') as stream:
        stream.seek(0, 2)
        stream.seek(max(0, stream.tell() - 4096))
        line = stream.read().rstrip().splitlines()[-1].split()
    stamp = b' '.join(line[:2]).decode('ascii')
    return int(datetime.strptime(stamp, '%Y.%m.%d %H:%M:%S').replace(tzinfo=MSK).timestamp()) * 1000


def check_cache(store, full):
    """Сверяет кеш свечей с файлами источников."""
    mismatches = []
    names = ds.load_symbols(store.filename)
    for sym in progress(names, desc='Сверка TXT и HDF5', unit='монет'):
        group = store[sym]['1min']
        try:
            lag = last_txt_ms(u.sym_path(sym)) - int(group['timestamp'][-1])
            if lag:
                mismatches.append(f'{sym}: TXT minus HDF5 = {lag / 60000:g} minutes')
            if full:
                raw = u.parseSym(sym)
                for key in raw.dtype.names:
                    stored = group[key]
                    if not np.array_equal(raw[key].astype(stored.dtype), stored[:], equal_nan=True):
                        mismatches.append(f'{sym}: {key} differs')
        except (OSError, ValueError, IndexError, KeyError) as exc:
            mismatches.append(f'{sym}: {exc}')
    scope = 'все минутные колонки' if full else 'последняя минута'
    print(f'=== Сверка TXT и HDF5 · {scope} ===')
    print(f'Инструментов {len(names)} · расхождений {len(mismatches)}')
    for message in mismatches:
        print(' ', message)
    return mismatches


def main():
    """Запускает команду с аргументами терминала."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true', help='Сверять все минутные колонки с TXT')
    parser.add_argument('--day', type=date.fromisoformat, help='Показать дневной рейтинг на дату UTC')
    args = parser.parse_args()
    try:
        filename = require_dataset()
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')
    with h5py.File(filename, 'r') as f:
        mismatches = check_cache(f, args.full)
        day = ((args.day - date(1970, 1, 1)).days if args.day
               else int(f['BTC/1min/timestamp'][-1]) // DAY)
        universe = ds.load_universe(f.filename, top_n=15)
        rows = np.sort(universe[universe['day'] == day], order='rank')
        print(f'Рейтинг на {date(1970, 1, 1) + timedelta(days=day)} UTC · '
              + (', '.join(s + 'USDT' for s in rows['sym']) or 'данных нет'))
    return int(bool(mismatches))


if __name__ == '__main__':
    raise SystemExit(main())
