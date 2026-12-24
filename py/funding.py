"""Сохраняет исторические выплаты funding по линейным контрактам Bybit за период датасета."""
import argparse
import json
from math import isfinite
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlencode
from urllib.request import urlopen

import h5py
from datasets import check_schema
from paths import ACTIVE_DATASET


def cache_prefix(dataset):
    """Задаёт префикс файлов ставок для снимка."""
    return f'{Path(dataset).stem}.funding_fold_'


def cache_files(dataset):
    """Находит локальные файлы ставок финансирования."""
    dataset = Path(dataset)
    return sorted(dataset.parent.glob(f'{cache_prefix(dataset)}*.json'))


def fetch(symbol, begin, end):
    """Загружает историю ставок финансирования."""
    values = {}
    cursor = end
    while cursor >= begin:
        query = urlencode(dict(category='linear', symbol=symbol, startTime=begin,
                               endTime=cursor, limit=200))
        for attempt in range(3):
            try:
                with urlopen('https://api.bybit.com/v5/market/funding/history?' + query, timeout=15) as response:
                    body = json.load(response)
                if body['retCode']:
                    raise ValueError(body['retMsg'])
                break
            except (OSError, ValueError):
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        page = body['result']['list']
        if not page:
            break
        times = []
        for row in page:
            ts = int(row['fundingRateTimestamp'])
            if not begin <= ts <= cursor or row['symbol'] != symbol:
                raise ValueError(f'{symbol}: inconsistent page')
            rate = float(row['fundingRate'])
            if not isfinite(rate):
                raise ValueError(f'{symbol}: invalid funding rate')
            values[ts] = rate
            times.append(ts)
        cursor = min(times) - 1
    return sorted(values.items())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, default=ACTIVE_DATASET)
    parser.add_argument('--fold', type=int, default=4)
    args = parser.parse_args()
    with h5py.File(args.dataset, 'r') as f:
        check_schema(f)
        splits = f['_meta/splits'][:]
        r = splits[splits['fold'] == args.fold][0]
        begin, end = int(r['va_beg']), int(r['te_end'])
        symbols = [s.decode() for s in f['_meta/symbols'][:] if s != b'BTC']
    result = dict(begin=begin, end=end, rates={})
    for sym in symbols:
        try:
            rates = fetch(sym + 'USDT', begin, end)
            if rates:
                result['rates'][sym] = rates
        except (OSError, ValueError) as err:
            print(f'{sym}: {err}', flush=True)
    target = args.dataset.with_name(f'{cache_prefix(args.dataset)}{args.fold}.json')
    if result['rates']:
        temp = None
        try:
            with NamedTemporaryFile(mode='w', encoding='utf8', delete=False, dir=target.parent) as tmp:
                temp = Path(tmp.name)
                json.dump(result, tmp, separators=(',', ':'))
            temp.replace(target)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
    print(f"Funding: {len(result['rates'])}/{len(symbols)} instruments, {begin}..{end}")
