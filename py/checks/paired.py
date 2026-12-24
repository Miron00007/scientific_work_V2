"""Экспорт серии на общих условиях в CSV. Не включает исходные котировки и веса."""
import argparse
import csv
import sys


def collect(state, series, evaluate):
    if state['error']:
        raise ValueError(state['error'])
    rows = []
    for record in state['models']:
        key = record['id']
        if record['series'] not in series:
            continue
        cfg, meta = record['config'], record['meta']
        result = state['matrix'].get(key) or evaluate(key)
        for i, h in enumerate(state['horizons']):
            metrics = result[str(h)] if str(h) in result else result[h]
            rows.append(dict(model=cfg['architecture'], minutes=cfg['timeframe'], horizon=h,
                             inputs=len(cfg['features']), history=cfg['history'], step=cfg['step'],
                             train=meta['samples'], validation=meta['validation'],
                             calibration=meta['calibration'], epochs=len(meta['losses']),
                             bestEpoch=meta['bestEpoch'], temperature=meta['temperature'][i],
                             **metrics, series=record['series'], id=key))
    if not rows:
        raise ValueError('В выбранных сериях нет весов.')
    return sorted(rows, key=lambda x: (x['series'], x['model'], x['minutes'], x['horizon'], x['id']))


def write_csv(rows, stream):
    writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({k:round(v, 8) if isinstance(v, float) else v for k,v in row.items()})


def main():
    import torch
    from studio import Studio

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('series', nargs='+')
    opts = parser.parse_args()
    torch.set_num_threads(2)
    app = Studio()
    app.verify(None, app.test)
    rows = collect(app.state(), set(opts.series), lambda key: app.evaluate(key, app.test)['results'])
    write_csv(rows, sys.stdout)


if __name__ == '__main__':
    main()
