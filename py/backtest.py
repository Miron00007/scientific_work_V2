"""Входы и исполнение на отложенной истории. Торговые правила не участвуют в обучении."""
from tempfile import TemporaryFile

import h5py
import numpy as np
import torch

from execution import DAY, MIN
from learning import build, tensors, prediction
from models import TABLES
from portfolio import evaluate
import trading as tr


@torch.inference_mode()
def predict(source, symbols, test, package, tempdir):
    """Один набор калиброванных прогнозов для любых условий сделки на том же интервале."""
    begin, end = tr.midnight(test['start']), tr.midnight(test['end']) + DAY
    record = package['record']
    cfg, meta = record['config'], record['meta']
    step, hs = cfg['step'] * MIN, meta['horizons']
    stride = cfg['step'] // cfg['timeframe']
    table = cfg['architecture'] in TABLES
    device = 'cuda' if not table and torch.cuda.is_available() else 'cpu'
    if not table:
        network = build(cfg).to(device).eval()
        network.load_state_dict(package['weights'])
    intervals = list(tr.periods(symbols, test, cfg))
    if not intervals:
        raise ValueError('У выбранного контракта нет истории в этом периоде.')
    names = [s for s, _, _ in intervals]
    times = np.arange(begin+MIN, end, step, dtype=np.int64)
    shape = (len(times), len(names))
    prices = np.full(shape, np.nan, dtype='f')
    liquid = np.zeros(shape, dtype=bool)
    size = (len(hs), *shape, 3)
    if np.prod(size)*4 > 128*1024**2:
        with TemporaryFile(dir=tempdir) as f:
            prob = np.memmap(f, mode='w+', shape=size, dtype='f')
    else:
        prob = np.zeros(size, dtype='f')
    with h5py.File(source, 'r') as store:
        for j, (name, left, right) in enumerate(intervals):
            first = (left-begin)//step
            p, ok, raw = tr.market(store, name, cfg, left, right)
            personal = cfg['adapt'] == name
            weights = package['adapted'] if personal else package['weights']
            if personal and not table:
                network.load_state_dict(weights)
            model = weights if table else network
            calibration = meta['adaptation'] if personal else meta
            temp = torch.tensor(calibration['temperature'], device=device).view(1, -1, 1)
            seq = tensors(raw, meta['columns'], device).unfold(0, cfg['lookback'], 1).transpose(1, 2)
            for k, x in enumerate(seq[::stride].split(cfg['batch'])):
                scores = torch.softmax(prediction(model, x.contiguous(), cfg)[0]/temp, dim=-1)
                offset = first + k*cfg['batch']
                prob[:, offset:offset+len(x), j] = scores.transpose(0, 1).cpu().numpy()
            if personal and not table:
                network.load_state_dict(package['weights'])
            prices[first:first+len(p[::stride]), j] = p[::stride]
            liquid[first:first+len(p[::stride]), j] = ok[::stride]
    return dict(times=times, symbols=names, prices=prices, liquid=liquid, prob=prob,
                horizons=hs, margin=cfg['margin'])


def replay(data, horizon, test):
    hs = data['horizons']
    if type(horizon) is not int or horizon not in hs:
        raise ValueError('Горизонт отсутствует у выбранной модели.')
    prob = data['prob'][hs.index(horizon)]
    return evaluate(data['times'], data['symbols'], data['prices'], data['liquid'], prob, horizon,
                    test, data['margin'])


def candles(source, symbols, symbol, entry, exit):
    item = next((s for s in symbols if s['name'] == symbol), None)
    if (item is None or type(entry) is not int or type(exit) is not int or entry % MIN or exit % MIN
            or not tr.midnight(item['first']) <= entry <= exit < tr.midnight(item['last'])+DAY
            or exit-entry > 90*DAY):
        raise ValueError('Проверьте инструмент и границы сделки.')
    with h5py.File(source, 'r') as store:
        minute = store[symbol + '/1min']
        origin = int(minute['timestamp'][0])
        last = min(exit+26*MIN, tr.midnight(item['last'])+DAY)
        span = slice(max(0,(entry-origin)//MIN-25), (last-origin)//MIN)
        cols = [minute[k][span].tolist() for k in ('timestamp','open','high','low','close')]
    return dict(candles=list(zip(*cols)))
