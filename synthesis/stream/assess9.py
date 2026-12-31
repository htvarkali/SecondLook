"""Audit the two new panels and print their prospective timing report."""
from hashlib import sha256
import json
import numpy as np
import choice9 as m
import transfer9 as t
import study8 as s


def compare(ns, weights):
    """Columns are seven exact controls followed by Price."""
    if ns.shape != (24, 8) or (ns <= 0).any():
        raise ValueError('expected positive paired timings')
    total = ns.sum(0)
    best = int(total[:-1].argmin())
    boot = weights @ ns
    savings = 1-boot[:, -1]/boot[:, :-1].min(axis=1)
    return m.CONTROLS[best], 1-total[-1]/total[best], np.quantile(savings, .05/6)


def analyze(raw, forecast):
    t.check(forecast)
    assert raw['files'] == t.pinned()
    assert raw['lock'] == sha256(t.LOCK.read_bytes()).hexdigest()
    m.verify(raw, forecast)
    draws = np.random.default_rng(91300).integers(24, size=(100000, 24))
    weights = np.stack([(draws == j).sum(1) for j in range(24)], axis=1)
    for task in m.TASKS:
        for name in s.CELLS:
            runs = [r['runs'] for r in raw[task]['rows'] if r['cell'] == name]
            pilot = forecast[task]['cells'][name]
            lock = pilot['lock']
            times = np.array([[r[a]['ns'] for a in (*m.CONTROLS, 'Price')] for r in runs])
            best, saved, low = compare(times, weights)
            hits = sum(r['Price']['hit'] > 0 for r in runs)
            total = {a: sum(r[a]['ns'] for r in runs) for a in m.ARMS}
            fastest = min((*m.CONTROLS, 'Tuned'), key=total.get)
            changed = sum(r['Price']['hit'] != r['Delay']['hit'] for r in runs)
            yield dict(task=task, cell=name, prediction=lock['model']['forecast'],
                       score=lock['model']['saving'], best=best, saved=saved, low=low, hits=hits,
                       win=bool(saved >= .05 and low > 0 and hits >= 12), total=total,
                       tuned=1-total['Price']/total['Tuned'], fastest=fastest,
                       all8=1-total['Price']/total[fastest], changed=changed,
                       delay=1-total['Price']/total['Delay'],
                       same=lock['policies']['Tuned'] == lock['policies']['Price'],
                       rank=sum(r['Price']['sort_ns'] for r in runs)/1e6)


def tables(raw, forecast):
    rows = list(analyze(raw, forecast))
    lines = ['# Do the cost forecasts transfer?', '',
             'The [protocol](TRANSFER9.md) and [locked choices](forecast9.json) define six comparisons. '
             'Proxy is the worst relative saving at the two price endpoints on development. '
             'Measured savings compare Price against the fastest of seven exact controls on evaluation. '
             'Lower is the adjusted lower bootstrap endpoint. Each cell has 24 fresh starts.', '',
             '| Data | Cell | Proxy | Forecast | Best | Saved | Lower | Hits | Win |',
             '|---|---|---:|---|---|---:|---:|---:|---|']
    for r in rows:
        lines.append('| {task} | {cell} | {score:.2%} | {prediction} | {best} | {saved:.2%} | '
                     '{low:.2%} | {hits} | {win} |'.format(**r))
    agreement = sum(r['prediction'] == r['win'] for r in rows)
    no = sum(not r['win'] for r in rows)
    stride = sum((s.CELLS[r['cell']][1] == 1) == r['win'] for r in rows)
    lines.extend(['', f'Price classified {agreement}/6, always predicting no win classified {no}/6 '
                  f'and predicting a win at stride one classified {stride}/6. '
                  'These are dependent comparisons on two panels.', '',
                  '## Secondary comparisons', '',
                  'Entries are percentage time saved by Price. Same means Tuned and Price chose '
                  'identical configurations and ran separately. Eight includes Tuned. Delay may miss '
                  'an earlier pass. Changed counts such differences. Sort is Price sorting and '
                  'permutation time in ms, included in its training total.', '',
                  '| Data | Cell | Same | vs Tuned | Best of eight | vs eight | vs Delay | Changed | Sort |',
                  '|---|---|---|---:|---|---:|---:|---:|---:|'])
    for r in rows:
        lines.append('| {task} | {cell} | {same} | {tuned:.2%} | {fastest} | {all8:.2%} | '
                     '{delay:.2%} | {changed} | {rank:.2f} |'.format(**r))
    lines.extend(['', '## Total training times in milliseconds', '',
                  '| Data | Cell | '+' | '.join(m.ARMS)+' |',
                  '|---|---|'+'---:|'*len(m.ARMS)])
    for r in rows:
        lines.append('| {task} | {cell} | '.format(**r)
                     +' | '.join(f"{r['total'][a]/1e6:.2f}" for a in m.ARMS)+' |')
    lines.extend(['', '## Development cost in seconds', '',
                  'Trace plus replay measures dense collection and Python scoring over all 28 choices. '
                  'Grid sums native clocks across all 28 configurations. Window sums its eight choices '
                  'within Grid. Target sums native target-setting trials. The development wall clock '
                  'also includes input draws and checks. The boundaries differ. These costs are '
                  'separate from evaluation times.', '',
                  '| Data | Target accuracy | Required | Target | Trace plus replay | Grid | Window | Wall |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for name in m.TASKS:
        p = forecast[name]
        records = [r for cell in p['cells'].values() for r in cell['rows']]
        target = sum(r['ns'] for r in p['curves'].values())
        modeling = sum(r['modeling_ns'] for r in records)
        grid = sum(sum(times) for r in records for times in r['ns'].values())
        tuned = sum(sum(r['ns']['Tuned']) for r in records)
        lines.append(f"| {name} | {p['pct']}% | {raw[name]['goal']}/{raw[name]['n']} | "
                     +' | '.join(f"{v/1e9:.3f}" for v in (target, modeling, grid, tuned, p['wall_ns']))+' |')
    return '\n'.join(lines)+'\n'


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    print(tables(json.loads((s.HERE/'transfer9.json').read_bytes()),
                 json.loads(t.LOCK.read_bytes())), end='')
