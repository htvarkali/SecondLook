"""Verify and tabulate the fresh-seed change in the time of the first sort."""
import json
import numpy as np
import shift9 as study
import study8 as s


def rows_of(raw, frozen):
    study.validate(raw, frozen)
    draws = np.random.default_rng(92300).integers(24, size=(100000, 24))
    weight = np.stack([(draws == j).sum(1) for j in range(24)], axis=1)
    for task in study.m.TASKS:
        for cell in s.CELLS:
            rows = [r['runs'] for r in raw[task]['rows'] if r['cell'] == cell]
            ns = {a: np.array([r[a]['ns'] for r in rows]) for a in study.ARMS}
            total = {a: int(times.sum()) for a,times in ns.items()}
            rank = {a: sum(r[a]['sort_ns'] for r in rows) for a in study.ARMS}
            saved = 1-total['Shift']/total['Delay']
            boot = 1-(weight @ ns['Shift'])/(weight @ ns['Delay'])
            low = np.quantile(boot, .05/6)
            early = sum(r['Price']['hit'] > 0 for r in rows)
            late = sum(r['Delay']['hit'] > 0 for r in rows)
            changed = sum(r['Price']['hit'] != r['Delay']['hit'] for r in rows)
            fastest = min(('Delay', 'Shift', 'LatePrice'), key=total.get)
            late_diff = 1-total['Price']/total[fastest]
            win = bool(saved >= .05 and low > 0 and late >= 12)
            yield dict(task=task, cell=cell, total=total, rank=rank, saved=saved, low=low,
                       early=early, late=late, changed=changed, fastest=fastest,
                       against=late_diff, win=win)


def report(raw, frozen):
    stats = list(rows_of(raw, frozen))
    lines = ['# Restoring a missed ranking', '',
             'See the [protocol](SHIFT9.md) and [fixed configurations](shift-lock9.json). '
             'Shift moves a missed sort to the first eligible check. Its saving is relative to Delay. '
             'Lower uses the 0.05/6 paired bootstrap quantile. Hits count starts that passed under '
             'delayed eligibility. Gas stride four has identical Shift and Delay policies.', '',
             '| Data | Cell | Saving | Lower | Hits | Qualifies |',
             '|---|---|---:|---:|---:|---|']
    for r in stats:
        lines.append('| {task} | {cell} | {saved:.2%} | {low:.2%} | {late} | {win} |'.format(**r))
    lines.extend(['', '## Different eligibility', '',
                  'Price savings are relative to the fastest of three delayed alternatives. '
                  'Changed counts differences between the first and delayed answers. '
                  'Each comparison uses all 24 paired starts.', '',
                  '| Data | Cell | First hits | Later-rule hits | Changed | Fastest delayed | Price savings |',
                  '|---|---|---:|---:|---:|---|---:|'])
    for r in stats:
        lines.append('| {task} | {cell} | {early} | {late} | {changed} | {fastest} | {against:.2%} |'.format(**r))
    for key, title in [('total', 'Training time including ranking'), ('rank', 'Sorting and permutation alone')]:
        lines.extend(['', '## '+title+' in milliseconds', '',
                      '| Data | Cell | '+' | '.join(study.ARMS)+' |',
                      '|---|---|'+'---:|'*len(study.ARMS)])
        for r in stats:
            lines.append('| {task} | {cell} | '.format(**r)
                         +' | '.join(f"{r[key][a]/1e6:.2f}" for a in study.ARMS)+' |')
    return '\n'.join(lines)+'\n'


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    print(report(json.loads((s.HERE/'shift9.json').read_bytes()),
                 json.loads(study.LOCK.read_bytes())), end='')
