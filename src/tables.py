"""Generate manuscript row fragments from the frozen study and the held-out replay."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / 'results' / 'study'
OUT = ROOT / 'paper' / 'tables'


def read(table):
    with (STUDY / (table + '.csv')).open() as file:
        return list(csv.DictReader(file))


def write(table, rows):
    text = ''.join(' & '.join(str(cell) for cell in row) + r' \\' + '\n' for row in rows)
    (OUT / (table + '.tex')).write_text(text)


def build():
    OUT.mkdir(exist_ok=True)
    settings = json.loads((ROOT / 'configs' / 'study.json').read_text())['settings']
    policy = json.loads((STUDY / 'policy.json').read_text())
    prices = {r['setting']: r for r in read('prices')}
    results = {(r['setting'], r['split'], r['method']): r for r in read('summary')}
    prices_by_case = {r['setting']: r for r in read('decomposition')
                      if r['reference'] == 'Matched' and r['split'] == '1'}
    design, costs, purchase, transport = [], [], [], []
    for i, (name, radius, deadline) in enumerate(settings):
        label = ('XOR ' if i < 3 else 'Parity ') + name.split('_')[1].replace('-', '--')
        t, m, c = (results[name, '1', k] for k in ['Timeout', 'Matched', 'Curvature'])
        d = prices_by_case[name]
        price = prices[name]
        p = int(price['p'])
        cuts = [policy[name][k]['cutoff'] for k in ('Timeout', 'Matched', 'Curvature')]
        design.append([label, radius, p, f'{deadline:,}', c['failures'], *cuts])
        costs.append([label, *(round(float(row['cost'])) for row in (t, m, c)),
                      c['solves'], c['warnings'], c['foregone']])
        purchase.append([label, *[f"{float(d[k]):.2f}" for k in (
            'curvature_only_contribution', 'reference_only_contribution',
            'both_contribution', 'break_even')], 2*p, f"{float(price['price']):.2f}"])
        if i:
            transfer = results[name, '1', 'TransferCurvature']
            shift = [results[name, '2', k] for k in ('Timeout', 'Matched', 'Curvature')]
            transport.append([label, transfer['warnings'], transfer['solves'],
                              shift[0]['failures'], *(r['solves'] for r in shift)])
    for table, rows in dict(design=design, costs=costs, purchase=purchase, transport=transport).items():
        write(table, rows)


if __name__ == '__main__':
    build()
