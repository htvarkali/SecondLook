"""Development, cost-sensitive tuning, and replay of locked rules."""
import argparse
import csv
import hashlib
import json
import timeit

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from inference import summarize
from trajectories import CACHE, CFG, NEVER, RESULTS, ROOT, initial

RULES = ('Timeout', 'Matched', 'History', 'Late', 'Curvature', 'Width', 'Weights', 'Tangent')
TRANSFER = ('TransferMatched', 'TransferCurvature')
LOCK = RESULTS / 'freeze.json'
INPUTS = ['src/' + name for name in ('first_hit.c', 'gen.py', 'trajectories.py',
                                     'policies.py', 'inference.py')] + [
    'configs/study.json', 'notes/experiment-plan.md', 'requirements.txt',
    'results/study/policy.json', 'results/study/prices.csv', 'results/study/development.csv']
FIT = CFG['development_fit']


def checkpoint(rule):
    return 1000 if rule == 'Late' else CFG['warning_step']


def forest(x, hit, deadline, step):
    eligible = hit > step
    y = (hit > deadline)[eligible]
    if not len(y):
        return 0.
    if np.all(y == y[0]):
        return float(y[0])
    return RandomForestClassifier(n_estimators=CFG['n_estimators'],
                                  min_samples_leaf=CFG['min_samples_leaf'],
                                  random_state=0).fit(x[eligible], y)


def predict(model, x, hit, step):
    scores = np.zeros(len(hit))
    mask = hit > step
    if mask.any():
        scores[mask] = model if isinstance(model, float) else model.predict_proba(x[mask])[:, 1]
    return scores


def charge(rule, p, hit, cutoff):
    if rule == 'Tangent':
        return 2*p*np.minimum(hit, checkpoint(rule))
    if rule in ('Curvature', 'Width', 'TransferCurvature') and cutoff > checkpoint(rule):
        return 2*p*(hit > checkpoint(rule))
    return np.zeros_like(hit)


def replay(rule, hit, score, p, threshold, cutoff):
    t = checkpoint(rule)
    measured = (hit > t) & (cutoff > t) & (rule != 'Timeout')
    warning = measured & (score >= threshold)
    if rule == 'Tangent':
        measured = hit > 0
    surcharge = charge(rule, p, hit, cutoff)
    return dict(cost=np.where(warning, t, np.minimum(hit, cutoff)) + surcharge,
                success=(hit <= cutoff) & ~warning, warning=warning, measured=measured,
                surcharge=surcharge, score=score)


def candidates(deadline):
    return np.unique([*range(1000, 8001, 100), 10000, 15000, 20000, deadline])


def tune(rule, hit, score, p, deadline):
    t = checkpoint(rule)
    cuts = candidates(deadline)
    survivors = score[hit > t]
    levels = [2.]
    if len(survivors) and rule != 'Timeout':
        levels = [*np.quantile(survivors, np.linspace(.20, .98, 40), method='linear'), 2.]
    costs = np.minimum(hit[:, None], cuts)
    success = hit[:, None] <= cuts
    price = np.stack([charge(rule, p, hit, c) for c in cuts], axis=1)
    best = np.inf
    result = dict(threshold=2., cutoff=deadline)
    for value in levels:
        warn = ((hit > t) & (score >= value))[:, None] & (cuts > t)
        spend = (np.where(warn, t, costs) + price).sum(axis=0)
        solves = (success & ~warn).sum(axis=0)
        ratio = np.divide(spend, solves, out=np.full(len(cuts), np.inf), where=solves > 0)
        index = np.argmin(ratio)
        if ratio[index] < best:
            best = ratio[index]
            result = dict(threshold=float(value), cutoff=int(cuts[index]))
    return result


def csv_out(path, rows):
    with path.open('w', newline='') as stream:
        out = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


def benchmark(i):
    """Median of 11 alternating, warmed blocks of 50 vectorized calls each."""
    net, _, w = initial(i, 0)
    grad = lambda: net.grad(w[:64])
    spectrum = lambda: np.linalg.eigvalsh(net.hess(w[:64]))
    grad(), spectrum()
    pairs = []
    for k in range(11):
        order = (grad, spectrum) if k % 2 == 0 else (spectrum, grad)
        pair = [timeit.timeit(f, number=50)*1e6/(50*64) for f in order]
        pairs.append(pair if k % 2 == 0 else pair[::-1])
    g, h = np.median(pairs, axis=0)
    return dict(setting=CFG['settings'][i][0], p=net.p, gradient_us=g, spectrum_us=h, price=h/g)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint():
    return {name: digest(ROOT / name) for name in INPUTS}


def verify_freeze():
    if json.loads(LOCK.read_text()) != fingerprint():
        raise ValueError('Policy inputs changed since the freeze')


def records(name, split, data, scores):
    for j, h in enumerate(data['hit']):
        row = dict(setting=name, split=split, index=j, hit='' if h == NEVER else int(h),
                   floor=int(data['floor'][j]), ill=int(data['ill'][j]))
        for method in (*RULES[1:], *TRANSFER):
            key = method
            row[method] = scores[key][j] if key in scores and h > checkpoint(key) else ''
        yield row


def fit_all():
    """Refit from development for a clean replay. No serialized Python models."""
    params, models, rows = {}, {}, []
    for i, (name, _, deadline) in enumerate(CFG['settings']):
        data = dict(np.load(CACHE / f'0-{i}.npz'))
        hit, scores = data['hit'], {}
        p = data['Weights'].shape[1]
        params[name], models[name] = {}, {}
        for rule in RULES + (('TransferCurvature',) if i == 0 else ()):
            if rule == 'Timeout':
                score = np.zeros(len(hit))
            else:
                model = forest(data[rule][:FIT], hit[:FIT], deadline, checkpoint(rule))
                models[name][rule] = model
                score = predict(model, data[rule], hit, checkpoint(rule))
            scores[rule] = score
            params[name][rule] = tune(rule, hit[FIT:], score[FIT:], p, deadline)
        rows.extend(records(name, 0, data, scores))
        print('Development', name, params[name]['Curvature'], flush=True)
    return params, models, rows


def develop(phase):
    RESULTS.mkdir(exist_ok=True)
    locked = LOCK.exists()
    if locked:
        verify_freeze()
    elif phase != 'fit':
        raise ValueError('Missing freeze')
    params, models, rows = fit_all()
    out = CACHE if locked else RESULTS
    (out / 'policy.json').write_text(json.dumps(params, indent=2)+'\n')
    csv_out(out / 'development.csv', rows)
    if locked:
        for name in ('policy.json', 'development.csv'):
            if digest(out / name) != digest(RESULTS / name):
                raise ValueError('Development replay differs from frozen file ' + name)
    if phase == 'fit':
        csv_out(out / 'prices.csv', [benchmark(i) for i in range(len(CFG['settings']))])
        if not locked:
            LOCK.write_text(json.dumps(fingerprint(), indent=2)+'\n')
        verify_freeze()
    return params, models


def evaluate(params, models):
    verify_freeze()
    with (RESULTS / 'prices.csv').open() as file:
        prices = {r['setting']: float(r['price']) for r in csv.DictReader(file)}
    source = CFG['settings'][0][0]
    summary, contrasts, rows = [], [], []
    for split in (1, 2):
        for i, (name, _, deadline) in enumerate(CFG['settings']):
            if split == 2 and i == 0:
                continue
            data = dict(np.load(CACHE / f'{split}-{i}.npz'))
            hit, decisions, scores = data['hit'], {}, {}
            p = data['Weights'].shape[1]
            for method in RULES + (TRANSFER if split == 1 and i else ()):
                setup = source if method in TRANSFER else name
                rule = 'Matched' if method == 'TransferMatched' else method
                score = (np.zeros(len(hit)) if rule == 'Timeout' else
                         predict(models[setup][rule], data[rule], hit, checkpoint(rule)))
                scores[method] = score
                decisions[method] = replay(rule, hit, score, p, **params[setup][rule])
            rows.extend(records(name, split, data, scores))
            s, c = summarize(name, split, deadline, hit, decisions, prices[name],
                             seed=20261230 + 100*split + i, B=CFG['bootstrap'])
            summary.extend(s)
            contrasts.extend(c)
    csv_out(RESULTS / 'evaluation.csv', rows)
    csv_out(RESULTS / 'summary.csv', summary)
    csv_out(RESULTS / 'contrasts.csv', contrasts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['fit', 'evaluate'])
    phase = parser.parse_args().phase
    params, models = develop(phase)
    if phase == 'evaluate':
        evaluate(params, models)
