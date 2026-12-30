"""Offline diagnostics for the aa51fcd public study only.

Run with python -B ceiling.py /path/to/repo [--data /path/to/verified/archives].
Writes a Markdown report to stdout. Never creates new starts or fits models.
"""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

from curve import STEPS, best_plan, simulate

REVISION = 'aa51fcde02edd1eb996be40e22af8f583ab309e8'
PINS = {
    'results/reference.jsonl':'f776a4b575d03ef925c1263668b126caaf30bee18140784107f98cc253a2e892',
    'results/development.jsonl':'052c2df6f6a80fd3d261ecb5e46540fd9a5fa71baaedd18731ff595b89f2adb0',
    'results/timings.jsonl':'837f939197b6c981365e396b312169e1d199b858fd35f73f038653e11e351a07',
    'data.py':'47b579b0aff463429bc21fb1da875effae4b8c3c2127677e16cf433796b440d6',
    'training.py':'cab727e45e65ae063608b761126a869a2f937827bde7d60f5cf16c9b269b0f4f',
}
TASKS = ('letter','isolet')
ARM = ('Continue','Cheap','WaitAll','Wait','Selective','Certified','Control','Fixed')


def load(root, name):
    path = root/'impact'/name
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!=PINS[name]:
        raise ValueError('Input changed '+name)
    return raw


def check_solver():
    # Compare the full DP to an independent small exhaustive search.
    # After 25 only failures remain, so every optimum may drop them then.
    rng = np.random.default_rng(8843)
    for _ in range(10):
        rows = []
        for hit in [None,None,15,20,25,25]:
            rows.append(dict(stop=hit or 80, hit=hit, accuracy=rng.integers(1,4,17)/520))
        exact = min(p for cuts in product((0,2,3,4), repeat=3)
                    if (p:=simulate(rows, [*cuts,4])[0]) is not None)
        assert simulate(rows,best_plan(rows))[0]==exact


def validate(records, timing):
    assert len(records)==64
    seeds = [r['seed'] for r in records]
    assert len(set(seeds))==64
    assert len(timing)==64*len(ARM)
    by_id = {(r['seed'],r['arm']):r for r in timing}
    blocks = {m:[by_id[s,m] for s in seeds] for m in ARM}
    for record in records:
        hit = next((5*j for j,v in enumerate(record['accuracy']) if v>=record['target']),None)
        assert record['stop']==(hit or 80) and record['hit']==hit
        for m in ARM:
            r = by_id[record['seed'],m]
            assert r['stop']==min(r['limit'],hit or 80) and r['solved']==(r['stop']==hit)
            assert r['accuracy']==record['accuracy'][:r['stop']//5+1]
            assert r['elapsed_ns']>0 and (m!='Continue' or r['limit']==80)
    return blocks


def measured(task, b):
    times = {m:np.array([r['elapsed_ns'] for r in rows])*1e-6 for m,rows in b.items()}
    solved = {m:np.array([r['solved'] for r in rows]) for m,rows in b.items()}
    n = len(b['Continue'])
    rng = np.random.default_rng(810026+TASKS.index(task))
    indices = rng.integers(0,n,(4000,n))
    theta = lambda m: times[m].sum()/solved[m].sum()
    def boot(m):
        den = solved[m][indices].sum(axis=1)
        assert den.min()>0
        return times[m][indices].sum(axis=1)/den

    base = 'Continue'
    out = []
    for m in ARM:
        c = times[m]
        s = solved[m]
        killed = [i for i in range(n) if b[m][i]['stop']<b[base][i]['stop']]
        lost = int((solved[base] & ~s).sum())
        lo,hi = np.percentile(100*(1-boot(m)/boot(base)), [2.5,97.5])
        effect = 100*(1-theta(m)/theta(base))
        ci = '—' if m==base else f'{lo:.1f} to {hi:.1f}'
        out.append(f'| {task} | {m} | {s.sum()} | {len(killed)-lost} | {lost} | '
                   f'{c[~s].sum():.1f} | {c.sum():.1f} | {theta(m):.2f} | {effect:+.2f} | {ci} |')
    wins = times[base][solved[base]]
    cap = .85*theta(base)
    assert max(wins)<cap
    room = (cap-wins).sum()
    misses = n-len(wins)
    unit = sum(r['stop'] for r in b[base])
    assert all(80-r['stop']==0 for r in b[base] if not r['solved'])
    fee = 1e-6*sum(r['screen_ns']+r['observe_ns'] for r in b['Cheap'])
    no_fee = (sum(times['Cheap'])-fee)/solved['Cheap'].sum()
    budget = (f'| {task} | {cap:.2f} | {max(wins):.2f} | {room:.1f} | {room/misses:.2f} | '
              f'{fee:.1f} | {no_fee:.2f} |')
    return out, budget


def capacity(task, rows):
    baseline, total, successes = simulate(rows, [0]*len(STEPS))
    plan = best_plan(rows)
    opt, cost, solves = simulate(rows,plan)
    one = (baseline,10,0)
    for step in STEPS:
        levels = {round(520*r['accuracy'][step//5])+1 for r in rows if r['stop']>step}
        for cut in levels:
            p = simulate(rows, [cut if s==step else 0 for s in STEPS])[0]
            if p is not None:
                one = min(one,(p,step,cut))
    # All hits remain optimal if even the longest remaining delay costs
    # less than the all-hit oracle work per solve.
    misses = len(rows)-successes
    perfect = {}
    for step in STEPS:
        work = total-(80-step)*misses
        assert (80-step)*successes<work
        perfect[step] = 100*(1-work/total)
    last = max(k for k,v in perfect.items() if v>=15)
    assert one[0]>=opt and perfect[10]>=float(100*(1-opt/baseline))
    schedule = ', '.join(f'{k}→{v}' for k,v in zip(STEPS,plan) if v)
    return (f'| {task} | {total}/{successes} | {float(100*(1-one[0]/baseline)):.2f}% '
            f'({one[1]}→{one[2]}) | {cost}/{solves} | {float(100*(1-opt/baseline)):.2f}% | '
            f'{perfect[10]:.2f}% | {last} |'), f'- {task} uses {schedule}.'


def auc(y, z):
    delta = z[y,None]-z[None,~y]
    assert delta.size
    return ((delta>0).mean()+.5*(delta==0).mean())


def signal(task, dev, test, archives):
    import torch
    from impact.data import _raw, _indices
    _, labels = _raw(task,archives)
    y = labels[_indices(task,labels)[0]]
    counts = np.bincount(y,minlength=26)

    def features(row):
        schedule = torch.randint(len(y),(80,64),generator=torch.Generator().manual_seed(
            row['seed']+1_000_000_000)).numpy()
        scores = [round(520*row['accuracy'][2])]
        for t in (10,80):
            ids = schedule[:t].ravel()
            hist = np.bincount(y[ids], minlength=26)
            # Integer numerator of twice the total variation, keeping exact ties.
            scores.extend([np.abs(hist*len(y)-counts*len(ids)).sum(),len(np.unique(ids))])
        return scores

    data = np.array([features(r) for r in dev+test])
    labels = np.array([r['hit'] is not None for r in dev+test])
    assert len(dev)==192 and len(test)==64 and len(labels)==256
    parts = (slice(0,192),slice(192,256),slice(192,224),slice(224,256))
    names = ('Progress 10','Class skew 10','Distinct 10','Class skew 80','Distinct 80')
    return [f'| {task} | {key} | '+ ' | '.join(f'{auc(labels[s],data[s,i]):.3f}' for s in parts)+' |'
            for i,key in enumerate(names)]


def main():
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('repo',type=Path)
    parser.add_argument('--data',type=Path,help='Existing UCI archive directory, for the schedule diagnostic only')
    args = parser.parse_args()
    root = args.repo.resolve()
    def read(name):
        return list(map(json.loads,load(root,'results/'+name+'.jsonl').splitlines()))
    test,dev,elapsed = map(read, ('reference','development','timings'))
    if args.data:
        load(root,'data.py')
        load(root,'training.py')
        sys.path.insert(0,str(root))
        import torch
        torch.set_num_threads(1)
    check_solver()
    timing, clock, ceilings, plans, signals = [], [], [], [], []
    for name in TASKS:
        rows = [r for r in test if r['cell']==name]
        b = validate(rows, [r for r in elapsed if r['task']==name])
        times, budget = measured(name,b)
        timing.extend(times)
        clock.append(budget)
        caps, plan = capacity(name,rows)
        ceilings.append(caps)
        plans.append(plan)
        if args.data:
            signals.extend(signal(name,[r for r in dev if r['cell']==name],rows,args.data))
    print(report(timing,clock,ceilings,plans,signals))


def report(timing, clock, ceilings, plans, signals):
    base = f'https://github.com/htvarkali/curvature-research/tree/{REVISION}/impact'
    lines = [
        '# How much could a different restart decision save?', '',
        f'Exploratory reanalysis of the [released impact experiment]({base}/results). '
        'These 64 matched starts per task are historical. No new optimization runs, training or timed measurements were made. '
        'The 15% target here is a diagnostic benchmark relative to Continue on each task. It does not revisit the original global test.', '',
        '## Observed costs', '',
        'The learned no-probe policy Cheap stopped 11 Letter runs early and lost eight eventual solves. '
        'It reduced elapsed time in aggregate but increased time per solve. On ISOLET it lost one of two rejected starts '
        'and the paired time difference was inconclusive. The paid rules also fall short of Continue on both point estimates.', '',
        '| Task | Arm | Solves | Misses cut short | Solves lost | Failure ms | All ms | ms/solve | Saving % | 95% range |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|', *timing, '',
        'Counts compare to each matched Continue trajectory. Failure time includes every unsolved attempt, even when abandoned. '
        'Divide total elapsed time by successes, excluding setup. Saving is 100 × (1 − arm ratio / Continue ratio). '
        'The descriptive range uses whole-seed paired percentile resampling with 4,000 draws per task and seeds 810026 and 810027. '
        'It omits system drift, uncertainty in fitted policies and multiplicity. Fixed and Continue used the same limits here. '
        'Their different elapsed totals illustrate timing variability.', '',
        '## A ceiling for a sequence of progress decisions', '',
        'At each five-update monitor from 10 through 75, stop a surviving run if its current correct count out of 520 is below '
        'a checkpoint-specific threshold. Ties continue. Hits precede decisions. The thresholds can vary arbitrarily across checkpoints '
        'and are common to all starts of the task. A threshold of zero disables a check. Costs count only updates. '
        'Even with free checks and choosing the entire sequence in hindsight, neither task reaches 15%.', '',
        '| Task | Continue updates/solves | Best one-check saving (step→count) | Best sequence updates/solves | Saving | Perfect foresight at 10 | Last viable step for 15% |',
        '|---|---:|---:|---:|---:|---:|---:|', *ceilings, '',
        'Witness schedules for the exact historical minima, with zero elsewhere', '', *plans, '',
        '**Proof of optimality.** For candidate ratio q, minimize updates minus q times solves. Initial cost is 10 per start, since '
        'none hit by then. At a checkpoint enumerate all distinct survivor subsets generated by a threshold, removing whole tie groups. '
        'Charge five updates per retained start and subtract q for each hit at the next check. Keep the smallest residual per remaining '
        'live set because future decisions depend only on those surviving trajectories and the step. An all-miss plan cannot improve a '
        'positive incumbent because it still incurs cost.', '',
        'A lower bound on remaining residual gives up every eventual failure immediately and takes the smaller of zero and '
        'delay minus q for each future hit. Prune when the resulting total cannot be negative. A limited search supplies an incumbent, '
        'then an unrestricted search with integer-scaled residuals proves no plan beats the final ratio. Ten small synthetic cases '
        'also match brute force. Any random mixture of such schedules has a ratio of expected totals no better than the minimum '
        'because expected residuals mix linearly. This statement excludes stateful policies using history beyond the survival condition, '
        'richer features or changed training paths.', '',
        '**Perfect foresight.** If the first possible decision is at c, every miss costs at least c. On these traces even the longest '
        'remaining hit delay is shorter than the cost per solve obtained by retaining all hits and stopping all failures at c. '
        'Dropping any hit cannot improve that ratio. Thus the exact maximum saving in updates is the number of misses times '
        '(80 − c) divided by Continue updates. The final column gives the last five-step monitor at which this ceiling reaches 15%. '
        'Neither the hindsight schedules nor perfect foresight are predictions for new starts.', '',
        '## What the clock can establish', '',
        '| Task | 85% of Continue ms/solve | Slowest successful ms | Budget ms | Budget per original miss ms | Cheap observation and screen ms | Cheap without those ms/solve |',
        '|---|---:|---:|---:|---:|---:|---:|', *clock, '',
        'Suppose successful starts still require their logged Continue times. At a target of q ms per solve, retaining success i leaves '
        'q minus its time to cover all other costs. Each such remainder is positive here. Their sum is the largest possible budget '
        'for all failed and abandoned attempts plus extra overhead, even if arbitrary successes could be sacrificed. Per-miss budget '
        'divides by the baseline failure count. The last column simply subtracts two logged components while keeping all Cheap actions '
        'and other intervals fixed. These are accounting limits under the stated assumptions. Prefix clocks for arbitrary new decisions '
        'are unavailable. The update bounds do not convert to measured latency.', '',
    ]
    if signals:
        lines += ['## A minibatch hypothesis to falsify', '',
                  'The trainer draws all batch indices before taking a step. Reconstruct them using the original PyTorch CPU generator, '
                  'seed plus 1,000,000,000 and 80 × 64 draws with replacement. Class skew is total variation between sampled and training '
                  'class proportions. Distinct counts unique training indices. The 10- and 80-step features use 640 and 5,120 draws '
                  'respectively, including the planned suffix even when a run succeeds earlier. Only training labels enter the features. '
                  'Progress is the fraction correct on the progress panel. Higher values predict a solve in this descriptive AUC, with '
                  'half credit for ties.', '',
                  '| Task | Score | Development (192) | Evaluation (64) | First 32 | Last 32 |',
                  '|---|---|---:|---:|---:|---:|', *signals, '',
                  'Higher early class skew ranked ISOLET hits above misses in both evaluation halves but was weak in development and '
                  'absent on Letter. These reused halves are sensitivity checks, not independent replications. Several features were examined '
                  'and the seed pairs initialization with batch order. No causal or deployable benefit follows. A fresh test could randomize '
                  'class composition over the first ten batches while matching initialization, budget and suffix, and charge sampling time. '
                  'Report both tasks even if the sign reverses.', '']
    lines += [
        '## Reproduction', '',
        f'Use [the released project]({base}) and its environment. Keep ceiling.py and curve.py together. The optional data argument '
        'points to verified letter.zip and isolet.zip files described in impact/DATA.md. Omit it for the timing and update tables alone. '
        'The script checks input digests and writes Markdown to standard output.', '',
        '```sh', 'python -B ceiling.py /path/to/repo --data /path/to/archives', '```']
    return '\n'.join(lines)


if __name__ == '__main__':
    main()
