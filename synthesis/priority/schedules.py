"""Post hoc replay of full-check schedules. No new measurements. See SCHEDULES.md."""
from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
N = 12_288


@dataclass(frozen=True)
class PathCosts:
    setup: int
    train: tuple
    validation: tuple
    passing: tuple


def paths(rows, grid, target, development):
    """Fold training before the late grid into setup. Never charge omitted checks."""
    result = []
    for row in rows:
        checks = row['checks']
        expected = range(80, 481, 16) if development else grid
        if [q['step'] for q in checks] != list(expected):
            raise ValueError('Full trajectory missing')
        if any(q['lengths'] != [N] or q['rejected'] or len(q['errors']) != N//4
               or min(q['train_ns'], q['check_ns']) <= 0 for q in checks):
            raise ValueError('Incomplete full-panel observation')
        setup = row['setup_ns'] + sum(q['train_ns'] for q in checks if q['step'] < grid[0])
        checks = checks[-len(grid):]
        passing = tuple(int(q['errors'], 16).bit_count() <= N-target for q in checks)
        result.append(PathCosts(setup, tuple(q['train_ns'] for q in checks),
                                tuple(q['check_ns'] for q in checks), passing))
    return result


def replay(data, selected):
    """Use index tuples for schedules. All misses train to the horizon."""
    total = hits = delayed = lost = lag = 0
    for path in data:
        total += path.setup
        first = next((j for j, ok in enumerate(path.passing) if ok), None)
        for j, duration in enumerate(path.train):
            total += duration
            if j in selected:
                total += path.validation[j]
                if path.passing[j]:
                    hits += 1
                    delayed += int(j != first)
                    lag += j-first
                    break
        else:
            lost += int(first is not None)
    return dict(total_ns=total, hits=hits, ms_per_hit=total/(hits*1e6) if hits else None,
                delayed=delayed, lost=lost, total_delay_updates=16*lag)


def key(ns, hits, selected):
    return Fraction(ns, hits), len(selected), selected


def optimize(data):
    """Find one common, fixed subset of full checks minimizing total time per hit."""
    n = len(data)
    # Mask of unresolved starts -> (time so far, number of checks chosen, indices).
    states = {(1 << n)-1: (sum(p.setup for p in data), 0, ())}
    for j in range(len(data[0].train)):
        passing = sum(1 << i for i, p in enumerate(data) if p.passing[j])
        future = {}
        for mask, (elapsed, count, indices) in states.items():
            active = [p for i,p in enumerate(data) if mask & (1 << i)]
            base = elapsed + sum(p.train[j] for p in active)
            skip = base, count, indices
            future[mask] = min(skip, future.get(mask, skip))
            remaining = mask & ~passing
            if remaining != mask:
                cost = base + sum(p.validation[j] for p in active)
                take = cost, count+1, indices+(j,)
                future[remaining] = min(take, future.get(remaining, take))
        states = future
    candidates = [key(ns, n-mask.bit_count(), ids)
                  for mask,(ns,_,ids) in states.items() if mask.bit_count() < n]
    if not candidates:
        return None
    price, _, ids = min(candidates)
    direct = replay(data, ids)
    if price != Fraction(direct['total_ns'], direct['hits']):
        raise ArithmeticError('Schedule cost does not match direct replay')
    return ids


def controls(data):
    grid = tuple(range(len(data[0].train)))
    late = []
    for j in grid:
        result = replay(data, grid[j:])
        if result['hits']:
            late.append(key(result['total_ns'],result['hits'],grid[j:]))
    first = sorted({p.passing.index(True) for p in data if any(p.passing)})
    return dict(all_checks=grid, best_late=min(late)[2] if late else None,
                preserve_first=tuple(first) if first else None, best_subset=optimize(data))


def report(task, settings, full):
    dev_path = HERE / 'development' / f'{task}-dev.jsonl'
    dev = [json.loads(s) for s in dev_path.read_text().splitlines()]
    if ([r['seed'] for r in dev] != list(range(81100,81112)) or
            [r['seed'] for r in full] != list(range(82100,82120)) or
            any(r['task'] != task for r in dev+full)):
        raise ValueError('Unexpected set of starts')
    grid = tuple(range(settings['start'],481,16))
    training = paths(dev, grid, settings['target'], True)
    selected = controls(training)
    evaluation = paths(full, grid, settings['target'], False)

    def describe(ids, hindsight=False):
        if ids is None:
            return None
        return dict(steps=[grid[i] for i in ids], evaluation=replay(evaluation, ids),
                    development=None if hindsight else replay(training, ids))

    return dict(candidate_subsets=2**len(grid)-1,
                fitted={name:describe(ids) for name,ids in selected.items()},
                evaluation_hindsight={name:describe(ids,True)
                                      for name,ids in controls(evaluation).items()
                                      if name != 'all_checks'})


def main():
    plan = json.loads((HERE/'development'/'freeze.json').read_text())['tasks']
    rows = [json.loads(s) for s in (HERE/'results'/'attempts.jsonl').read_text().splitlines()]
    tasks = {task:report(task, settings,
                         [r for r in rows if r['task']==task and r['arm']=='full'])
             for task, settings in plan.items()}
    print(json.dumps(dict(post_hoc_additive_replay=True, tasks=tasks), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
