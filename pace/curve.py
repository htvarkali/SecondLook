"""Finite, exact comparison over nested families of checkpoint stopping policies."""
from fractions import Fraction
from heapq import nsmallest

STEPS = tuple(range(10, 80, 5))


def mask(rows):
    return sum(1 << i for i in rows)


def simulate(rows, plan):
    """Tie at the accuracy threshold continues. Success precedes the decision."""
    cost = solved = 0
    for r in rows:
        stop = r['stop']
        for step, cut in zip(STEPS, plan):
            if step >= stop:
                break
            if round(520*r['accuracy'][step//5]) < cut:
                stop = step
                break
        cost += stop
        solved += r['hit'] == stop
    return (Fraction(cost, solved) if solved else None), cost, solved


def prepare(rows):
    hits = [r['hit'] or 81 for r in rows]
    assert min(hits)>10
    for step in STEPS:
        # Keep all, then remove full tie blocks from lowest accuracy upwards.
        active = mask(i for i,h in enumerate(hits) if h>step)
        ties = {}
        for i,h in enumerate(hits):
            if h>step:
                level = round(520*rows[i]['accuracy'][step//5])
                ties[level] = ties.get(level,0) | (1<<i)
        options = [(0,active)]
        for level in sorted(ties):
            active ^= ties[level]
            options.append((level+1,active))
        resolved = mask(i for i,h in enumerate(hits) if h==step+5)
        alive = mask(i for i,h in enumerate(hits) if h>step+5 and step+5<80)
        future = [(h-step-5,mask(i for i,t in enumerate(hits) if t==h))
                  for h in sorted(set(hits)) if step+5<h<=80]
        yield options, resolved, alive, future


def improve(n, levels, ratio, beam=None):
    """Find a strictly better plan or exhaust every live-set state if beam is None."""
    q, unit = ratio.numerator, ratio.denominator
    states = {(1<<n)-1:(10*n*unit,0)}
    for options,resolved,alive,future in levels:
        next_paths = {}
        for live, (score,plan) in states.items():
            previous = -1
            for cut, allowed in options:
                keep = live & allowed
                if keep == previous:
                    continue
                previous = keep
                residual = score + 5*unit*keep.bit_count()-q*(keep & resolved).bit_count()
                remaining = keep & alive
                known = next_paths.get(remaining)
                if known is None or residual < known[0]:
                    next_paths[remaining] = (residual,(plan<<10)+cut)
        states = {}
        # Optimistic continuation: freely drop every miss immediately.
        # For a future hit take the less costly of dropping now and keeping it.
        # A nonnegative best possible residual cannot beat the incumbent.
        benefits = [(q-unit*delay,group) for delay,group in future if q>unit*delay]
        for pending, (score,plan) in next_paths.items():
            bound = score
            for saving,group in benefits:
                bound -= saving*(pending & group).bit_count()
            if bound<0:
                states[pending] = (score,plan)
        if not states:
            return None
        if beam and len(states)>beam:
            states = dict(nsmallest(beam, states.items(), key=lambda p:p[1][0]-sum(
                saving*(p[0] & group).bit_count() for saving,group in benefits)))
    encoded = states[0][1]
    return tuple((encoded >> (10*i)) & 1023 for i in reversed(range(len(STEPS))))


def best_plan(rows):
    levels = list(prepare(rows))
    plan = (0,)*len(STEPS)
    price = simulate(rows, plan)[0]
    for beam in (64,None):
        while True:
            better = improve(len(rows), levels, price, beam)
            if better is None:
                break
            new_price = simulate(rows, better)[0]
            assert new_price < price
            price,plan = new_price,better
    return plan
