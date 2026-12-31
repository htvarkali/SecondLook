"""Post hoc price comparisons on the empirical law of full-arm checkpoints.

The upper comparator covers arbitrary adaptive screens on the eleven-point
grid and on every integer length, with a separate first-look cap. Coin probabilities use exact integers.
No policy selection, model training or elapsed-time inference is performed.
"""
from fractions import Fraction as F
from functools import cache
import json
from math import comb

from analyze import DEV, OUT, N, bits, rank_ids, read, require
from search import cutoffs

SCALE = 10**10


@cache
def tail(M, n, k, x):
    """Placement counts (at least x, exactly x-1, total) with k errors."""
    lo, hi = max(0, k+n-M), min(k, n)
    total = comb(M, k)
    if x <= lo:
        return total, 0, total
    if x > hi+1:
        return 0, 0, total
    y = x-1
    atom = comb(n,y)*comb(M-n,k-y)
    value = atom
    if hi-y < y-lo:
        above = 0
        for j in range(y, hi):
            value = value*(n-j)*(k-j)//((j+1)*(M-n-k+j+1))
            above += value
    else:
        above = total-atom
        for j in range(y,lo,-1):
            value = value*j*(M-n-k+j)//((n-j+1)*(k-j+1))
            above -= value
    return above, atom, total


@cache
def rule(M, n, allowed):
    x = cutoffs(M,n,allowed,10)[-1]
    a,b,d = tail(M,n,allowed,x)
    require(100*a <= d < 100*(a+b), "Null cutoff does not bracket the cap")
    return x, d-100*a, 100*b


def power(M, n, allowed, errors, randomized):
    if allowed < 0:
        return F(1)
    if errors <= allowed:
        return F(0)
    x,u,v = rule(M,n,allowed)
    a,b,d = tail(M,n,errors,x)
    return F(a*v + (b*u if randomized else 0), d*v)


def bounds(probabilities, rewards):
    """Optimize the relaxation on the vertices of its cumulative mass curve."""
    require(sorted(probabilities) == list(probabilities) and
            sorted(rewards, reverse=True) == list(rewards), "Nonmonotone")
    single, upper = F(0), F(0)
    for i,s in enumerate(probabilities):
        b = rewards[i]*s
        single = max(single,b)
        upper = max(upper,b)
        for j in range(i+1,len(probabilities)):
            b += rewards[j]*(probabilities[j]-probabilities[j-1])
            upper = max(upper,b/(1+probabilities[j]-s))
    return single,upper


def interval(v):
    return [int(v*SCALE), -int((-v.numerator*SCALE)//v.denominator)]


def floor_power(v):
    return int(SCALE*v)


def uniform_column(M, n, allowed, totals):
    """Sweep failure counts for a fixed randomized null test, in integer units."""
    x, u, v = rule(M,n,allowed)
    above, atom, den = tail(M,n,allowed,x)
    hist = {}
    for k in totals:
        if k > allowed:
            hist[k] = hist.get(k,0)+1
    score = 0
    for k in range(allowed, max(hist, default=allowed)):
        # Add a new error. The same boundary x is used at every failing total.
        above = (above*(M-k) + atom*(n-x+1))//(k+1)
        atom = atom*(M-n-k+x-1)//(k+2-x)
        den = den*(M-k)//(k+1)
        if k+1 in hist:
            score += hist[k+1]*((SCALE*(above*v+atom*u))//(den*v))
    return score


def all_lengths(totals, allowed, stride=64):
    """Give a whole bin the power at the right edge and reward at the left."""
    require(isinstance(stride,int) and stride>0 and N%stride==0, "Bad bin width")
    grid = list(range(stride,N,stride))
    den = SCALE*len(totals)
    caps = [F(uniform_column(N,h,allowed,totals)+len(totals),den) for h in grid]
    failures = F(sum(k>allowed for k in totals),len(totals))
    caps = [min(failures,v) for v in caps]+[failures]
    rewards = [F(N-h+stride-1,N) for h in grid+[N]]
    return bounds(caps,rewards)


def frontier(records, ids, plan):
    spec = plan['policy']['priority_one']
    a, n = spec['census'], spec['lengths'][0]
    allowed = N-plan['target']
    pairs = []
    for row in records:
        for q in row['checks']:
            if q['step'] < plan['start']:
                continue
            err = bits(q['errors'])
            k = int(err.sum())
            pairs.append((k,int(err[ids[:a]].sum())))
            if k <= allowed:
                break
    grid = list(range(1024,N,1024))
    den = SCALE*len(pairs)
    curve = [sum(floor_power(power(N,h,allowed,k,True)) for k,_ in pairs) for h in grid]
    rewards = [F(N-h,N) for h in grid]
    low,_ = bounds([F(v,den) for v in curve],rewards)
    # Simultaneously enlarge each cumulative cap by the same rounding margin.
    high,upper = bounds([F(v+len(pairs),den) for v in curve],rewards)
    powers = [floor_power(power(N-a,n-a,allowed-c,k-c,False)) for k,c in pairs]
    ranked = F(N-n,N)*F(sum(powers),den)
    failures = [(k,c) for k,c in pairs if k > allowed]
    _, any_length = all_lengths([k for k,_ in pairs],allowed)
    require(low <= any_length, "Inconsistent bounds")
    return dict(checks=len(pairs), failures=len(failures), census=a, length=n,
                share_of_fail_errors=sum(c for _,c in failures)/sum(k for k,_ in failures)
                if failures else None,
                uniform_single=[interval(low)[0],interval(high)[1]],
                uniform_adaptive_upper=interval(upper)[1],
                uniform_all_lengths_upper=interval(any_length)[1],
                strict_all_lengths=ranked>any_length,
                priority_single=[interval(ranked)[0],interval(ranked+F(1,SCALE))[1]],
                strict=ranked>upper)


def main():
    plan = read(DEV/'freeze.json')['tasks']
    rows = [json.loads(s) for s in (OUT/'attempts.jsonl').read_text().splitlines()]
    result = {}
    for task, settings in plan.items():
        full = [r for r in rows if r['arm']=='full' and r['task']==task]
        require(len(full)==20, "Incomplete full trajectories")
        ids = rank_ids(read(OUT/f'{task}-rank.json'))
        result[task] = frontier(full,ids,settings)
    print(json.dumps(dict(scale=SCALE,tasks=result),sort_keys=True,indent=2))


if __name__ == '__main__':
    main()
