"""Independent enumeration of schedules and possible post-hit trajectories."""
from fractions import Fraction
from itertools import product
from random import Random
from unittest import TestCase

from .censored import bounds, solve


def schedules(grid):
    for mask in range(1 << (len(grid)-2)):
        yield [0]+[t for j,t in enumerate(grid[1:-1]) if mask & (1 << j)]+[grid[-1]]


def evaluate(paths, selected, a, v):
    work = detections = 0
    for path in paths:
        for t in selected:
            work += v
            if t in path:
                detections += 1
                break
        work += a*t
    return Fraction(work, detections) if detections else None


def possible(grid, hit):
    if hit is None:
        return [set()]
    later = [t for t in grid if t > hit]
    return [{hit}.union(t for t,b in zip(later,flags) if b)
            for flags in product((False, True),repeat=len(later))]


class CensoredTests(TestCase):
    def test_every_completion(self):
        grid = [0,2,5,8]
        for hits in product([*grid,None], repeat=2):
            paths = list(product(*(possible(grid,h) for h in hits)))
            for selected in schedules(grid):
                values = [evaluate(p, selected, 3, 7) for p in paths]
                finite = [r for r in values if r is not None]
                actual = bounds(hits,grid,selected,3,7)
                self.assertEqual(actual[0], min(finite,default=None))
                self.assertEqual(actual[1], None if None in values else max(values))

    def test_brute_force_winner(self):
        rng = Random(551)
        for length in range(2,11):
            for _ in range(15):
                grid = [0]+sorted(rng.sample(range(1,100), length-1))
                hits = rng.choices([None,*grid], k=12)
                paths = [{t} if t is not None else set() for t in hits]
                a = Fraction(rng.randrange(1,30),rng.randrange(1,8))
                v = rng.randrange(1,25)
                choices = [(evaluate(paths,s,a,v),mask,s) for mask,s in enumerate(schedules(grid))]
                optimum = min((x for x in choices if x[0] is not None), default=choices[0])
                self.assertEqual(solve(hits,grid,a,v), optimum[2])

    def test_mandatory_endpoints_and_impossibility(self):
        self.assertEqual(solve([None,None], [0,5,10],3,4),[0,10])
        self.assertEqual(bounds([None],[0,5],[0,5],3,4),(None,None))
        self.assertEqual(bounds([5],[0,5,10],[0,10],3,4),(Fraction(38),None))
        self.assertEqual(bounds([0,5,None],[0,5],[0,5],3,4),(Fraction(25),)*2)
        self.assertEqual(solve([0,0], [0,5,10],3,4),[0,10])
        self.assertEqual(solve([5], frozenset((0,5,10)),3,4),[0,5,10])

    def test_exact_tie_and_large_costs(self):
        # Both costs per success are 32 at prices 1 and 11.
        grid = [0,1,2]
        hits = [1,2,2,2]
        self.assertEqual(bounds(hits,grid,grid,1,11)[1],Fraction(32))
        self.assertEqual(bounds(hits,grid,[0,2],1,11)[1],Fraction(32))
        self.assertEqual(solve(hits,grid,1,10),grid)
        self.assertEqual(solve(hits,grid,1,11),[0,2])
        self.assertEqual(solve(hits,grid,1,12),[0,2])
        scale = 1 << 100
        self.assertEqual(solve([1,1,2,None],grid,scale,3*scale),solve([1,1,2,None],grid,1,3))

    def test_malformed(self):
        for hits,grid,a,v in [([], [0,5],1,1),([3],[0,5],1,1),([0],[0,0],1,1),
                              ([0],[5,10],1,1),([0],[0,5],0,1),([0],[0,5],1,-1)]:
            with self.assertRaises(ValueError):
                solve(hits,grid,a,v)
        for schedule in ([5,10],[0,5],[0,2,10],[0,5,5,10]):
            with self.assertRaises(ValueError):
                bounds([5],[0,5,10],schedule,1,2)
