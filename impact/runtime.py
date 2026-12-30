"""Use the same full-input tree backend for the baseline and filtered controller."""
from time import perf_counter_ns as tick
import numpy as np
from diagnostics.policies.policy import CUTS, T, U, information
from .filter import build, build_point


class Runtime:
    def __init__(self, bundle):
        before = tick()
        p = bundle.primary
        self.cutoff = p.cutoff
        self.fixed = p.base.choices["Fixed"].cutoff
        self.price = p.price
        self.floor = p.gate_floor
        self.j = tuple(CUTS).index(p.cutoff)
        if p.price is not None:
            self.cheap = build_point(p.base.models["TimeCheap"])
            self.rich = build_point(p.base.models["TimeRich"])
            self.control = build_point(bundle.control.base.models["TimeRich"])
        self.delayed = None if p.delay is None else build_point(p.delay)
        self.compile_ns = tick()-before
        before = tick()
        self.check = build(p)
        self.filter_ns = tick()-before

    def _limit(self, estimates, t):
        idx = self.j - int(t == U)
        cost = estimates[len(estimates)//2+idx] * (self.cutoff-t)
        return self.cutoff if self.price*estimates[idx] > cost else t

    def screen(self, cheap, gate):
        if self.price is None:
            return self.cutoff, False
        pred = self.cheap(cheap)
        routed = False
        if gate:
            value = information(pred[None,:self.j+1],CUTS[:self.j+1],self.price)
            routed = bool(value[0] > self.floor)
        return self._limit(pred,T), routed

    def paid(self, rich, control):
        return self._limit((self.control if control else self.rich)(rich),T)

    def wait(self, later):
        return self.cutoff if self.delayed is None else self._limit(self.delayed(later),U)
