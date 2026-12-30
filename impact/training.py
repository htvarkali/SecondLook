"""Run one real trajectory. Instrument only work the chosen policy actually does."""
from time import perf_counter_ns as tick

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from extensions.training import BATCH, D, T, curvature, gradient_control
from frontiers.transfer.experiment import _observe

TASKS = ("letter", "isolet")
SPLITS = ("pilot", "warm", "fit", "tune", "test", "check")
ARMS = ("Continue", "Fixed", "Cheap", "Wait", "WaitAll", "Control", "Selective", "Certified")


def seed_of(task, split, index):
    if type(index) is not int or not 0 <= index < 10000:
        raise ValueError("Bad seed index")
    return 610000000 + 100000*SPLITS.index(split) + 10000*TASKS.index(task) + index


def attempt(task, data, split, index, target, arm="Record", runtime=None):
    if arm not in (*ARMS, "Record") or (arm not in ("Continue","Record") and runtime is None):
        raise ValueError("Missing policy or unknown arm")
    (x,y), (u,v), secondary = data
    seed = seed_of(task, split, index)
    start = tick()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = nn.Sequential(nn.Linear(x.shape[1],128), nn.GELU(), nn.Linear(128,64),
                              nn.GELU(), nn.Linear(64,26)).float()
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    batches = torch.randint(len(y), (D, BATCH), generator=torch.Generator().manual_seed(
        seed + 1_000_000_000))
    limit = runtime.fixed if arm == "Fixed" else D
    probe_ns = paid_ns = screen_ns = check_ns = observe_ns = 0
    history, cheap, state, extra, control = [], [], [], [], []
    routed = bought = defer = False
    forced = 0
    previous = hit = None
    for step in range(D+1):
        if step % 5 == 0:
            with torch.no_grad():
                logits = model(u)
                loss = F.cross_entropy(logits,v).item()
                acc = (logits.argmax(1) == v).sum().item()/len(v)
            if not np.isfinite(loss):
                raise ArithmeticError("Nonfinite loss")
            history.append(acc)
            if acc >= target:
                hit = step
                break
            if step == limit:
                break
            if arm not in ("Continue","Fixed") and step <= T:
                before = tick()
                previous = _observe(model,opt,x,y,loss,acc,previous,cheap,state,step)
                observe_ns += tick()-before
            if step == T and arm not in ("Continue","Fixed"):
                if arm == "Record":
                    before = tick()
                    extra = curvature(model,x[:BATCH],y[:BATCH],previous[1],seed+2_000_000_000).tolist()
                    probe_ns = tick()-before
                    control = gradient_control(model,x,y,previous[1])
                else:
                    before = tick()
                    if arm == "WaitAll":
                        routed = True
                    else:
                        limit, routed = runtime.screen(cheap, arm != "Cheap")
                    defer = routed and arm in ("Wait","WaitAll")
                    if defer:
                        limit = D
                    screen_ns += tick()-before
                    if routed and not defer:
                        if arm == "Certified":
                            before = tick()
                            forced = runtime.check(cheap)
                            check_ns = tick()-before
                        if forced:
                            limit = runtime.cutoff if forced > 0 else T
                        else:
                            bought = True
                            before = tick()
                            signal = (gradient_control(model,x,y,previous[1]) if arm == "Control"
                                      else curvature(model,x[:BATCH],y[:BATCH],previous[1],
                                                     seed+2_000_000_000).tolist())
                            probe_ns = tick()-before
                            before = tick()
                            limit = runtime.paid(cheap+signal, arm == "Control")
                            paid_ns = tick()-before
            if defer and step == 15:
                before = tick()
                limit = runtime.wait(cheap+[acc])
                screen_ns += tick()-before
            if limit == step:
                break
        ids = batches[step]
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(x[ids]),y[ids]).backward()
        opt.step()
    total = tick()-start
    if arm != "Record":
        return dict(task=task, seed=seed, index=index, arm=arm, limit=limit, stop=step,
                    accuracy=history, solved=hit is not None, routed=routed, bought=bought, forced=int(forced),
                    observe_ns=observe_ns, screen_ns=screen_ns, check_ns=check_ns,
                    probe_ns=probe_ns, paid_ns=paid_ns, elapsed_ns=total)
    if not np.isfinite(cheap+extra+control).all():
        raise ArithmeticError("Nonfinite features")
    secondary_acc = None
    if hit is not None and split == "test":
        with torch.no_grad():
            a,b = secondary
            secondary_acc = (model(a).argmax(1)==b).sum().item()/len(b)
    return dict(cell=task,seed=seed,index=index,split=split,target=target,method="Record",
                hit=hit,stop=step,accuracy=history,cheap=cheap if len(cheap)==24 else [],
                extra=extra,control=control,secondary=secondary_acc,
                elapsed_ns=total,probe_ns=probe_ns,observe_ns=observe_ns)
