"""One-shot benchmark of a policy-preserving acceleration."""
import argparse
import os
from pathlib import Path
from unittest.mock import patch

from design import (TASKS, SOURCE, REPEATS, HERE, FROZEN, settings, sha, orders,
                    seed, underlying, policy)
import cutoff
import campaign as c
import study


def collect(args):
    c.torch.set_num_threads(1)
    c.torch.set_num_interop_threads(1)
    c.torch.use_deterministic_algorithms(True)
    meta = settings()
    if meta["signature"] != c.signature() or not cutoff.native_available():
        raise RuntimeError("Check frozen study dependencies and native build")
    binary = Path(os.environ["SECONDLOOK_CUTOFF_LIB"])
    folder = args.out
    folder.mkdir(exist_ok=False, parents=True)
    c.save(folder/"session.json", dict(
        freeze=FROZEN, library=sha(binary), sources={n:sha(HERE.parent/n) for n in SOURCE},
        signature=c.signature(), utc=c.now(), load=os.getloadavg()))
    data = {}
    for task in TASKS:
        c.warm(task)
        data[task] = c.data(getattr(args, task), task, True)
    rotation = {task:list(orders(task)) for task in TASKS}
    for i in range(REPEATS):
        for task in (TASKS if i%2==0 else TASKS[::-1]):
            for arm in rotation[task][i]:
                plan = policy(meta["tasks"][task], arm)
                function = c.search.cutoffs if arm=="legacy" else cutoff.cutoffs
                # The same frozen study.tables function resolves this one global.
                with patch.object(study, "cutoffs", function):
                    row = c.trial(task, seed(task,i), underlying(arm), *data[task], plan)
                name = f"{i:02d}-{task}-{arm}"
                c.dump(folder/(name+".json.gz"), dict(row, variant=arm))
                print(name,flush=True)
    files = {p.name:sha(p) for p in sorted(folder.iterdir())}
    c.save(folder/"complete.json", dict(utc=c.now(), files=files))
    print(sha(folder/"complete.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for task in TASKS:
        parser.add_argument("--"+task,type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    collect(parser.parse_args())
