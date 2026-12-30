"""Freeze goals before any policy fitting. Times are observations, not replay targets."""
import argparse
import json
from pathlib import Path
import torch
from .data import panels
from .training import TASKS, attempt

HERE = Path(__file__).parent


def pilot(root):
    torch.set_num_threads(1)
    rows = {}
    for name in TASKS:
        data = panels(name,root)
        for arm in ("Continue","Record"):
            attempt(name,data,"warm",0,2.,arm)
        records = []
        for i in range(12):
            pair = {a:attempt(name,data,"pilot",i,2.,a) for a in
                    (("Continue","Record") if i%2==0 else ("Record","Continue"))}
            r = pair["Record"]
            records.append(dict(seed=r["seed"],counts=[round(520*a) for a in r["accuracy"]],
                                training_ns=pair["Continue"]["elapsed_ns"],
                                curvature_ns=r["probe_ns"],instrumented_ns=r["elapsed_ns"]))
        rows[name] = dict(target=sorted(max(r["counts"]) for r in records)[5],pilots=records)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    args = parser.parse_args()
    result = pilot(args.root)
    path = HERE/"pilot.json"
    if path.exists():
        for task, old in json.loads(path.read_text()).items():
            if (result[task]["target"]!=old["target"] or
                [r["counts"] for r in result[task]["pilots"]]!=[r["counts"] for r in old["pilots"]]):
                raise ValueError("Pilot curves changed")
        print("Pilot counts reproduced")
    else:
        with path.open("x") as f:
            json.dump(result,f,indent=2)
            f.write("\n")
