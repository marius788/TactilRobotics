#!/usr/bin/env python3
"""Experiment: Greifen zerbrechlicher Objekte mit vs. ohne Tastsinn (skriptierte Regler, keine gelernte Policy).
  python experiment.py --n 100 --out results.json
"""
import argparse, json
from multiprocessing import Pool
import numpy as np
import umi_sim


def run(args):
    seed, strategy, squeeze = args
    if squeeze is not None:
        umi_sim.VISION_SQUEEZE = squeeze
    m = umi_sim.run_episode(seed, strategy, True, render=False)["meta"]
    return dict(seed=seed, strategy=strategy, squeeze=squeeze, success=m["success"], lifted=m["lifted"],
                crushed=m["crushed"], fmax=m["max_normal_force"], crush_force=m["object"]["crush_force"],
                obj=m["object"]["type"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=5000)
    ap.add_argument("--out", default="results.json")
    a = ap.parse_args()
    jobs = [(a.seed + i, "tactile", None) for i in range(a.n)]
    squeezes = [0.001, 0.002, 0.004, 0.006, 0.008, 0.010]
    jobs += [(a.seed + i, "vision", s) for s in squeezes for i in range(a.n)]
    with Pool(4) as p:
        rows = p.map(run, jobs, chunksize=4)
    summ = []
    for key in [("tactile", None)] + [("vision", s) for s in squeezes]:
        r = [x for x in rows if (x["strategy"], x["squeeze"]) == key]
        summ.append(dict(strategy=key[0], squeeze_mm=None if key[1] is None else key[1] * 1000, n=len(r),
                         success=float(np.mean([x["success"] for x in r])),
                         dropped=float(np.mean([not x["lifted"] for x in r])),
                         crushed=float(np.mean([x["crushed"] for x in r])),
                         fmax_median=float(np.median([x["fmax"] for x in r]))))
    for s in summ:
        print(s)
    json.dump(dict(summary=summ, rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
