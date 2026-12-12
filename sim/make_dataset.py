#!/usr/bin/env python3
"""Erzeugt N erfolgreiche Demonstrationen (Tastsinn-Strategie) im folder-Format, parallel.
  python make_dataset.py --out sim_raw --episodes 30 --workers 3
"""
import argparse, json
from multiprocessing import Pool
from pathlib import Path
import umi_sim

def work(args):
    seed, out = args
    ep = umi_sim.run_episode(seed, "tactile", False)
    if not ep["meta"]["success"]:
        return None
    d = Path(out) / f"tmp_{seed:05d}"
    umi_sim.save_episode(ep, d)
    return str(d)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with Pool(a.workers) as p:
        dirs = [d for d in p.map(work, [(a.seed + i, str(a.out)) for i in range(int(a.episodes * 1.15) + 1)]) if d]
    dirs = sorted(dirs)[: a.episodes]
    for i, d in enumerate(dirs):
        Path(d).rename(a.out / f"episode_{i:03d}")
    for left in a.out.glob("tmp_*"):
        import shutil; shutil.rmtree(left)
    print(f"{len(dirs)} Episoden -> {a.out}")
