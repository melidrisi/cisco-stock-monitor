"""
Hyperparameter sweep for the independent DQN baseline (self-play), scored on speed of learning.

    python tune_dqn.py --iters 2000 --seeds 2

For each config and game it reports the iteration at which the efficient outcome is first reached
(`good`, see compare.py), when learning stabilizes, and the final welfare. Configs are ranked by
mean `good` iteration on Chicken (DQN never reaches mutual cooperation in the gate PD), with
stabilization time and welfare as tie-breakers.
"""
import argparse
import itertools
import json
import os
from functools import partial
from multiprocessing import Pool

import numpy as np

import agents
from dqn import DQN
from run_experiments import play
from compare import metrics

GRID = {
    "eps_decay_steps": [3000, 8000, 15000],
    "lr": [5e-4, 1e-3],
    "target_every": [250, 1000],
}


def job(args):
    cfg, game, seed, iters = args
    agents.AGENTS["DQN"] = partial(DQN, **cfg)
    R, _ = play(game, "DQN", "DQN", iters, seed)
    return json.dumps(cfg, sort_keys=True), game, seed, metrics(game, R)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--out", default="../results/dqn_tuning.json")
    args = ap.parse_args()
    cfgs = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    jobs = [(c, g, s, args.iters) for c in cfgs for g in ("chicken", "gate_pd") for s in range(args.seeds)]
    res = {}
    with Pool() as pool:
        for key, g, s, m in pool.imap_unordered(job, jobs):
            res.setdefault(key, {}).setdefault(g, []).append(m)
            print(key, g, s, m, flush=True)
    big = 10 ** 6
    rows = []
    for key, d in res.items():
        ch, pd = d.get("chicken", []), d.get("gate_pd", [])
        rows.append({
            "cfg": json.loads(key),
            "chicken_good": float(np.mean([m["good"] or args.iters for m in ch])),
            "chicken_stable": float(np.mean([m["stabilize"] or args.iters for m in ch])),
            "chicken_welfare": float(np.mean([m["welfare"] for m in ch])),
            "pd_stable": float(np.mean([m["stabilize"] or args.iters for m in pd])),
            "pd_welfare": float(np.mean([m["welfare"] for m in pd])),
        })
    rows.sort(key=lambda r: (r["chicken_good"], r["chicken_stable"] + r["pd_stable"], -r["chicken_welfare"]))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(rows, open(args.out, "w"), indent=1)
    print("\nrank  cfg                                                    chicken good  chicken stable  chicken welfare  pd stable  pd welfare")
    for i, r in enumerate(rows):
        c = r["cfg"]
        print(f"{i + 1:4d}  decay={c['eps_decay_steps']:5d} lr={c['lr']:.0e} target={c['target_every']:4d}"
              f"{r['chicken_good']:22.0f}{r['chicken_stable']:16.0f}{r['chicken_welfare']:17.2f}{r['pd_stable']:11.0f}{r['pd_welfare']:12.2f}")


if __name__ == "__main__":
    main()
