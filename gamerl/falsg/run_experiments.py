"""
Run repeated stochastic games between agents and plot the average reward per iteration.

    python run_experiments.py                        # full sweep (both games, all matchups)
    python run_experiments.py --games gate_pd --iters 1000 --runs 3

Outputs go to results/: <game>__<A>_vs_<B>.npy (runs x iters x 2), summary.csv, and PNG plots.
"""
import argparse
import itertools
import os
import time
from multiprocessing import Pool

import numpy as np

from envs import GAMES, STAY
from agents import AGENTS

MATCHUPS = [("FAL-SG", "FAL-SG"), ("Q", "Q"), ("WoLF-PHC", "WoLF-PHC"),
            ("FAL-SG", "Q"), ("FAL-SG", "WoLF-PHC")]


def play(game, a_name, b_name, iters, seed, slip=0.2, verbose=False):
    env = GAMES[game](slip=slip, seed=seed)
    def make(name, s):
        kw = {"grid": (env.W, env.H)} if name in ("FAL-SG", "DQN") else {}
        return AGENTS[name](seed=s, **kw)
    agents = [make(a_name, seed * 2 + 1), make(b_name, seed * 2 + 2)]
    rets = np.zeros((iters, 2))
    modes = []
    for it in range(iters):
        views = env.reset()
        for ag in agents:
            ag.begin_episode()
        done = False
        while not done:
            acts = [STAY if views[i][2] else agents[i].act(views[i]) for i in range(2)]
            nviews, r, done = env.step(acts)
            for i in range(2):
                if not views[i][2]:
                    agents[i].observe(views[i], acts[i], r[i], nviews[i], nviews[i][2])
            views = nviews
        f = [env.path_features(0), env.path_features(1)]
        inf = [env.path_info(0), env.path_info(1)]
        agents[0].end_episode(f[0], f[1], env.ret[0], env.ret[1], env.traj[0][-1], inf[1])
        agents[1].end_episode(f[1], f[0], env.ret[1], env.ret[0], env.traj[1][-1], inf[0])
        rets[it] = env.ret
        modes.append(tuple(getattr(a, "mode", "-") for a in agents))
        if verbose and (it + 1) % 100 == 0:
            w = rets[it - 99: it + 1].mean(0)
            info = [f"K={a.my_abs.k}" if hasattr(a, "my_abs") and a.ready else "" for a in agents]
            print(f"  it {it + 1:5d} avg(last100) {w[0]:6.2f} {w[1]:6.2f} modes {modes[-1]} {info}")
    return rets, agents


def _job(args):
    game, a, b, iters, seed = args
    rets, _ = play(game, a, b, iters, seed)
    return (game, a, b, seed), rets


def smooth(x, w=50):
    k = np.ones(w) / w
    return np.convolve(x, k, mode="valid")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="+", default=list(GAMES))
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    jobs = [(g, a, b, args.iters, s) for g in args.games for (a, b) in MATCHUPS for s in range(args.runs)]
    t0 = time.time()
    results = {}
    with Pool(args.procs) as pool:
        for (game, a, b, seed), rets in pool.imap_unordered(_job, jobs):
            results.setdefault((game, a, b), {})[seed] = rets
            print(f"done {game} {a} vs {b} seed {seed} ({time.time() - t0:.0f}s)", flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = ["game,player_A,player_B,A_last500,B_last500,A_first200,B_first200"]
    for game in args.games:
        fig, axes = plt.subplots(1, len(MATCHUPS), figsize=(4.2 * len(MATCHUPS), 3.6), sharey=True)
        for ax, (a, b) in zip(axes, MATCHUPS):
            R = np.stack([results[(game, a, b)][s] for s in sorted(results[(game, a, b)])])
            np.save(os.path.join(args.out, f"{game}__{a}_vs_{b}.npy"), R)
            mean = R.mean(0)
            lab_a = f"{a} (A)" if a == b else a
            lab_b = f"{b} (B)" if a == b else b
            ax.plot(smooth(mean[:, 0]), label=lab_a)
            ax.plot(smooth(mean[:, 1]), label=lab_b, alpha=0.8)
            ax.set_title(f"{a} vs {b}", fontsize=10)
            ax.set_xlabel("iteration")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8, loc="lower right")
            rows.append(f"{game},{a},{b},{mean[-500:, 0].mean():.2f},{mean[-500:, 1].mean():.2f},"
                        f"{mean[:200, 0].mean():.2f},{mean[:200, 1].mean():.2f}")
        axes[0].set_ylabel("avg reward per iteration (50-iter window)")
        fig.suptitle(f"{game}: mean over {args.runs} runs")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"{game}.png"), dpi=130)
        plt.close(fig)
    with open(os.path.join(args.out, "summary.csv"), "w") as f:
        f.write("\n".join(rows) + "\n")
    print("\n".join(rows))
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
