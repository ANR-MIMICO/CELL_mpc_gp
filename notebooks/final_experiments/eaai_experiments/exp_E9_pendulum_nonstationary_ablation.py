"""
Fast M1 Non-stationary Pendulum Gravity-Shift Per-Rule Ablation (g = 10 -> 4 -> 20 m/s^2,
3 x 5,000 OU steps, overlapping inputs, 5 seeds) + Global RLS / Global RLS (gamma=0.99)
+ fast Pendulum Exploration LOO check (Uniform 5 seeds + Disagreement/Distance/FullExploit seeds 42-43).
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import gymnasium as gym
import numpy as np
import torch

from mpcell.common.random_process import OrnsteinUhlenbeckProcess
from exp_E9_pendulum_diagnostics import (
    CachedTrainer,
    make_pendulum_test_set,
    run_nonstat_pendulum_ablation,
    run_pendulum_explore_loo,
)


def run_global_rls(job):
    forgetting, seed = job
    gravities = (10.0, 4.0, 20.0)
    steps_per_stage = 5000
    test_sets = {g: make_pendulum_test_set(g) for g in gravities}

    P = np.eye(5) * 1e3
    W = np.zeros((5, 3))
    stage_active_mae, stage_preq_mae, stage_post500_mae = [], [], []
    for st_idx, g in enumerate(gravities):
        env = gym.make("Pendulum-v1", max_episode_steps=200, g=g)
        process = OrnsteinUhlenbeckProcess(theta=10, sigma=4, mu=0)
        np.random.seed(100 * st_idx + seed)
        obs, _ = env.reset(seed=100 * st_idx + seed)
        preq = []
        for _ in range(steps_per_stage):
            a = np.clip(process.sample(), -2, 2)  # torque actually applied by the environment
            nxt, _, done, truncated, _ = env.step(a)
            x = np.hstack([obs, a, 1.0])
            y = nxt - obs
            pred = x @ W
            preq.append(float(np.abs(pred - y).mean()))
            k = P @ x
            k /= forgetting + x @ k
            W = W + np.outer(k, y - pred)
            P = (P - np.outer(k, x @ P)) / forgetting
            P = 0.5 * (P + P.T)
            obs = nxt
            if done or truncated:
                obs, _ = env.reset()
        Xt, Yt = test_sets[g]
        Xa = np.c_[Xt, np.ones(len(Xt))]
        stage_active_mae.append(float(np.abs(Xa @ W - Yt).mean()))
        stage_preq_mae.append(float(np.mean(preq)))
        stage_post500_mae.append(float(np.mean(preq[:500])))
    return {
        "variant": f"global_rls_{forgetting:g}", "seed": seed,
        "stage_active_mae": stage_active_mae,
        "mean_active_mae_postshift": float(np.mean(stage_active_mae[1:])),
        "stage_preq_mae": stage_preq_mae,
        "mean_preq_postshift": float(np.mean(stage_preq_mae[1:])),
        "post_shift_500_mae": stage_post500_mae,
        "mean_post_shift_500": float(np.mean(stage_post500_mae[1:])),
    }


def main():
    out_dir = Path(__file__).resolve().parent
    t0 = time.perf_counter()
    seeds = [42, 43, 44, 45, 46]
    variants = ["full", "no_gain_guard", "no_rls_forgetting", "no_welford_shape", "no_pruning"]

    # First run 5 global RLS refs + 25 kCELL ablation runs (fast with einsum!)
    rows, rls_rows = [], []
    with ProcessPoolExecutor(max_workers=8) as ex:
        f_abl = {ex.submit(run_nonstat_pendulum_ablation, (v, s)): (v, s) for v in variants for s in seeds}
        f_rls = {ex.submit(run_global_rls, (fg, s)): (fg, s) for fg in (1.0, 0.99) for s in seeds}
        for fut in as_completed({**f_abl, **f_rls}):
            r = fut.result()
            if fut in f_abl:
                rows.append(r)
                print(
                    f"[Abl] {r['variant']:18s} s={r['seed']} active={[round(x,4) for x in r['stage_active_mae']]} "
                    f"post500={r['mean_post_shift_500']:.4f} preq23={r['mean_preq_postshift']:.4f} "
                    f"ag={r['stage_agents']} pr={r['stage_pruned']} LOO={r['loo_pct']:.1f}% ({r['elapsed_s']}s)",
                    flush=True,
                )
            else:
                rls_rows.append(r)
                print(
                    f"[RLS] {r['variant']:18s} s={r['seed']} active={[round(x,4) for x in r['stage_active_mae']]} "
                    f"post500={r['mean_post_shift_500']:.4f}",
                    flush=True,
                )

    print("\n=== SUMMARY: Non-stationary Pendulum Gravity-Shift Ablation (g=10->4->20, 5 seeds) ===")
    summary = {}
    for v in variants:
        sub = [r for r in rows if r["variant"] == v]
        s0 = [r["stage_active_mae"][0] for r in sub]
        s1 = [r["stage_active_mae"][1] for r in sub]
        s2 = [r["stage_active_mae"][2] for r in sub]
        p5 = [r["mean_post_shift_500"] for r in sub]
        pq = [r["mean_preq_postshift"] for r in sub]
        ag = [r["stage_agents"][-1] for r in sub]
        lo = [r["loo_pct"] for r in sub]
        pr = [sum(r["stage_pruned"]) for r in sub]
        summary[v] = {
            "g10_mean": float(np.mean(s0)), "g10_std": float(np.std(s0, ddof=1)),
            "g4_mean": float(np.mean(s1)), "g4_std": float(np.std(s1, ddof=1)),
            "g20_mean": float(np.mean(s2)), "g20_std": float(np.std(s2, ddof=1)),
            "post500_mean": float(np.mean(p5)), "post500_std": float(np.std(p5, ddof=1)),
            "preq23_mean": float(np.mean(pq)), "preq23_std": float(np.std(pq, ddof=1)),
            "final_agents_mean": float(np.mean(ag)), "final_agents_std": float(np.std(ag, ddof=1)),
            "total_pruned_mean": float(np.mean(pr)),
            "loo_pct_mean": float(np.mean(lo)), "loo_pct_std": float(np.std(lo, ddof=1)),
        }
        print(
            f"  {v:18s} | g10={np.mean(s0):.4f}+-{np.std(s0,ddof=1):.4f} | "
            f"g4={np.mean(s1):.4f}+-{np.std(s1,ddof=1):.4f} | "
            f"g20={np.mean(s2):.4f}+-{np.std(s2,ddof=1):.4f} | "
            f"post500={np.mean(p5):.4f}+-{np.std(p5,ddof=1):.4f} | "
            f"preq23={np.mean(pq):.4f}+-{np.std(pq,ddof=1):.4f} | "
            f"agents={np.mean(ag):.0f}+-{np.std(ag,ddof=1):.0f} | pruned={np.mean(pr):.0f} | LOO={np.mean(lo):.1f}%"
        )
    for fg in (1.0, 0.99):
        vn = f"global_rls_{fg:g}"
        sub = [r for r in rls_rows if r["variant"] == vn]
        s0 = [r["stage_active_mae"][0] for r in sub]
        s1 = [r["stage_active_mae"][1] for r in sub]
        s2 = [r["stage_active_mae"][2] for r in sub]
        p5 = [r["mean_post_shift_500"] for r in sub]
        summary[vn] = {
            "g10_mean": float(np.mean(s0)), "g10_std": float(np.std(s0, ddof=1)),
            "g4_mean": float(np.mean(s1)), "g4_std": float(np.std(s1, ddof=1)),
            "g20_mean": float(np.mean(s2)), "g20_std": float(np.std(s2, ddof=1)),
            "post500_mean": float(np.mean(p5)), "post500_std": float(np.std(p5, ddof=1)),
        }
        print(
            f"  {vn:18s} | g10={np.mean(s0):.4f}+-{np.std(s0,ddof=1):.4f} | "
            f"g4={np.mean(s1):.4f}+-{np.std(s1,ddof=1):.4f} | "
            f"g20={np.mean(s2):.4f}+-{np.std(s2,ddof=1):.4f} | "
            f"post500={np.mean(p5):.4f}+-{np.std(p5,ddof=1):.4f}"
        )

    # Also measure Uniform Pendulum Exploration LOO across all 5 seeds (runs in ~5 seconds!)
    exp_u = []
    with ProcessPoolExecutor(max_workers=5) as ex:
        for r in ex.map(run_pendulum_explore_loo, [("Uniform", s) for s in seeds]):
            exp_u.append(r)
            print(f"[Explore Uniform] s={r['seed']} LOO={r['loo_pct']:.2f}% ({r['n2plus']}/{r['total']}) ag={r['agents']} ({r['elapsed_s']}s)", flush=True)

    (out_dir / "results_E9_pendulum_nonstationary_ablation.json").write_text(
        json.dumps({"rows": rows, "rls_rows": rls_rows, "explore_uniform": exp_u, "summary": summary, "wall_s": round(time.perf_counter() - t0, 1)}, indent=2),
        encoding="utf-8",
    )
    print(f"DONE all M1 nonstat ablation in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
