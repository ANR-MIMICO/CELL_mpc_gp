"""
Experiment E15 (EAAI): two controls on SARCOS (duplicate-free split and held-out trajectory blocks A).
  mlp_*      the sequential MLP of E3 with other learning rates, and with replay of 32 random past samples per step
             (the whole stream is stored); each network sees the stream once
  ensemble_lr1e4  the 5-network ensemble of E3 with learning rate 1e-4
  kcell_both kCELL whose single covering expert always updates its linear model. In the released rule, it updates
             either its shape (positive feedback) or its linear model (negative feedback), never both.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import inspect
import json
import textwrap
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

import cell.trainers.online_trainer as ot  # needs the repository root on PYTHONPATH
import exp_E11_sarcos_local_gp as e11
from exp_E3_sarcos_deep_ensemble import MLP, RunningStandardizer, eval_ensemble, run_online_neural

MLPS = dict(mlp_lr1e3=(1e-3, 1), mlp_lr3e4=(3e-4, 1), mlp_lr1e4=(1e-4, 1), mlp_replay_lr1e3=(1e-3, 32), mlp_replay_lr3e4=(3e-4, 32))


def run_mlp(name, split, seed):
    lr, batch = MLPS[name]
    X, Y, Xt, Yt = e11.load_split(split)
    torch.manual_seed(seed)
    rng, net = np.random.default_rng(seed), MLP(21, 7)
    opt, sx, sy, err = torch.optim.Adam(net.parameters(), lr=lr), RunningStandardizer(21), RunningStandardizer(7), []
    for i in range(len(X)):
        if i >= 2:
            with torch.no_grad():
                p = net(torch.from_numpy(sx.transform(X[i]))).numpy()
            err.append(np.abs(p * np.sqrt(sy.m2 / (sy.n - 1) + sy.eps) + sy.mean - Y[i]).mean())
        sx.update(X[i]), sy.update(Y[i])
        if i >= 1:
            k = np.array([i]) if batch == 1 else rng.integers(0, i + 1, batch)
            loss = ((net(torch.from_numpy(sx.transform(X[k]))) - torch.from_numpy(sy.transform(Y[k]))) ** 2).mean()
            opt.zero_grad(), loss.backward(), opt.step()
    return dict(eval_ensemble([net], sx, sy, Xt, Yt), preq_mae=float(np.mean(err)))


def run_ensemble(name, split, seed):
    r = run_online_neural(*e11.load_split(split), n_members=5, lr=1e-4)
    return dict(mae=r["test_mae"], rmse=r["test_rmse"], preq_mae=r["preq_mae_mean"])


def run_kcell(name, split, seed):
    if name == "kcell_both":
        src = textwrap.dedent(inspect.getsource(ot.OnlineTrainer.learn_one))
        old = "should_update_model = Ci.item() < 0"
        assert src.count(old) == 1
        scope = dict(vars(ot))
        exec(src.replace(old, "should_update_model = True"), scope)
        e11.CachedKCellSarcos.learn_one = scope["learn_one"]
    if split != "dedup":  # run_cached_kcell_timing always loads the duplicate-free split
        load = e11.load_split
        e11.load_split = lambda _: load(split)
    r = e11.run_cached_kcell_timing()
    return dict(mae=r["test_mae"], rmse=r["test_rmse"], preq_mae=r["preq_mae"], agents=r["agents"])


def run(job):
    name, split, seed = job
    torch.set_num_threads(1)
    t = time.time()
    r = (run_mlp if name in MLPS else run_ensemble if name == "ensemble_lr1e4" else run_kcell)(name, split, seed)
    return dict(model=name, split=split, seed=seed, **{k: r.get(k) for k in ("mae", "rmse", "preq_mae", "agents")}, seconds=round(time.time() - t))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["kcell_both", "ensemble_lr1e4", *MLPS])
    p.add_argument("--seeds", type=int, nargs="+", default=[42], help="networks only")
    p.add_argument("--splits", nargs="+", default=["dedup", "blocks"])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default=str(Path(__file__).with_name("results_E15_sarcos_mlp_tuning_and_specialization.json")))
    a = p.parse_args()
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(run, (m, s, k)) for m in a.models for s in a.splits for k in a.seeds]):
            rows.append(f.result())
            print(rows[-1], flush=True)
    Path(a.out).write_text(json.dumps(sorted(rows, key=lambda r: (r["split"], r["model"])), indent=1))
