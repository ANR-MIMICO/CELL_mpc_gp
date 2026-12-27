"""
Experiment E1 (EAAI): Per-Rule Ablation Study of kCELL on SARCOS (21D -> 7D)
Isolates the exact individual impact of kCELL's mechanisms:
  1. Full kCELL (baseline configuration from paper)
  2. w/o Uselessness (no agent pruning: confidence_destroy_th = 1e9)
  3. w/o Creation Gain Guard (gain_th = -1e9)
  4. w/o RLS Forgetting (pure OLS: forgetting = 1.0)
  5. w/o Welford Shape Update (agent ellipsoids frozen at creation)
  6. Past-only baseline (short-term Ridge baseline fitted without the current sample),
     with unchanged settings and with settings retuned on prequential error
Default protocol: duplicate-free split (--split original reproduces the earlier results).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from tqdm import trange

# Ensure 02_code/cell is on sys.path
CELL_ROOT = Path(__file__).resolve().parents[3]
if str(CELL_ROOT) not in sys.path:
    sys.path.insert(0, str(CELL_ROOT))

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sarcos_data import SPLITS, load_sarcos_raw, stream_order
from cell.agents.linear_agent import LinearAgent
from cell.trainers.online_trainer import OnlineTrainer
from mpcell.wrappers.batch_prediction_wrapper import LinearBatchPredictorWrapper


class FrozenShapeLinearAgent(LinearAgent):
    """Ablation variant: updates RLS internal model normally, but freezes Welford (mu, Sigma)."""
    def learn_one(self, x_new, y_new, update_model=True, update_spatialization=True):
        return super().learn_one(x_new, y_new, update_model=update_model, update_spatialization=False)


class PastOnlyBaselineTrainer(OnlineTrainer):
    """Fits the short-term baseline on past samples only (the reference trainer includes the current one)."""
    def _local_baseline(self, x_test):
        X, y = self.short_term_buffer_data
        return self.agent_cls(X[:-1], y[:-1], **self.agent_kwargs).predict_one(x_test)


def load_sarcos(dataset_dir: Path, split: str = "duplicate_free"):
    train, test = load_sarcos_raw(dataset_dir, split)
    # Keep native float64 from .mat matching online_stationary_modeling.ipynb (crucial for RLS numerical stability)
    X_train = torch.as_tensor(train[:, :21], dtype=torch.float64)
    y_train = torch.as_tensor(train[:, 21:], dtype=torch.float64)
    X_test = torch.as_tensor(test[:, :21], dtype=torch.float64)
    y_test = test[:, 21:].astype(np.float64)
    return X_train, y_train, X_test, y_test


def evaluate_kcell(trainer: OnlineTrainer, X_test: torch.Tensor, y_test: np.ndarray, b_size: int = 256):
    orig_cls = trainer.agent_cls
    try:
        if issubclass(orig_cls, LinearAgent):
            trainer.agent_cls = LinearAgent
        predictor = LinearBatchPredictorWrapper(trainer, predict_deltas=False)
        n_test = X_test.shape[0]
        preds = []
        with torch.no_grad():
            for start in range(0, n_test, b_size):
                preds.append(predictor.predict_batch(X_test[start : start + b_size]))
    finally:
        trainer.agent_cls = orig_cls
    y_pred = torch.vstack(preds).numpy()
    return {
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "rmse": float(root_mean_squared_error(y_test, y_pred)),
    }


def run_variant(name: str, cfg: dict, X_train: torch.Tensor, y_train: torch.Tensor, X_test: torch.Tensor, y_test: np.ndarray, eval_freq: int = 5000):
    in_dim, out_dim = X_train.shape[1], y_train.shape[1]
    torch.manual_seed(42)
    np.random.seed(42)

    trainer = cfg.get("trainer_cls", OnlineTrainer)(
        in_dim=in_dim,
        out_dim=out_dim,
        agent_cls=cfg["agent_cls"],
        neighbor_confidence=0.9999999,
        min_points=in_dim + 1,
        confidence_forget=0.1,
        confidence_norm_steepness=1.0,
        confidence_destroy_th=cfg["confidence_destroy_th"],
        gain_th=cfg["gain_th"],
        jitter=1e-4,
        kernel_lengthscale=3.0,
        agent_kwargs=dict(forgetting=cfg["forgetting"]),
    )

    n_train = len(X_train)
    preq_errors = np.full(n_train, np.nan, dtype=np.float64)
    preq_nb_errors = np.full(n_train, np.nan, dtype=np.float64)
    total_created = 0
    total_destroyed = 0
    history = []

    t0 = time.perf_counter()
    for i in trange(n_train, desc=name):
        x_new = X_train[i].view(1, -1)
        y_new = y_train[i].view(1, -1)
        if trainer.n_agents > 0:
            with torch.no_grad():
                y_pred = trainer.predict_one(x_new)
            preq_errors[i] = float(torch.abs(y_pred - y_new).mean().item())
            preq_nb_errors[i] = float(torch.abs((y_pred - y_new).mean()).item())
        n_before = trainer.n_agents
        info = trainer.learn_one(x_new, y_new)
        n_dest = int(info.get("n_destroyed", 0))
        total_destroyed += n_dest
        total_created += max(0, trainer.n_agents - n_before + n_dest)

        if (i + 1) % eval_freq == 0 and trainer.n_agents > 0:
            ev = evaluate_kcell(trainer, X_test, y_test)
            history.append({"step": i + 1, "mae": round(ev["mae"], 4), "rmse": round(ev["rmse"], 4), "n_agents": trainer.n_agents})

    elapsed = time.perf_counter() - t0
    final_ev = evaluate_kcell(trainer, X_test, y_test)
    valid_preq = preq_errors[~np.isnan(preq_errors)]
    valid_preq_nb = preq_nb_errors[~np.isnan(preq_nb_errors)]
    return {
        "variant": name,
        "n_train": n_train,
        "test_mae": round(final_ev["mae"], 4),
        "test_rmse": round(final_ev["rmse"], 4),
        "preq_auc_notebook": round(float(valid_preq_nb.mean()), 4),
        "preq_mae_mean": round(float(valid_preq.mean()), 4),
        "final_agents": int(trainer.n_agents),
        "total_created": int(total_created),
        "total_destroyed": int(total_destroyed),
        "runtime_sec": round(elapsed, 2),
        "throughput_it_s": round(n_train / elapsed, 2),
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-steps", type=int, default=0, help="0 = full training stream")
    parser.add_argument("--split", choices=SPLITS, default="duplicate_free", help="SARCOS protocol (see sarcos_data.py)")
    parser.add_argument("--order", choices=("file", "blocks", "shuffle"), default="file", help="Training stream order")
    parser.add_argument("--order-seed", type=int, default=1)
    parser.add_argument("--only", type=str, default="", help="Comma-separated variant keys")
    parser.add_argument("--out", type=str, default="", help="Optional custom JSON output path")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    here = Path(__file__).resolve().parent
    ds_dir = here.parent / "online_stationary_modeling_gp_cell" / "datasets"
    X_train, y_train, X_test, y_test = load_sarcos(ds_dir, args.split)
    if args.order != "file":
        idx = torch.as_tensor(stream_order(len(X_train), args.order, args.order_seed))
        X_train, y_train = X_train[idx], y_train[idx]
    if args.max_steps > 0:
        X_train, y_train = X_train[: args.max_steps], y_train[: args.max_steps]

    variants = {
        "full_kcell": dict(agent_cls=LinearAgent, confidence_destroy_th=0.0, gain_th=0.6, forgetting=0.99),
        "no_pruning": dict(agent_cls=LinearAgent, confidence_destroy_th=1e9, gain_th=0.6, forgetting=0.99),
        "no_gain_guard": dict(agent_cls=LinearAgent, confidence_destroy_th=0.0, gain_th=-1e9, forgetting=0.99),
        "no_rls_forgetting": dict(agent_cls=LinearAgent, confidence_destroy_th=0.0, gain_th=0.6, forgetting=1.0),
        "no_welford_shape": dict(agent_cls=FrozenShapeLinearAgent, confidence_destroy_th=0.0, gain_th=0.6, forgetting=0.99),
        "past_only_baseline": dict(trainer_cls=PastOnlyBaselineTrainer, agent_cls=LinearAgent, confidence_destroy_th=0.0, gain_th=0.6, forgetting=0.99),
        "past_only_baseline_retuned": dict(trainer_cls=PastOnlyBaselineTrainer, agent_cls=LinearAgent, confidence_destroy_th=1e9, gain_th=-1e9, forgetting=0.99),
    }

    selected = [k.strip() for k in args.only.split(",") if k.strip()] if args.only else list(variants.keys())
    # The files without suffix hold the earlier results on the original split.
    suffix = "" if args.split == "original" else f"_{args.split}"
    if args.order != "file":
        suffix += f"_{args.order}{args.order_seed}"
    if args.out:
        out_path = Path(args.out)
    elif len(selected) == 1:
        out_path = here / f"results_E1_{selected[0]}{suffix}.json"
    else:
        out_path = here / f"results_E1_kcell_ablation{suffix}.json"
    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    for key in selected:
        results[key] = run_variant(key, variants[key], X_train, y_train, X_test, y_test)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        r = results[key]
        print(f"[{key}] MAE={r['test_mae']} | RMSE={r['test_rmse']} | PreqNB={r['preq_auc_notebook']} | Agents={r['final_agents']} (created={r['total_created']}, pruned={r['total_destroyed']}) | Time={r['runtime_sec']}s ({r['throughput_it_s']} it/s)")

    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
