"""
Experiment E3 (EAAI): Modern Neural Streaming Baselines on SARCOS (21D -> 7D)
- Online MLP (Adam, 2x128 ReLU, online running standardization)
- Online Deep Ensemble (5 independent MLPs, predictive mean & variance, PICP +-2sigma)
Uses the same single-pass SARCOS stream as kCELL & gpCELL.
Default protocol: duplicate-free split (--split original reproduces the earlier results).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.stats
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from tqdm import trange

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sarcos_data import SPLITS, load_sarcos_raw


class RunningStandardizer:
    """Online Welford standardization so neural baselines are evaluated fairly on unscaled SARCOS."""
    def __init__(self, dim: int, eps: float = 1e-6):
        self.n = 0
        self.mean = np.zeros(dim, dtype=np.float64)
        self.m2 = np.zeros(dim, dtype=np.float64)
        self.eps = eps

    def update(self, x: np.ndarray):
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        delta2 = x - self.mean
        self.m2 += delta * delta2

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.n < 2:
            return x.astype(np.float32)
        std = np.sqrt(self.m2 / (self.n - 1) + self.eps)
        return ((x - self.mean) / std).astype(np.float32)


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def load_sarcos(dataset_dir: Path, split: str = "duplicate_free"):
    train, test = load_sarcos_raw(dataset_dir, split)
    X_train, y_train = train[:, :21].astype(np.float64), train[:, 21:].astype(np.float64)
    X_test, y_test = test[:, :21].astype(np.float64), test[:, 21:].astype(np.float64)
    return X_train, y_train, X_test, y_test


def eval_ensemble(models, x_scaler, y_scaler, X_test, y_test):
    X_z = torch.from_numpy(x_scaler.transform(X_test))
    y_std = np.sqrt(y_scaler.m2 / max(y_scaler.n - 1, 1) + y_scaler.eps)
    preds = []
    with torch.no_grad():
        for m in models:
            p_z = m(X_z).numpy()
            p = p_z * y_std + y_scaler.mean
            preds.append(p)
    preds = np.stack(preds, axis=0)  # (M, N_test, 7)
    mu = preds.mean(axis=0)
    mae = float(mean_absolute_error(y_test, mu))
    rmse = float(root_mean_squared_error(y_test, mu))
    out = {"mae": mae, "rmse": rmse}
    if len(models) > 1:
        var = preds.var(axis=0, ddof=1) + 1e-8
        std = np.sqrt(var)
        picp = np.mean((y_test >= mu - 2.0 * std) & (y_test <= mu + 2.0 * std), axis=0)
        abs_err = np.abs(y_test - mu)
        rho_flat, pval_flat = scipy.stats.spearmanr(var.ravel(), abs_err.ravel())
        # Notebook convention (Cell 10/14): sample-wise mean across the 7 joints
        rho_mean, pval_mean = scipy.stats.spearmanr(var.mean(axis=1), abs_err.mean(axis=1))
        out["picp_per_joint"] = [round(float(v), 4) for v in picp]
        out["picp_mean"] = round(float(picp.mean()), 4)
        out["spearman_var_err_sample_mean"] = round(float(rho_mean), 4)
        out["spearman_pval_sample_mean"] = float(pval_mean)
        out["spearman_var_err_flat"] = round(float(rho_flat), 4)
        out["spearman_pval_flat"] = float(pval_flat)
    return out


def run_online_neural(
    X_train, y_train, X_test, y_test, n_members: int, lr: float = 1e-3, hidden: int = 128, eval_freq: int = 2000
):
    in_dim, out_dim = X_train.shape[1], y_train.shape[1]
    models = []
    opts = []
    for k in range(n_members):
        torch.manual_seed(42 + k)
        m = MLP(in_dim, out_dim, hidden=hidden)
        models.append(m)
        opts.append(torch.optim.Adam(m.parameters(), lr=lr))
    loss_fn = nn.MSELoss()

    x_scaler = RunningStandardizer(in_dim)
    y_scaler = RunningStandardizer(out_dim)

    n_train = len(X_train)
    preq_errors = np.zeros(n_train, dtype=np.float64)
    preq_nb_errors = np.zeros(n_train, dtype=np.float64)
    history = []

    t0 = time.perf_counter()
    for i in trange(n_train, desc=f"Online {'MLP' if n_members == 1 else f'DeepEnsemble({n_members})'}"):
        xi_raw, yi_raw = X_train[i], y_train[i]
        # 1. Prequential prediction BEFORE update
        if x_scaler.n >= 2:
            xz = torch.from_numpy(x_scaler.transform(xi_raw)).unsqueeze(0)
            y_std = np.sqrt(y_scaler.m2 / (y_scaler.n - 1) + y_scaler.eps)
            with torch.no_grad():
                ps = [m(xz).squeeze(0).numpy() * y_std + y_scaler.mean for m in models]
            yhat = np.mean(ps, axis=0)
            preq_errors[i] = float(np.abs(yhat - yi_raw).mean())
            preq_nb_errors[i] = float(np.abs((yhat - yi_raw).mean()))
        else:
            preq_errors[i] = float(np.abs(yi_raw).mean())
            preq_nb_errors[i] = float(np.abs(yi_raw.mean()))

        # 2. Update scalers & single online Adam step per member
        x_scaler.update(xi_raw)
        y_scaler.update(yi_raw)
        if x_scaler.n >= 2:
            xz = torch.from_numpy(x_scaler.transform(xi_raw)).unsqueeze(0)
            yz = torch.from_numpy(y_scaler.transform(yi_raw)).unsqueeze(0)
            for m, opt in zip(models, opts):
                opt.zero_grad()
                pred = m(xz)
                loss = loss_fn(pred, yz)
                loss.backward()
                opt.step()

        if (i + 1) % eval_freq == 0:
            ev = eval_ensemble(models, x_scaler, y_scaler, X_test, y_test)
            history.append({"step": i + 1, "mae": ev["mae"], "rmse": ev["rmse"]})

    elapsed = time.perf_counter() - t0
    final_ev = eval_ensemble(models, x_scaler, y_scaler, X_test, y_test)

    # Notebook convention (Cell 20/37): nanmean of |mean(yhat - y)|
    preq_auc_notebook = float(np.mean(preq_nb_errors))
    preq_mae_mean = float(np.mean(preq_errors))
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    win = 2000
    if n_train >= win:
        kernel = np.ones(win) / win
        smoothed = np.convolve(preq_errors, kernel, mode="valid")
        preq_auc_trapz = float(trapz_fn(smoothed) / len(smoothed))
    else:
        preq_auc_trapz = preq_mae_mean

    return {
        "model": f"Online MLP (2x{hidden})" if n_members == 1 else f"Online Deep Ensemble ({n_members}x MLP 2x{hidden})",
        "n_members": n_members,
        "n_params_total": sum(p.numel() for m in models for p in m.parameters()),
        "n_train": n_train,
        "runtime_sec": round(elapsed, 2),
        "throughput_it_s": round(n_train / elapsed, 2),
        "preq_auc_notebook": round(preq_auc_notebook, 4),
        "preq_mae_mean": round(preq_mae_mean, 4),
        "preq_auc_smoothed": round(preq_auc_trapz, 4),
        "test_mae": round(final_ev["mae"], 4),
        "test_rmse": round(final_ev["rmse"], 4),
        **{k: v for k, v in final_ev.items() if k not in ("mae", "rmse")},
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-steps", type=int, default=0, help="0 = full training stream")
    parser.add_argument("--split", choices=SPLITS, default="duplicate_free", help="SARCOS protocol (see sarcos_data.py)")
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    ds_dir = here.parent / "online_stationary_modeling_gp_cell" / "datasets"
    X_train, y_train, X_test, y_test = load_sarcos(ds_dir, args.split)
    if args.max_steps > 0:
        X_train, y_train = X_train[: args.max_steps], y_train[: args.max_steps]

    torch.set_num_threads(2)
    res_mlp = run_online_neural(X_train, y_train, X_test, y_test, n_members=1, lr=args.lr)
    res_ens = run_online_neural(X_train, y_train, X_test, y_test, n_members=5, lr=args.lr)

    out = {"online_mlp": res_mlp, "deep_ensemble_5": res_ens}
    # The file without suffix holds the earlier results on the original split.
    suffix = "" if args.split == "original" else f"_{args.split}"
    out_path = here / f"results_E3_deep_ensemble{suffix}.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== E3 SUMMARY ===")
    for k, v in out.items():
        print(f"{v['model']}: MAE={v['test_mae']} | RMSE={v['test_rmse']} | PreqNB={v['preq_auc_notebook']} | PreqMAE={v['preq_mae_mean']} | Time={v['runtime_sec']}s ({v['throughput_it_s']} it/s) | PICP={v.get('picp_per_joint', 'N/A')} | Spearman={v.get('spearman_var_err_sample_mean', 'N/A')}")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
