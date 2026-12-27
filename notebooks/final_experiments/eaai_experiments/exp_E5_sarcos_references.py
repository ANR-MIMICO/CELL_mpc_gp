"""
Experiment E5 (EAAI): simple SARCOS references for every split.
- Global RLS: one online affine model per output, no forgetting (single pass)
- Offline k-NN: stores the full training set; raw or standardized inputs
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from sarcos_data import IN_DIM, SPLITS, load_sarcos_raw


def scores(pred, y):
    err = pred - y
    return {"test_mae": round(float(np.abs(err).mean()), 4), "test_rmse": round(float(np.sqrt((err**2).mean(0)).mean()), 4)}


def global_rls(X, y, X_test, y_test, p0=1e3):
    Z, Z_test = np.c_[X, np.ones(len(X))], np.c_[X_test, np.ones(len(X_test))]
    P, theta = np.eye(Z.shape[1]) * p0, np.zeros((Z.shape[1], y.shape[1]))
    preq = np.empty_like(y)
    for i, (z, target) in enumerate(zip(Z, y)):
        preq[i] = z @ theta - target
        gain = P @ z
        gain /= 1.0 + z @ gain
        theta -= np.outer(gain, preq[i])
        P -= np.outer(gain, z @ P)
    return {**scores(Z_test @ theta, y_test), "preq_mae_mean": round(float(np.abs(preq).mean()), 4)}


def knn(X, y, X_test, y_test, k, standardize):
    scale = X.std(0) if standardize else 1.0
    _, idx = cKDTree(X / scale).query(X_test / scale, k=[*range(1, k + 1)])
    return scores(y[idx].mean(1), y_test)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    args = parser.parse_args()
    ds_dir = HERE.parent / "online_stationary_modeling_gp_cell" / "datasets"
    out = {}
    for split in args.splits:
        train, test = (a.astype(np.float64) for a in load_sarcos_raw(ds_dir, split))
        data = train[:, :IN_DIM], train[:, IN_DIM:], test[:, :IN_DIM], test[:, IN_DIM:]
        out[split] = {
            "n_train": len(train),
            "n_test": len(test),
            "global_rls": global_rls(*data),
            "knn1_raw": knn(*data, 1, False),
            "knn1_standardized": knn(*data, 1, True),
            "knn3_standardized": knn(*data, 3, True),
        }
        print(split, json.dumps(out[split]))
    path = HERE / "results_E5_sarcos_references.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {path}")


if __name__ == "__main__":
    main()
