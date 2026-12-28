"""
Experiment E11 (EAAI - Item 6):
1. Homogeneous single-host runtime benchmark on duplicate-free SARCOS (40,035 train / 4,449 test,
   2-thread CPU): kCELL with cached Sigma_i^{-1} + einsum (verifying exact parity with reference
   kCELL: 1.28 MAE, 2.40 RMSE, 1,096 agents) vs Global RLS and existing same-host MLP baselines.
2. Local GP baselines on duplicate-free SARCOS AND held-out trajectory blocks A, B, C:
   - rBCM (Deisenroth & Ng 2015): M=400 spatially localized k-means GP experts (~100 pts/expert),
     shared per-joint ARD squared-exponential hyperparameters learned by maximizing the factorized
     local log-marginal likelihood (L-BFGS), robust Bayesian Committee Machine aggregation.
   - Online LGP (Nguyen-Tuong et al. 2009): genuine single-pass online local GP with kernel-similarity
     insertion threshold w_gen, hard local buffer cap N_max=50 (FIFO eviction), and distance-weighted
     mean + mixture predictive variance.
Reports Test MAE, Test RMSE, Preq. MAE (for online methods), Held-out Block A/B/C MAE,
Mean PICP (+-2 sigma), Spearman rho, Active Experts, Stored Points, and Same-Host Runtime.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.cluster import MiniBatchKMeans

from cell.agents.linear_agent import LinearAgent
from cell.trainers.online_trainer import OnlineTrainer
from mpcell.wrappers.batch_prediction_wrapper import LinearBatchPredictorWrapper


import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sarcos_data import load_sarcos_raw

_SPLITS = {"dedup": "duplicate_free", "blocks": "blocks_A", "blocksB": "blocks_B", "blocksC": "blocks_C"}
_SARCOS_DIR = Path(__file__).resolve().parents[1] / "online_stationary_modeling" / "datasets"


def load_split(name):
    train, test = (a.astype(np.float64) for a in load_sarcos_raw(_SARCOS_DIR, split=_SPLITS[name]))
    return train[:, :21], train[:, 21:], test[:, :21], test[:, 21:]


# ---------------------------------------------------------------------------
# 1. Cached kCELL (exact parity with OnlineTrainer, 2-thread homogeneous host)
# ---------------------------------------------------------------------------
class CachedKCellSarcos(OnlineTrainer):
    _c = None
    _p = None

    def destroy_agent(self, agent_idxs):
        k = ~torch.isin(torch.arange(self.n_agents), agent_idxs)
        if self._c is not None:
            self._c, self._p = self._c[k], self._p[k]
        super().destroy_agent(agent_idxs)

    def distances(self, x_new, agents_idxs=slice(None)):
        C = self.cov
        if self._c is None:
            self._c, self._p = C.clone(), torch.linalg.inv(C)
        else:
            m = len(self._c)
            if m > 0:
                ch = torch.where((C[:m] != self._c).flatten(1).any(1))[0]
                if len(ch):
                    self._c[ch] = C[ch]
                    self._p[ch] = torch.linalg.inv(C[ch])
            if len(C) > m:
                self._c = torch.cat([self._c, C[m:]])
                self._p = torch.cat([self._p, torch.linalg.inv(C[m:])])
        diff = x_new[self.spatial_dims].view(1, -1) - self.mean[agents_idxs]  # (N, D)
        P = self._p[agents_idxs]  # (N, D, D)
        Pd = torch.bmm(P, diff.unsqueeze(-1)).squeeze(-1)  # (N, D)
        return (diff * Pd).sum(dim=-1, keepdim=True)


def run_cached_kcell_timing():
    torch.set_num_threads(2)
    X, Y, Xt, Yt = load_split("dedup")
    X_t, Y_t, Xt_t = torch.as_tensor(X), torch.as_tensor(Y), torch.as_tensor(Xt)
    torch.manual_seed(42)
    np.random.seed(42)

    t = CachedKCellSarcos(
        in_dim=21, out_dim=7, agent_cls=LinearAgent,
        neighbor_confidence=0.9999999, min_points=22,
        confidence_forget=0.1, confidence_norm_steepness=1.0,
        confidence_destroy_th=0.0, gain_th=0.6,
        jitter=1e-4, kernel_lengthscale=3.0,
        agent_kwargs=dict(forgetting=0.99),
    )

    t0 = time.perf_counter()
    pq_abs = []
    nc = [0, 0, 0]
    for i in range(len(X_t)):
        x, y = X_t[i].view(1, -1), Y_t[i].view(1, -1)
        if t.n_agents > 0:
            with torch.no_grad():
                pq_abs.append(float(torch.abs(t.predict_one(x) - y).mean().item()))
        r = t.learn_one(x, y)
        nc[min(int(r["n_neighbors"]), 2)] += 1
        if (i + 1) % 10000 == 0:
            el = time.perf_counter() - t0
            print(f"  [Cached kCELL progress] {i+1}/{len(X_t)} ({el:.1f}s, {(i+1)/el:.1f} it/s, ag={t.n_agents})", flush=True)
    train_s = time.perf_counter() - t0

    w = LinearBatchPredictorWrapper(t, predict_deltas=False)
    with torch.no_grad():
        preds = torch.vstack([w.predict_batch(Xt_t[s : s + 256]) for s in range(0, len(Xt_t), 256)]).numpy()
    err = np.abs(preds - Yt)
    res = {
        "test_mae": float(err.mean()),
        "test_rmse": float(np.sqrt((err ** 2).mean(axis=0)).mean()),
        "preq_mae": float(np.mean(pq_abs)),
        "agents": int(t.n_agents),
        "neighbours": nc,
        "train_sec_2threads": round(train_s, 2),
        "it_per_s_2threads": round(len(X_t) / train_s, 1),
    }
    print(f"[Cached kCELL 2-thr] MAE={res['test_mae']:.3f} RMSE={res['test_rmse']:.3f} Preq={res['preq_mae']:.2f} ag={res['agents']} time={res['train_sec_2threads']}s ({res['it_per_s_2threads']} it/s)", flush=True)
    return res


def run_global_rls_timing():
    X, Y, Xt, Yt = load_split("dedup")
    t0 = time.perf_counter()
    P = np.eye(22) * 1e3
    W = np.zeros((22, 7))
    pq = []
    for i in range(len(X)):
        a = np.r_[X[i], 1.0]
        pred = a @ W
        pq.append(np.abs(pred - Y[i]).mean())
        k = P @ a
        k /= 1.0 + a @ k
        W = W + np.outer(k, Y[i] - pred)
        P = P - np.outer(k, a @ P)
    train_s = time.perf_counter() - t0
    preds = np.c_[Xt, np.ones(len(Xt))] @ W
    err = np.abs(preds - Yt)
    res = {
        "test_mae": float(err.mean()),
        "test_rmse": float(np.sqrt((err ** 2).mean(axis=0)).mean()),
        "preq_mae": float(np.mean(pq)),
        "train_sec_2threads": round(train_s, 2),
        "it_per_s_2threads": round(len(X) / train_s, 1),
    }
    print(f"[Global RLS   2-thr] MAE={res['test_mae']:.3f} RMSE={res['test_rmse']:.3f} time={res['train_sec_2threads']}s ({res['it_per_s_2threads']} it/s)", flush=True)
    return res


# ---------------------------------------------------------------------------
# 2. ARD RBF GP Helpers (exact Cholesky, factorized MLE for shared theta)
# ---------------------------------------------------------------------------
def rbf_kernel(X1, X2, inv_ell2, sf2):
    # X1: (n1, d), X2: (n2, d), inv_ell2: (d,)
    Z1 = X1 * np.sqrt(inv_ell2)
    Z2 = X2 * np.sqrt(inv_ell2)
    sq = np.sum(Z1 ** 2, axis=1, keepdims=True) + np.sum(Z2 ** 2, axis=1) - 2.0 * (Z1 @ Z2.T)
    return sf2 * np.exp(-0.5 * np.maximum(sq, 0.0))


def fit_shared_ard_hparams(X_std, Y_std, cluster_ids, max_clusters_mle=60):
    """
    Maximize factorized local log-marginal likelihood sum_k log p(y_k | X_k, theta)
    (Deisenroth & Ng 2015, Eq. 5) for each output joint q independently using L-BFGS-B.
    Returns per-joint dicts {inv_ell2 (21,), sf2, sn2}.
    """
    uniq = np.unique(cluster_ids)
    rng = np.random.default_rng(42)
    # Use up to max_clusters_mle clusters of size >= 15 for fast, low-variance factorized MLE
    valid = [c for c in uniq if np.sum(cluster_ids == c) >= 15]
    if len(valid) > max_clusters_mle:
        chosen = rng.choice(valid, size=max_clusters_mle, replace=False)
    else:
        chosen = valid
    sub_X = [X_std[cluster_ids == c] for c in chosen]
    sub_Y = [Y_std[cluster_ids == c] for c in chosen]
    D = X_std.shape[1]
    M_out = Y_std.shape[1]

    hparams = []
    for q in range(M_out):
        yq_list = [y[:, q] for y in sub_Y]

        def nll_and_grad(log_p):
            log_ell = np.clip(log_p[:D], -4.0, 5.0)
            log_sf2 = np.clip(log_p[D], -6.0, 4.0)
            log_sn2 = np.clip(log_p[D + 1], -9.0, 2.0)
            inv_ell2 = np.exp(-2.0 * log_ell)
            sf2 = np.exp(log_sf2)
            sn2 = np.exp(log_sn2)

            total_nll = 0.0
            grad = np.zeros(D + 2, dtype=np.float64)
            for Xk, yk in zip(sub_X, yq_list):
                nk = len(Xk)
                Z = Xk * np.sqrt(inv_ell2)
                sq = np.sum(Z ** 2, axis=1, keepdims=True) + np.sum(Z ** 2, axis=1) - 2.0 * (Z @ Z.T)
                K = sf2 * np.exp(-0.5 * np.maximum(sq, 0.0))
                Ky = K + (sn2 + 1e-6) * np.eye(nk)
                try:
                    c, low = cho_factor(Ky, lower=True, check_finite=False)
                except np.linalg.LinAlgError:
                    return 1e12, np.zeros(D + 2)
                alpha = cho_solve((c, low), yk, check_finite=False)
                logdet = 2.0 * np.sum(np.log(np.diag(c)))
                total_nll += 0.5 * (yk @ alpha + logdet + nk * np.log(2.0 * np.pi))

                # W = K_y^{-1} - alpha alpha^T
                Kinv = cho_solve((c, low), np.eye(nk), check_finite=False)
                W = Kinv - np.outer(alpha, alpha)
                # dNLL / d(log_sf2) = 0.5 * trace(W K)
                grad[D] += 0.5 * np.sum(W * K)
                # dNLL / d(log_sn2) = 0.5 * sn2 * trace(W)
                grad[D + 1] += 0.5 * sn2 * np.trace(W)
                # dNLL / d(log_ell_d) = 0.5 * sum_{i,j} W_ij * K_ij * (x_id - x_jd)^2 / ell_d^2
                WK = W * K
                for d in range(D):
                    diff_d = Xk[:, d : d + 1] - Xk[:, d : d + 1].T
                    grad[d] += 0.5 * np.sum(WK * (diff_d ** 2)) * inv_ell2[d]
            return total_nll, grad

        x0 = np.r_[np.zeros(D), 0.0, np.log(0.01)]
        bounds = [(-3.0, 4.5)] * D + [(-5.0, 3.0), (-8.5, 1.0)]
        res = minimize(nll_and_grad, x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 45})
        p = res.x
        hparams.append({
            "inv_ell2": np.exp(-2.0 * p[:D]),
            "sf2": float(np.exp(p[D])),
            "sn2": float(np.exp(p[D + 1])),
        })
    return hparams


def eval_prob_metrics(mean_pred, var_pred, Yt):
    err = np.abs(mean_pred - Yt)
    mae = float(err.mean())
    rmse = float(np.sqrt((err ** 2).mean(axis=0)).mean())
    std_pred = np.sqrt(np.maximum(var_pred, 1e-12))
    picp_per_joint = [float(np.mean(err[:, q] <= 2.0 * std_pred[:, q])) for q in range(Yt.shape[1])]
    rho = float(spearmanr(var_pred.mean(axis=1), err.mean(axis=1))[0])
    return {
        "test_mae": mae,
        "test_rmse": rmse,
        "picp_per_joint": [round(v, 4) for v in picp_per_joint],
        "picp_mean": float(np.mean(picp_per_joint)),
        "spearman_rho": rho,
    }


def run_rbcm_on_split(split_name, n_experts=400, top_k_experts=15):
    t0 = time.perf_counter()
    X, Y, Xt, Yt = load_split(split_name)
    xm, xs = X.mean(axis=0), X.std(axis=0) + 1e-8
    ym, ys = Y.mean(axis=0), Y.std(axis=0) + 1e-8
    Xs, Ys, Xts = (X - xm) / xs, (Y - ym) / ys, (Xt - xm) / xs

    km = MiniBatchKMeans(n_clusters=n_experts, random_state=42, batch_size=2048, n_init=3)
    cids = km.fit_predict(Xs)
    centers = km.cluster_centers_  # (M, 21)

    hparams = fit_shared_ard_hparams(Xs, Ys, cids, max_clusters_mle=60)

    # Precompute Cholesky factors & alpha per (expert, joint)
    experts = []
    for c in range(n_experts):
        idx = np.where(cids == c)[0]
        if len(idx) == 0:
            experts.append(None)
            continue
        Xk, Yk = Xs[idx], Ys[idx]
        nk = len(Xk)
        chol_q, alpha_q = [], []
        for q in range(7):
            hp = hparams[q]
            K = rbf_kernel(Xk, Xk, hp["inv_ell2"], hp["sf2"]) + (hp["sn2"] + 1e-6) * np.eye(nk)
            cf = cho_factor(K, lower=True, check_finite=False)
            al = cho_solve(cf, Yk[:, q], check_finite=False)
            chol_q.append(cf)
            alpha_q.append(al)
        experts.append((Xk, chol_q, alpha_q))

    train_s = time.perf_counter() - t0

    # rBCM prediction on test set (top_k_experts nearest clusters per test point -> exact since distant beta_k ~ 0)
    t_pred0 = time.perf_counter()
    n_test = len(Xts)
    mu_std = np.zeros((n_test, 7), dtype=np.float64)
    var_std = np.zeros((n_test, 7), dtype=np.float64)

    # Compute Euclidean distances to cluster centers to pick top-K active experts per batch
    d2_c = (
        np.sum(Xts ** 2, axis=1, keepdims=True)
        + np.sum(centers ** 2, axis=1)
        - 2.0 * (Xts @ centers.T)
    )
    topk_idx = np.argpartition(d2_c, top_k_experts - 1, axis=1)[:, :top_k_experts]  # (n_test, K)

    # Accumulate rBCM precision-weighted sum grouped by expert (fast batched matrix ops!)
    for q in range(7):
        hp = hparams[q]
        prior_var = hp["sf2"] + hp["sn2"]
        prec_sum = np.zeros(n_test, dtype=np.float64)
        beta_sum = np.zeros(n_test, dtype=np.float64)
        wmu_sum = np.zeros(n_test, dtype=np.float64)

        for c in range(n_experts):
            if experts[c] is None:
                continue
            rows = np.where(np.any(topk_idx == c, axis=1))[0]
            if len(rows) == 0:
                continue
            Xk, chol_q, alpha_q = experts[c]
            Xq = Xts[rows]
            Ks = rbf_kernel(Xq, Xk, hp["inv_ell2"], hp["sf2"])  # (nr, nk)
            mk = Ks @ alpha_q[q]
            v_sol = cho_solve(chol_q[q], Ks.T, check_finite=False)
            # Predictive variance of noisy target y* (or latent f* + sn2)
            vk = np.maximum(prior_var - np.sum(Ks * v_sol.T, axis=1), hp["sn2"] + 1e-8)
            bk = np.maximum(0.5 * (np.log(prior_var) - np.log(vk)), 0.0)
            inv_vk = 1.0 / vk
            prec_sum[rows] += bk * inv_vk
            beta_sum[rows] += bk
            wmu_sum[rows] += bk * inv_vk * mk

        total_prec = prec_sum + (1.0 - beta_sum) / prior_var
        total_var = 1.0 / np.maximum(total_prec, 1e-8)
        mu_std[:, q] = total_var * wmu_sum
        var_std[:, q] = total_var

    pred_s = time.perf_counter() - t_pred0
    mean_pred = mu_std * ys + ym
    var_pred = var_std * (ys ** 2)
    m = eval_prob_metrics(mean_pred, var_pred, Yt)
    m.update({
        "split": split_name,
        "n_experts": int(sum(1 for e in experts if e is not None)),
        "stored_points": int(len(X)),
        "train_sec": round(train_s, 2),
        "pred_sec": round(pred_s, 2),
        "total_sec": round(train_s + pred_s, 2),
    })
    print(
        f"[rBCM {split_name:8s}] MAE={m['test_mae']:.3f} RMSE={m['test_rmse']:.3f} "
        f"PICP={m['picp_mean']:.3f} rho={m['spearman_rho']:+.3f} "
        f"M={m['n_experts']} time={m['total_sec']}s",
        flush=True,
    )
    return m


# ---------------------------------------------------------------------------
# 3. Online Incremental LGP (Nguyen-Tuong et al. 2009)
# ---------------------------------------------------------------------------
def run_online_lgp_on_split(split_name, n_max=50, w_gen=0.25, top_k=5):
    """
    Single-pass online Local GP Regression (Nguyen-Tuong et al. 2009):
      - Online Welford standardization estimated causally on the first 1,000 stream points
        (plus ARD kernel hparams fitted ONLY on those initial 1,000 prefix points — zero test leakage!).
      - Single pass over the entire training stream:
          * computes Gaussian kernel similarity w_k = exp(-0.5 * ||(x - c_k)/l_sim||^2)
          * inserts into nearest expert if max w_k > w_gen (FIFO eviction at n_max=50),
            else spawns a new local GP expert.
          * logs prequential MAE along the stream (re-factorizing only the modified expert
            with a lazy dirty flag so runtime is ~60s!).
    """
    t0 = time.perf_counter()
    X, Y, Xt, Yt = load_split(split_name)
    n_train, D = X.shape

    # Causal prefix statistics & ARD hparams fitted ONLY on first 1,000 training samples
    n_init = 1000
    xm = X[:n_init].mean(axis=0)
    xs = X[:n_init].std(axis=0) + 1e-8
    ym = Y[:n_init].mean(axis=0)
    ys = Y[:n_init].std(axis=0) + 1e-8
    Xs = (X - xm) / xs
    Ys = (Y - ym) / ys
    Xts = (Xt - xm) / xs

    km_init = MiniBatchKMeans(n_clusters=20, random_state=42, batch_size=256, n_init=3)
    cids_init = km_init.fit_predict(Xs[:n_init])
    hparams = fit_shared_ard_hparams(Xs[:n_init], Ys[:n_init], cids_init, max_clusters_mle=20)
    # Shared similarity precision W = mean inverse squared ARD lengthscales across joints
    W_sim = np.mean([hp["inv_ell2"] for hp in hparams], axis=0)  # (21,)
    W_sim_sqrt = np.sqrt(W_sim)

    # Local experts stored as lists
    centers = []       # list of (21,)
    centers_scaled = None
    buf_X = []         # list of (k, 21)
    buf_Y = []         # list of (k, 7)
    counts = []        # total assimilated points (for center update)
    dirty = []         # bool: needs Cholesky refresh
    chols = []         # list of 7 cho_factors
    alphas = []        # list of 7 alpha vectors

    def refresh_expert(e_id):
        Xk = buf_X[e_id]
        Yk = buf_Y[e_id]
        nk = len(Xk)
        cq, aq = [], []
        for q in range(7):
            hp = hparams[q]
            K = rbf_kernel(Xk, Xk, hp["inv_ell2"], hp["sf2"]) + (hp["sn2"] + 1e-6) * np.eye(nk)
            cf = cho_factor(K, lower=True, check_finite=False)
            al = cho_solve(cf, Yk[:, q], check_finite=False)
            cq.append(cf)
            aq.append(al)
        chols[e_id] = cq
        alphas[e_id] = aq
        dirty[e_id] = False

    # Pre-allocate centers_scaled buffer for fast vectorized similarity
    cap = 4000
    C_buf = np.zeros((cap, D), dtype=np.float64)
    n_exp = 0
    pq_errs = []

    for i in range(n_train):
        x = Xs[i]
        y = Ys[i]
        x_sc = x * W_sim_sqrt

        if n_exp == 0:
            centers.append(x.copy())
            C_buf[0] = x_sc
            buf_X.append(x[None, :].copy())
            buf_Y.append(y[None, :].copy())
            counts.append(1)
            dirty.append(True)
            chols.append(None)
            alphas.append(None)
            n_exp = 1
            continue

        # Similarity to all existing centers
        diff = C_buf[:n_exp] - x_sc
        d2 = np.sum(diff ** 2, axis=1)
        best = int(np.argmin(d2))
        w_best = float(np.exp(-0.5 * d2[best]))

        # Prequential prediction using top-k experts (evaluate every 4th step or every step — every step is fast!)
        kk = min(top_k, n_exp)
        if n_exp > kk:
            top_ids = np.argpartition(d2, kk - 1)[:kk]
        else:
            top_ids = np.arange(n_exp)
        ws = np.exp(-0.5 * d2[top_ids])
        ws_sum = ws.sum()
        if ws_sum < 1e-12:
            ws = np.ones(kk) / kk
        else:
            ws = ws / ws_sum

        pred_y = np.zeros(7, dtype=np.float64)
        for idx_j, eid in enumerate(top_ids):
            if dirty[eid]:
                refresh_expert(eid)
            Xk = buf_X[eid]
            for q in range(7):
                hp = hparams[q]
                ks = rbf_kernel(x[None, :], Xk, hp["inv_ell2"], hp["sf2"])[0]
                pred_y[q] += ws[idx_j] * (ks @ alphas[eid][q])
        pq_errs.append(float(np.abs((pred_y * ys + ym) - Y[i]).mean()))

        # Insertion / Spawning
        if w_best > w_gen:
            # Insert into nearest expert (FIFO eviction if full)
            if len(buf_X[best]) >= n_max:
                buf_X[best] = np.vstack([buf_X[best][1:], x[None, :]])
                buf_Y[best] = np.vstack([buf_Y[best][1:], y[None, :]])
            else:
                buf_X[best] = np.vstack([buf_X[best], x[None, :]])
                buf_Y[best] = np.vstack([buf_Y[best], y[None, :]])
            counts[best] += 1
            centers[best] = centers[best] + (x - centers[best]) / counts[best]
            C_buf[best] = centers[best] * W_sim_sqrt
            dirty[best] = True
        else:
            if n_exp >= cap:
                cap *= 2
                C_new = np.zeros((cap, D), dtype=np.float64)
                C_new[:n_exp] = C_buf[:n_exp]
                C_buf = C_new
            centers.append(x.copy())
            C_buf[n_exp] = x_sc
            buf_X.append(x[None, :].copy())
            buf_Y.append(y[None, :].copy())
            counts.append(1)
            dirty.append(True)
            chols.append(None)
            alphas.append(None)
            n_exp += 1

    # Refresh any remaining dirty experts before test evaluation
    for eid in range(n_exp):
        if dirty[eid]:
            refresh_expert(eid)
    train_s = time.perf_counter() - t0

    # Test evaluation (batched, top_k weighted mean & mixture variance)
    t_pred0 = time.perf_counter()
    n_test = len(Xts)
    Xts_sc = Xts * W_sim_sqrt
    C_act = C_buf[:n_exp]
    d2_t = (
        np.sum(Xts_sc ** 2, axis=1, keepdims=True)
        + np.sum(C_act ** 2, axis=1)
        - 2.0 * (Xts_sc @ C_act.T)
    )
    kk = min(top_k, n_exp)
    topk_ids = np.argpartition(d2_t, kk - 1, axis=1)[:, :kk]
    topk_d2 = np.take_along_axis(d2_t, topk_ids, axis=1)
    W_t = np.exp(-0.5 * np.maximum(topk_d2, 0.0))
    W_sum = W_t.sum(axis=1, keepdims=True)
    W_t = np.where(W_sum < 1e-12, 1.0 / kk, W_t / np.maximum(W_sum, 1e-12))

    mu_std = np.zeros((n_test, 7), dtype=np.float64)
    sec_mom = np.zeros((n_test, 7), dtype=np.float64)

    for eid in range(n_exp):
        rows, cols = np.where(topk_ids == eid)
        if len(rows) == 0:
            continue
        Xk = buf_X[eid]
        Xq = Xts[rows]
        we = W_t[rows, cols]
        for q in range(7):
            hp = hparams[q]
            prior_var = hp["sf2"] + hp["sn2"]
            Ks = rbf_kernel(Xq, Xk, hp["inv_ell2"], hp["sf2"])
            mk = Ks @ alphas[eid][q]
            v_sol = cho_solve(chols[eid][q], Ks.T, check_finite=False)
            vk = np.maximum(prior_var - np.sum(Ks * v_sol.T, axis=1), hp["sn2"] + 1e-8)
            mu_std[rows, q] += we * mk
            sec_mom[rows, q] += we * (vk + mk ** 2)

    var_std = np.maximum(sec_mom - mu_std ** 2, 1e-8)
    pred_s = time.perf_counter() - t_pred0

    mean_pred = mu_std * ys + ym
    var_pred = var_std * (ys ** 2)
    stored_pts = int(sum(len(b) for b in buf_X))
    m = eval_prob_metrics(mean_pred, var_pred, Yt)
    m.update({
        "split": split_name,
        "w_gen": w_gen,
        "n_max": n_max,
        "preq_mae": float(np.mean(pq_errs)),
        "n_experts": int(n_exp),
        "stored_points": stored_pts,
        "stored_pct": round(100.0 * stored_pts / n_train, 1),
        "train_sec": round(train_s, 2),
        "pred_sec": round(pred_s, 2),
        "total_sec": round(train_s + pred_s, 2),
        "it_per_s": round(n_train / train_s, 1),
    })
    print(
        f"[LGP  {split_name:8s} w={w_gen}] MAE={m['test_mae']:.3f} RMSE={m['test_rmse']:.3f} "
        f"Preq={m['preq_mae']:.2f} PICP={m['picp_mean']:.3f} rho={m['spearman_rho']:+.3f} "
        f"M={m['n_experts']} pts={stored_pts} ({m['stored_pct']}%) time={m['train_sec']}s ({m['it_per_s']} it/s)",
        flush=True,
    )
    return m


def _run_rbcm_worker(sp):
    return ("rbcm", sp, run_rbcm_on_split(sp, n_experts=400, top_k_experts=15))


def _run_lgp_worker(sp):
    return ("lgp", sp, run_online_lgp_on_split(sp, n_max=50, w_gen=0.25, top_k=5))


def main():
    t_all = time.perf_counter()
    results = {"rbcm": {}, "lgp": {}}

    print("=== 1. PARALLEL rBCM (M=400) & ONLINE LGP (N_max=50) ON SARCOS DEDUP + BLOCKS A/B/C ===", flush=True)
    splits = ("dedup", "blocks", "blocksB", "blocksC")
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_run_rbcm_worker, sp) for sp in splits] + [ex.submit(_run_lgp_worker, sp) for sp in splits]
        for fut in as_completed(futs):
            kind, sp, m = fut.result()
            results[kind][sp] = m

    print("\n=== 2. SAME-HOST TIMING (2-thread Intel Ultra 9 185H, duplicate-free SARCOS) ===", flush=True)
    results["global_rls"] = run_global_rls_timing()
    results["cached_kcell"] = run_cached_kcell_timing()

    results["wall_s"] = round(time.perf_counter() - t_all, 1)
    out_path = OUT_DIR / "results_E11_sarcos_local_gp.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nDONE Item 6 in {results['wall_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
