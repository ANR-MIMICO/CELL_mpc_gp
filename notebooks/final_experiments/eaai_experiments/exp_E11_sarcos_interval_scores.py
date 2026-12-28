"""
Experiment E11, interval scores (EAAI): width of the +-2 sigma intervals, CRPS and negative log predictive density
(NLPD) on duplicate-free SARCOS, for the models of the uncertainty table. Gaussian scores per joint, averaged over
samples and joints. Online LGP and batch rBCM are run again; gpCELL and the MLP ensemble use saved test predictions
(.npz files with test means and variances).
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import norm

import exp_E11_sarcos_local_gp as e11


def scores(P, V, Y):
    s = np.sqrt(np.maximum(V, 1e-12))
    z = (Y - P) / s
    crps = s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
    nlpd = 0.5 * np.log(2 * np.pi * s**2) + 0.5 * z**2
    # one scale factor per joint, fitted on one half of the test set and evaluated on the other half
    half = np.random.default_rng(0).permutation(len(Y))
    a, b = half[::2], half[1::2]
    k = np.quantile(np.abs(z[a]), 0.9545, axis=0) / 2
    return dict(mae=float(np.abs(P - Y).mean()), picp=float((np.abs(z) <= 2).mean()), width=float(4 * s.mean()),
                crps=float(crps.mean()), nlpd=float(nlpd.mean()), nlpd_median=float(np.median(nlpd)),
                scaled_picp=float((np.abs(z[b]) <= 2 * k).mean()), scaled_width=float((4 * k * s[b]).mean()), scale=k.round(2).tolist())


def rerun(name):
    base = e11.eval_prob_metrics
    e11.eval_prob_metrics = lambda P, V, Y: dict(base(P, V, Y), **{"scores": scores(P, V, Y)})
    r = e11.run_online_lgp_on_split("dedup", n_max=50, w_gen=0.65, top_k=5) if name == "online_lgp" else e11.run_rbcm_on_split("dedup")
    return name, dict(r["scores"], picp_table=r["picp_mean"])


if __name__ == "__main__":
    out = {}
    Y = np.asarray(e11.load_split("dedup")[3], float)
    for name, path in zip(("gpcell", "mlp_ensemble"), sys.argv[1:3]):
        z = np.load(path)
        P, V = (z["mean"], z["var"]) if "mean" in z else (z["P"], z["V"])
        out[name] = scores(P.astype(float), V.astype(float), Y)
    with ProcessPoolExecutor(2) as ex:
        out.update(ex.map(rerun, ("online_lgp", "batch_rbcm")))
    for k, v in out.items():
        print(k, v)
    Path(__file__).with_name("results_E11_sarcos_interval_scores.json").write_text(json.dumps(out, indent=1))
