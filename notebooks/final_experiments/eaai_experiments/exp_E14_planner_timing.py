"""Experiment E14, timing (EAAI): time per decision of the CEM planner with kCELL, one CPU thread, one run at a time."""
import exp_E14_closed_loop_pendulum as e  # sets OMP_NUM_THREADS=1 first
import json
import time
from pathlib import Path

import numpy as np
import torch

if __name__ == "__main__":
    torch.set_num_threads(1)
    model = e.train(42, "kcell", 30000)
    step, rng, out = e.make_step("kcell", model), np.random.default_rng(0), []
    for block in range(5):  # five blocks spread over time show how stable the machine is
        ms = []
        for _ in range(40):
            X = e.observe(rng.uniform(0, 2 * np.pi, 1), rng.uniform(-4, 4, 1))
            t = time.perf_counter()
            for _ in range(e.ITERS):
                U, Z = rng.uniform(-2, 2, (e.SAMPLES, e.H)), np.repeat(X, e.SAMPLES, 0)
                for h in range(e.H):
                    Z = np.clip(step(Z, U[:, h])[0], [-3, -3, -20], [3, 3, 20])
            ms.append(1000 * (time.perf_counter() - t))
        out.append(dict(agents=model.t.n_agents, median_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95))))
        print(out[-1], flush=True)
        time.sleep(3)
    Path(__file__).with_name("results_E14_planner_timing.json").write_text(json.dumps(out, indent=1))
