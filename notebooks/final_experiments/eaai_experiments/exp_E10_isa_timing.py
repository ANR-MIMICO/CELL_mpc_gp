"""
Experiment E10, timing (EAAI): time per control step of the closed-loop ISA simulation, one run at a time.
exp_E10_closed_loop_isa.py runs eight simulations in parallel, which inflates its times. Here the same episodes run
alone, for 3 seeds. Control results are identical; only the times change.
"""
import json
from pathlib import Path

from exp_E10_closed_loop_isa import run_episode

if __name__ == "__main__":
    rows = []
    for seed in (42, 43, 44):
        for method in ("oracle", "rls_1.0", "rls_0.99", "kcell_nom", "kcell_kreg1", "kcell_kreg5", "kcell_kreg1_hi", "kcell_kreg5_hi"):
            r = run_episode((method, seed, 600))
            rows.append({k: r[k] for k in ("method", "seed", "ms_mean", "ms_p95", "cl_cost_mean", "final_agents")})
            print(rows[-1], flush=True)
    Path(__file__).with_name("results_E10_isa_timing.json").write_text(json.dumps(rows, indent=1))
