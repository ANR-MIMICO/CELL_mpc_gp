"""Experiment E11, timing (EAAI): SARCOS runtimes of cached kCELL, Online LGP, batch rBCM and global RLS, one after the other."""
import json
from pathlib import Path

import exp_E11_sarcos_local_gp as e11

if __name__ == "__main__":
    out = {}
    for name, f in (("global_rls", e11.run_global_rls_timing),
                    ("online_lgp", lambda: e11.run_online_lgp_on_split("dedup", n_max=50, w_gen=0.65, top_k=5)),
                    ("batch_rbcm", lambda: e11.run_rbcm_on_split("dedup")),
                    ("kcell_cached", e11.run_cached_kcell_timing)):
        out[name] = f()
        print(name, out[name], flush=True)
    Path(__file__).with_name("results_E11_sarcos_timing.json").write_text(json.dumps(out, indent=1))
