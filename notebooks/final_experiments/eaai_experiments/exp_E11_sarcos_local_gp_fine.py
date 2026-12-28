"""Quick 3-minute finer-grained Online LGP (w_gen=0.65, N_max=50) on SARCOS dedup + blocks A/B/C."""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_E11_sarcos_local_gp import run_online_lgp_on_split

OUT_DIR = Path(__file__).resolve().parent


def _worker(sp):
    return sp, run_online_lgp_on_split(sp, n_max=50, w_gen=0.65, top_k=5)


def main():
    t0 = time.perf_counter()
    res = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_worker, sp) for sp in ("dedup", "blocks", "blocksB", "blocksC")]
        for f in as_completed(futs):
            sp, m = f.result()
            res[sp] = m
    (OUT_DIR / "results_E11_sarcos_local_gp_fine.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"DONE fine LGP in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
