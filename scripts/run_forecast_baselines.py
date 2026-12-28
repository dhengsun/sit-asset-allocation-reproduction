"""Run two-stage MSE + Eq. 55 constrained CVaR forecasting baselines (supports subsetting models/pools/GPUs)."""

import argparse
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALL_MODELS = ("Autoformer", "DLinear", "FEDformer", "iTransformer", "NSformer", "PatchTST", "TimesNet", "RFormer")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, default=list(ALL_MODELS))
    parser.add_argument("--pools", nargs="+", type=int, choices=(30, 40, 50), default=[30, 40, 50])
    parser.add_argument("--gpus", nargs="+", type=int, default=[0])
    parser.add_argument("--space", choices=("fair_search", "smoke"), default="fair_search")
    parser.add_argument("--out-root", type=Path, default=Path("results/final_exp/baselines_mse"))
    args = parser.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    q = queue.Queue()
    for pool in args.pools:
        for model in args.models:
            q.put((pool, model))

    def worker(gpu_id: int) -> None:
        while True:
            try:
                pool, model = q.get_nowait()
            except queue.Empty:
                return
            exp_id = f"mse_p{pool}_{model}"
            cmd = [
                sys.executable, "-u", "run_main.py",
                "--stage", "run",
                "--experiment_id", exp_id,
                "--output_root", str(args.out_root),
                "--pools", str(pool),
                "--models", model,
                "--space", args.space,
                "--mode", "mse",
                "--device", "cuda:0",
                "--num_workers", "0",
            ]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            print(f"[GPU {gpu_id}] MSE Baseline: pool={pool}, model={model}", flush=True)
            subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)
            q.task_done()

    threads = [threading.Thread(target=worker, args=(g,)) for g in args.gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
