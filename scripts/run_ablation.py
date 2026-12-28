"""Run Table 2 SIT ablation experiments (supports --variants, --pools, --gpus)."""

import argparse
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.sit_run import AUTHOR_COMMON, FINAL_PROFILES

ALL_VARIANTS = ("wo_cvar", "wo_asset_attn", "wo_financial_bias", "wo_gate")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pools", nargs="+", type=int, choices=(30, 40, 50), default=[40, 50])
    parser.add_argument("--variants", nargs="+", choices=ALL_VARIANTS, default=list(ALL_VARIANTS))
    parser.add_argument("--gpus", nargs="+", type=int, default=[0])
    parser.add_argument("--cache-root", default="./data/signature_cache_6020")
    parser.add_argument("--out-dir", type=Path, default=Path("results/final_exp/sit"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("results/final_exp/checkpoints"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = args.out_dir.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    q = queue.Queue()
    for pool in args.pools:
        for variant in args.variants:
            q.put((pool, variant))

    def worker(gpu_id: int) -> None:
        while True:
            try:
                pool, variant = q.get_nowait()
            except queue.Empty:
                return
            p = FINAL_PROFILES[pool]
            cmd = [
                sys.executable, "-u", "run.py",
                "--is_training", "1",
                "--model_id", f"dp{pool}",
                "--model", "Signature",
                "--data", "FULL",
                "--data_pool", str(pool),
                "--precomp_root", args.cache_root,
                "--results_dir", str(args.out_dir),
                "--checkpoints", str(args.ckpt_dir),
                "--window_size", str(AUTHOR_COMMON["window_size"]),
                "--horizon", str(AUTHOR_COMMON["horizon"]),
                "--d_model", str(p["d_model"]),
                "--n_heads", str(p["n_heads"]),
                "--num_layers", str(p["num_layers"]),
                "--hidden_c", str(p["hidden_c"]),
                "--ff_dim", str(p["ff_dim"]),
                "--sig_input_dim", str(AUTHOR_COMMON["sig_input_dim"]),
                "--cross_sig_dim", str(AUTHOR_COMMON["cross_sig_dim"]),
                "--temperature", str(AUTHOR_COMMON["temperature"]),
                "--train_epochs", str(AUTHOR_COMMON["train_epochs"]),
                "--patience", str(AUTHOR_COMMON["patience"]),
                "--lradj", str(AUTHOR_COMMON["lradj"]),
                "--itr", str(AUTHOR_COMMON["itr"]),
                "--seed", str(AUTHOR_COMMON["seed"]),
                "--ablation", variant,
                "--des", f"Abl_{variant}",
            ]
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            print(f"[GPU {gpu_id}] Ablation: pool={pool}, variant={variant}", flush=True)
            proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, check=True)
            (log_dir / f"abl_{variant}_p{pool}.log").write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
            q.task_done()

    threads = [threading.Thread(target=worker, args=(g,)) for g in args.gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
