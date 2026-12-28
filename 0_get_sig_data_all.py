"""Precompute vectorized path-signature and cross-signature caches for S&P 100 pools."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from tqdm import trange

from data_provider.data_loader import Dataset_Sig


def fit_sig_scaler(ds: Dataset_Sig) -> StandardScaler:
    """Fit a training-only StandardScaler over flattened single-asset and cross-asset signatures."""
    rows = [np.concatenate([ds[i]["x_sigs"].ravel(), ds[i]["cross_sigs"].ravel()]) for i in trange(len(ds), desc="fit scaler")]
    return StandardScaler().fit(np.vstack(rows))


def save_split(ds: Dataset_Sig, name: str, out_dir: Path) -> None:
    """Materialize one chronological split (train/val/test) to memmap .npy files and metadata JSON."""
    n, h, d = len(ds), ds.H, ds.D
    out_dir.mkdir(parents=True, exist_ok=True)
    mm_x = np.memmap(out_dir / f"{name}_x.npy", dtype="float32", mode="w+", shape=(n, h, d, 2))
    mm_cross = np.memmap(out_dir / f"{name}_cross.npy", dtype="float32", mode="w+", shape=(n, h, d, d, 1))
    mm_ret = np.memmap(out_dir / f"{name}_ret.npy", dtype="float32", mode="w+", shape=(n, h, d))
    dates = []

    for i in trange(n, desc=f"save {name}"):
        item = ds[i]
        mm_x[i], mm_cross[i], mm_ret[i] = item["x_sigs"], item["cross_sigs"], item["future_return_unscaled"]
        dates.append(item["dates_horizon"])

    mm_x.flush()
    mm_cross.flush()
    mm_ret.flush()
    np.save(out_dir / f"{name}_dates.npy", np.array(dates, dtype=object))
    (out_dir / f"{name}_meta.json").write_text(json.dumps({"N": n, "H": h, "D": d}, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-path", type=Path, default=Path("asset_data/full_dataset.csv"))
    parser.add_argument("--out-root", type=Path, default=Path("data/signature_cache_6020"))
    parser.add_argument("--pools", nargs="+", type=int, choices=(30, 40, 50), default=[30, 40, 50])
    parser.add_argument("--window", type=int, default=60)
    parser.add_argument("--horizon", type=int, default=20)
    args = parser.parse_args()

    df_all = pd.read_csv(args.csv_path, parse_dates=["Date"]).set_index("Date")
    test_start, test_end = "2020-01-01", "2024-12-31"
    ctx_start = df_all.index[df_all.index.get_loc(test_start) - (args.window + 1)]	# Backfill 60-day context for test split

    for pool in args.pools:
        df = df_all.iloc[:, :pool]	# Preserve original CSV asset ordering
        train_df, val_df, test_df = df.loc["2000-01-01":"2016-12-31"], df.loc["2017-01-01":"2019-12-31"], df.loc[ctx_start:test_end]
        scaler = fit_sig_scaler(Dataset_Sig(train_df, train_df, args.window, args.horizon))	# Fit scaler on train only

        out_dir = args.out_root / f"pool_{pool}"
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, out_dir / "sig_scaler.pkl")

        save_split(Dataset_Sig(train_df, train_df, args.window, args.horizon, sig_scaler=scaler), "train", out_dir)
        save_split(Dataset_Sig(val_df, val_df, args.window, args.horizon, sig_scaler=scaler), "val", out_dir)
        save_split(Dataset_Sig(test_df, test_df, args.window, args.horizon, sig_scaler=scaler, pred_start=test_start, pred_end=test_end), "test", out_dir)
        print(f"[CACHE] pool={pool} -> {out_dir}")


if __name__ == "__main__":
    main()
