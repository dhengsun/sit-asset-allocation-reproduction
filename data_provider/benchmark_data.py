import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay

from utils.timefeatures import time_features


PERIODS = ("2000-01-01", "2016-12-31", "2017-01-01", "2019-12-31",
           "2020-01-01", "2024-12-31")


class MarketData:
    def __init__(self, csv_path: str, assets: int, window: int = 60, horizon: int = 20):
        if assets not in (30, 40, 50) or window < 16 or horizon < 1:
            raise ValueError("Require S&P pool 30/40/50, window >= 16 and horizon >= 1")
        frame = pd.read_csv(csv_path, parse_dates=["Date"]).set_index("Date")
        if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
            raise ValueError("Prices require unique ascending dates")
        if len(frame.columns) < assets or not frame.columns.is_unique:
            raise ValueError("Insufficient or duplicated asset columns")
        frame = frame.iloc[:, :assets]
        self.prices = frame.to_numpy(dtype=np.float32)
        if not np.isfinite(self.prices).all() or (self.prices <= 0).any():
            raise ValueError("Expected finite positive prices")
        self.dates, self.asset_names = frame.index, frame.columns.tolist()
        self.assets, self.window, self.horizon = assets, window, horizon
        self.returns = ((self.prices[1:] - self.prices[:-1]) /
                        (self.prices[:-1] + 1e-8)).astype(np.float32)
        self.source_hash = hashlib.sha256(Path(csv_path).read_bytes()).hexdigest()
        train = (self.dates[:-1] >= PERIODS[0]) & (self.dates[1:] <= PERIODS[1])
        self.mean = self.returns[train].mean(0, dtype=np.float64).astype(np.float32)
        std = self.returns[train].std(0, dtype=np.float64).astype(np.float32)
        self.std = np.where(std > 1e-8, std, 1.0).astype(np.float32)
        if not np.isfinite(self.mean).all() or not np.isfinite(self.std).all():
            raise ValueError("Invalid training-only return scaler")

    def origins(self, split: str) -> np.ndarray:
        periods = {"train": PERIODS[:2], "val": PERIODS[2:4], "test": PERIODS[4:]}
        start, end = periods[split]
        context = pd.Timestamp(start) - BDay(self.window + 1) if split == "test" else start
        lo = int(self.dates.searchsorted(context))
        hi = int(self.dates.searchsorted(end, side="right"))
        indices = np.arange(lo + self.window, hi - self.horizon, dtype=np.int64)
        indices = indices[self.dates[indices] >= start]
        if len(indices) == 0 or indices[0] < self.window + 1:
            raise ValueError(f"Insufficient context for {split}")
        return indices

    def test_origins(self) -> np.ndarray:
        origins = self.origins("test")
        return np.arange(origins[0], origins[-1] + self.horizon, dtype=np.int64)

    def history(self, origin: int) -> np.ndarray:
        # Last known price is P[t-1]; last historical return is P[t-2] -> P[t-1].
        values = self.returns[origin - self.window - 1:origin - 1]
        if values.shape != (self.window, self.assets):
            raise ValueError("Insufficient historical return context")
        return values

    def features(self, origin: int) -> dict:
        history_dates = self.dates[origin - self.window:origin]
        known_future_dates = list(self.dates[origin:origin + self.horizon])
        while len(known_future_dates) < self.horizon:
            known_future_dates.append(known_future_dates[-1] + BDay(1))
        return {
            "x": ((self.history(origin) - self.mean) / self.std).astype(np.float32),
            "x_mark": time_features(history_dates, freq="B").T.astype(np.float32),
            "future_mark": time_features(pd.DatetimeIndex(known_future_dates), freq="B").T.astype(np.float32),
        }


class ReturnDataset:
    def __init__(self, market: MarketData, split: str):
        self.market, self.split = market, split
        self.indices = market.origins(split)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index: int) -> dict:
        origin = int(self.indices[index])
        result = self.market.features(origin)
        result["returns"] = self.market.returns[origin:origin + self.market.horizon].copy()
        return result
