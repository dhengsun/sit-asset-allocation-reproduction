"""Course foundational time-series models (ARIMA / SARIMA / MLP / CNN / LSTM / GRU).

Aligned with the S&P 100 asset allocation benchmark (lookback W=60, horizon H=20):
- Statistical models (pure NumPy/SciPy, no external statsmodels dependency):
  ARIMAForecaster(2,0,1) and SARIMAForecaster(1,0,1)(1,0,0,5).
- Deep models (PyTorch, supporting both two-stage MSE and end-to-end DFL-CVaR):
  MLPForecaster, CNNForecaster, RNNForecaster (LSTM / GRU), wrapped by CourseDeepModel.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
import torch
from torch import nn

STAT_MODELS = ("ARIMA", "SARIMA")
DEEP_COURSE_MODELS = ("MLP", "CNN", "LSTM", "GRU")


# Statistical forecasters (ARIMA / SARIMA via conditional sum of squares)

class ARIMAForecaster:
    """Rolling univariate ARIMA(p, d, q) forecaster fitted by CSS + L-BFGS-B."""

    def __init__(self, p: int = 2, d: int = 0, q: int = 1, max_coef: float = 0.85):
        if p < 0 or d < 0 or q < 0 or (p == 0 and q == 0) or d > 1:
            raise ValueError(f"Unsupported ARIMA order ({p}, {d}, {q})")
        self.p, self.d, self.q, self.max_coef = p, d, q, max_coef

    def fit_predict_1d(self, series: np.ndarray, horizon: int) -> np.ndarray:
        """Fit ARIMA(p, d, q) on one asset's rolling window and forecast `horizon` steps."""
        raw = np.asarray(series, dtype=np.float64)
        y = np.diff(raw) if self.d == 1 else raw	# Apply differencing if d=1
        burn = max(self.p, self.q)
        if len(y) <= burn + 2:
            raise ValueError(f"Window too short ({len(y)}) for ARIMA({self.p},{self.d},{self.q})")

        y_mean, y_scale = float(y.mean()), float(y.std())
        if y_scale < 1e-12:	# Constant window fallback
            return np.full(horizon, y_mean, dtype=np.float64)
        y_norm = (y - y_mean) / y_scale	# Normalize for well-conditioned L-BFGS-B

        def residuals(params: np.ndarray) -> np.ndarray:
            mu, phi, theta = params[0], params[1:1 + self.p], params[1 + self.p:]	# Unpack intercept, AR, and MA weights
            eps = np.zeros(len(y_norm), dtype=np.float64)
            for t in range(len(y_norm)):	# Compute one-step-ahead conditional innovations
                pred = mu
                for i in range(self.p):
                    if t - 1 - i >= 0:
                        pred += phi[i] * (y_norm[t - 1 - i] - mu)
                for j in range(self.q):
                    if t - 1 - j >= 0:
                        pred += theta[j] * eps[t - 1 - j]
                eps[t] = y_norm[t] - pred
            return eps

        init = np.zeros(1 + self.p + self.q, dtype=np.float64)
        bounds = [(-2.0, 2.0)] + [(-self.max_coef, self.max_coef)] * (self.p + self.q)	# Enforce stability box
        obj = lambda p: float(np.mean(residuals(p)[burn:] ** 2) + 1e-4 * np.sum(p[1:] ** 2))	# CSS loss + mild L2 ridge
        params = minimize(obj, init, method="L-BFGS-B", bounds=bounds, options={"maxiter": 60}).x

        mu, phi, theta = params[0], params[1:1 + self.p], params[1 + self.p:]
        y_buf, e_buf = list(y_norm), list(residuals(params))
        preds_norm = np.zeros(horizon, dtype=np.float64)
        for h in range(horizon):	# Recursive multi-step forecast (E[eps_{t+h}] = 0)
            val = mu
            for i in range(self.p):
                val += phi[i] * (y_buf[-1 - i] - mu)
            for j in range(self.q):
                val += theta[j] * e_buf[-1 - j]
            preds_norm[h] = val
            y_buf.append(val)
            e_buf.append(0.0)

        preds = preds_norm * y_scale + y_mean	# Invert normalization
        return raw[-1] + np.cumsum(preds) if self.d == 1 else preds

    def predict_panel(self, history: np.ndarray, horizon: int) -> np.ndarray:
        """Forecast all D assets independently: [W, D] -> [H, D]."""
        hist = np.asarray(history, dtype=np.float64)
        if hist.ndim != 2:
            raise ValueError(f"Expected 2D history [W, D], got {hist.shape}")
        return np.column_stack([self.fit_predict_1d(hist[:, j], horizon) for j in range(hist.shape[1])])


class SARIMAForecaster:
    """Rolling univariate SARIMA(p, d, q)(P, D, Q, s) forecaster with weekly seasonality (s=5)."""

    def __init__(self, p: int = 1, d: int = 0, q: int = 1,
                 P: int = 1, D: int = 0, Q: int = 0, s: int = 5, max_coef: float = 0.80):
        if s < 2 or d > 1 or D > 1:
            raise ValueError(f"Unsupported SARIMA order ({p},{d},{q})({P},{D},{Q},{s})")
        self.p, self.d, self.q = p, d, q
        self.P, self.D, self.Q, self.s = P, D, Q, s
        self.max_coef = max_coef

    def fit_predict_1d(self, series: np.ndarray, horizon: int) -> np.ndarray:
        """Fit SARIMA on one asset's rolling window and forecast `horizon` steps."""
        raw = np.asarray(series, dtype=np.float64)
        y = np.diff(raw) if self.d == 1 else raw
        if self.D == 1:
            y = y[self.s:] - y[:-self.s]	# Seasonal differencing
        burn = max(self.p, self.q, self.P * self.s, self.Q * self.s)
        if len(y) <= burn + 2:
            raise ValueError(f"Window too short ({len(y)}) for SARIMA burn={burn}")

        y_mean, y_scale = float(y.mean()), float(y.std())
        if y_scale < 1e-12:
            return np.full(horizon, y_mean, dtype=np.float64)
        y_norm = (y - y_mean) / y_scale

        def unpack(params: np.ndarray):
            i1 = 1 + self.p
            i2 = i1 + self.q
            i3 = i2 + self.P
            return params[0], params[1:i1], params[i1:i2], params[i2:i3], params[i3:]

        def residuals(params: np.ndarray) -> np.ndarray:
            mu, phi, theta, s_phi, s_theta = unpack(params)
            eps = np.zeros(len(y_norm), dtype=np.float64)
            for t in range(len(y_norm)):
                pred = mu
                for i in range(self.p):
                    if t - 1 - i >= 0:
                        pred += phi[i] * (y_norm[t - 1 - i] - mu)
                for j in range(self.q):
                    if t - 1 - j >= 0:
                        pred += theta[j] * eps[t - 1 - j]
                for i in range(self.P):	# Weekly seasonal AR lags
                    lag = (i + 1) * self.s
                    if t - lag >= 0:
                        pred += s_phi[i] * (y_norm[t - lag] - mu)
                for j in range(self.Q):	# Weekly seasonal MA lags
                    lag = (j + 1) * self.s
                    if t - lag >= 0:
                        pred += s_theta[j] * eps[t - lag]
                eps[t] = y_norm[t] - pred
            return eps

        n_params = 1 + self.p + self.q + self.P + self.Q
        init = np.zeros(n_params, dtype=np.float64)
        bounds = [(-2.0, 2.0)] + [(-self.max_coef, self.max_coef)] * (n_params - 1)	# Bound AR/MA coefficients for stability
        obj = lambda p: float(np.mean(residuals(p)[burn:] ** 2) + 1e-4 * np.sum(p[1:] ** 2))	# CSS loss + mild L2 ridge
        params = minimize(obj, init, method="L-BFGS-B", bounds=bounds, options={"maxiter": 60}).x

        mu, phi, theta, s_phi, s_theta = unpack(params)
        y_buf, e_buf = list(y_norm), list(residuals(params))
        preds_norm = np.zeros(horizon, dtype=np.float64)
        for h in range(horizon):	# Recursive multi-step forecast with seasonal lags
            val = mu
            for i in range(self.p):
                val += phi[i] * (y_buf[-1 - i] - mu)
            for j in range(self.q):
                val += theta[j] * e_buf[-1 - j]
            for i in range(self.P):
                val += s_phi[i] * (y_buf[-(i + 1) * self.s] - mu)
            for j in range(self.Q):
                val += s_theta[j] * e_buf[-(j + 1) * self.s]
            preds_norm[h] = val
            y_buf.append(val)
            e_buf.append(0.0)

        preds = preds_norm * y_scale + y_mean
        if self.D == 1:	# Invert seasonal differencing
            base = np.diff(raw) if self.d == 1 else raw
            buf = list(base[-self.s:])
            restored = []
            for v in preds:
                nxt = v + buf[-self.s]
                restored.append(nxt)
                buf.append(nxt)
            preds = np.asarray(restored, dtype=np.float64)
        return raw[-1] + np.cumsum(preds) if self.d == 1 else preds

    def predict_panel(self, history: np.ndarray, horizon: int) -> np.ndarray:
        """Forecast all D assets independently: [W, D] -> [H, D]."""
        hist = np.asarray(history, dtype=np.float64)
        if hist.ndim != 2:
            raise ValueError(f"Expected 2D history [W, D], got {hist.shape}")
        return np.column_stack([self.fit_predict_1d(hist[:, j], horizon) for j in range(hist.shape[1])])


# Deep learning foundational models (MLP / CNN / LSTM / GRU)

class MLPForecaster(nn.Module):
    """Channel-independent residual MLP mapping each asset's W-day history to H-day horizon."""

    def __init__(self, window: int, horizon: int, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(window, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, horizon),
        )
        self.skip = nn.Linear(window, horizon)	# Linear skip connection for stable return scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)	# [B, W, D] -> [B, D, W] so assets share temporal weights
        return (self.net(xt) + self.skip(xt)).transpose(1, 2)


class CNNForecaster(nn.Module):
    """Multi-layer 1D temporal CNN with residual blocks and dilated receptive field."""

    def __init__(self, assets: int, window: int, horizon: int, channels: int = 64, dropout: float = 0.1):
        super().__init__()
        self.horizon, self.assets = horizon, assets
        self.in_proj = nn.Conv1d(assets, channels, kernel_size=1)	# Cross-asset channel mixing
        self.block1 = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=2, dilation=2),	# Dilated temporal context
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(channels * 2, horizon * assets)	# Project pooled temporal summary to [H, D]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x.transpose(1, 2))	# [B, C, W]
        h = h + self.block1(h)	# Local multi-scale temporal residual block
        h = h + self.block2(h)	# Dilated residual block for wider receptive field
        feat = torch.cat([h.mean(dim=-1), h[:, :, -1]], dim=-1)	# Combine global mean and latest step
        return self.head(feat).reshape(x.shape[0], self.horizon, self.assets)


class RNNForecaster(nn.Module):
    """Multi-layer recurrent forecaster supporting both LSTM and GRU backbones."""

    def __init__(self, rnn_type: str, assets: int, horizon: int,
                 hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.horizon, self.assets = horizon, assets
        rnn_cls = {"LSTM": nn.LSTM, "GRU": nn.GRU}[rnn_type]
        self.rnn = rnn_cls(
            input_size=assets,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_dim)	# Stabilize final hidden state before projection
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, horizon * assets))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_out, _ = self.rnn(x)	# [B, W, hidden_dim]
        last = self.norm(seq_out[:, -1, :])	# Use final temporal hidden state
        return self.head(last).reshape(x.shape[0], self.horizon, self.assets)


class CourseDeepModel(nn.Module):
    """Unified wrapper supporting two-stage MSE and end-to-end DFL (CVaR) training."""

    def __init__(self, name: str, assets: int, window: int, horizon: int,
                 mean, std, hidden_dim: int = 64, num_layers: int = 2,
                 dropout: float = 0.1, raw_logits: bool = False):
        super().__init__()
        if name not in DEEP_COURSE_MODELS:
            raise ValueError(f"Unknown course deep model: {name}")
        self.name, self.assets, self.horizon, self.raw_logits = name, assets, horizon, raw_logits
        self.register_buffer("return_mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("return_std", torch.as_tensor(std, dtype=torch.float32))

        if name == "MLP":
            self.core = MLPForecaster(window, horizon, hidden_dim=max(hidden_dim, 128), dropout=dropout)
        elif name == "CNN":
            self.core = CNNForecaster(assets, window, horizon, channels=hidden_dim, dropout=dropout)
        else:
            self.core = RNNForecaster(name, assets, horizon, hidden_dim=hidden_dim,
                                      num_layers=num_layers, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.core(x)
        if out.shape != (x.shape[0], self.horizon, self.assets):
            raise ValueError(f"Unexpected {self.name} output shape: {out.shape}")
        if self.raw_logits:	# DFL mode: pass logits directly to temperature-scaled Softmax
            return out
        return out * self.return_std + self.return_mean	# Two-stage MSE mode: invert training-only scaler
