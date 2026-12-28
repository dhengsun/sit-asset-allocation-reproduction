"""Author-aligned SIT training and 63-date rebalancing backtest engine."""

import math
import time
from pathlib import Path
from typing import Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim

from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate

REBAL_DATES_STR = [
    "2020-01-03", "2020-01-31", "2020-03-02", "2020-03-30", "2020-04-28",
    "2020-05-27", "2020-06-24", "2020-07-23", "2020-08-20", "2020-09-18",
    "2020-10-16", "2020-11-13", "2020-12-14", "2021-01-13", "2021-02-11",
    "2021-03-12", "2021-04-12", "2021-05-10", "2021-06-08", "2021-07-07",
    "2021-08-04", "2021-09-01", "2021-09-30", "2021-10-28", "2021-11-26",
    "2021-12-27", "2022-01-25", "2022-02-23", "2022-03-23", "2022-04-21",
    "2022-05-19", "2022-06-17", "2022-07-19", "2022-08-16", "2022-09-14",
    "2022-10-12", "2022-11-09", "2022-12-08", "2023-01-09", "2023-02-07",
    "2023-03-08", "2023-04-05", "2023-05-04", "2023-06-02", "2023-07-03",
    "2023-08-01", "2023-08-29", "2023-09-27", "2023-10-25", "2023-11-22",
    "2023-12-21", "2024-01-23", "2024-02-21", "2024-03-20", "2024-04-18",
    "2024-05-16", "2024-06-14", "2024-07-16", "2024-08-13", "2024-09-11",
    "2024-10-09", "2024-11-06", "2024-12-05",
]
REBAL_DATE_SET = set(REBAL_DATES_STR)


def decision_focused_cvar_loss(
    model: nn.Module,
    x_sigs: torch.Tensor,
    cross_sigs: torch.Tensor,
    date_feats: torch.Tensor,
    fut_ret: torch.Tensor,
    alpha: float = 0.95,
    temperature: float = 1.3,
) -> Tuple[torch.Tensor, float]:
    _, mu_hat = model(x_sigs, cross_sigs, date_feats)
    weights = F.softmax(mu_hat / temperature, dim=-1)
    port_ret = torch.sum(weights * fut_ret, dim=-1)
    port_loss = -port_ret

    if getattr(model, "ablation", "none") == "wo_cvar":
        loss = port_loss.mean()
        return loss, loss.item()

    var = torch.quantile(port_loss, alpha, dim=1, keepdim=True)
    excess = F.relu(port_loss - var)
    cvar = var.squeeze(-1) + excess.mean(dim=1) / (1.0 - alpha)
    loss = cvar.mean()
    return loss, loss.item()


class EXP_main(Exp_Basic):
    def __init__(self, args):
        super().__init__(args)
        for k, v in dict(cvar_alpha=0.95, train_epochs=30, time_feat_dim=3).items():
            if not hasattr(args, k):
                setattr(args, k, v)

    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag, scale):
        return data_provider(self.args, flag, scale)

    def _select_optimizer(self):
        return optim.Adam(self.model.parameters(), lr=self.args.learning_rate)

    def train(self, setting):
        _, train_loader = self._get_data(flag="train", scale=True)
        _, vali_loader = self._get_data(flag="val", scale=True)
        _, test_loader = self._get_data(flag="test", scale=False)

        ckpt_dir = Path(self.args.checkpoints) / setting
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)
        model_optim = self._select_optimizer()

        for epoch in range(self.args.train_epochs):
            self.model.train()
            epoch_start = time.time()
            losses = []

            for batch in train_loader:
                model_optim.zero_grad()
                x_sigs = batch["x_sigs"].to(self.device)
                cross_sigs = batch["cross_sigs"].to(self.device)
                date_feats = batch["date_feats"].to(self.device)
                fut_ret = batch["future_return_unscaled"].to(self.device)

                loss, _ = decision_focused_cvar_loss(
                    model=self.model,
                    x_sigs=x_sigs,
                    cross_sigs=cross_sigs,
                    date_feats=date_feats,
                    fut_ret=fut_ret,
                    alpha=self.args.cvar_alpha,
                    temperature=self.args.temperature,
                )
                loss.backward()
                model_optim.step()
                losses.append(loss.item())

            vali_loss = self._vali(vali_loader)
            test_loss = self._vali(test_loader)
            print(
                f"Epoch {epoch + 1:02d} ({time.time() - epoch_start:.1f}s) | "
                f"Train_CVaR={np.mean(losses):.6f} | Vali_CVaR={vali_loss:.6f} | Test_CVaR={test_loss:.6f}"
            )

            early_stopping(vali_loss, self.model, str(ckpt_dir))
            if early_stopping.early_stop:
                print("Early stopping triggered.")
                break
            adjust_learning_rate(model_optim, epoch + 1, self.args)

        self.model.load_state_dict(torch.load(ckpt_dir / "checkpoint.pth", map_location=self.device))
        return self.model

    def _vali(self, loader):
        self.model.eval()
        losses = []
        with torch.no_grad():
            for batch in loader:
                x_sigs = batch["x_sigs"].to(self.device)
                cross_sigs = batch["cross_sigs"].to(self.device)
                date_feats = batch["date_feats"].to(self.device)
                fut_ret = batch["future_return_unscaled"].to(self.device)
                loss, _ = decision_focused_cvar_loss(
                    model=self.model,
                    x_sigs=x_sigs,
                    cross_sigs=cross_sigs,
                    date_feats=date_feats,
                    fut_ret=fut_ret,
                    alpha=self.args.cvar_alpha,
                    temperature=self.args.temperature,
                )
                losses.append(loss.item())
        self.model.train()
        return float(np.mean(losses))

    def eval(self, setting, load=True):
        _, test_loader = self._get_data(flag="test", scale=False)
        asset_names = [f"Asset_{i}" for i in range(test_loader.dataset.num_assets)]

        if load:
            ckpt = Path(self.args.checkpoints) / setting / "checkpoint.pth"
            self.model.load_state_dict(torch.load(ckpt, map_location=self.device))
            print(f"[Eval] Loaded best checkpoint -> {ckpt}")

        self.model.eval()
        out_dir = Path(getattr(self.args, "results_dir", "./results/final_exp/sit"))
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / f"{setting}_test_positions.csv"
        fig_path = out_dir / f"{setting}_test_equity_curve.png"
        met_path = out_dir / f"{setting}_test_metrics.csv"

        record = {}
        with torch.no_grad():
            for batch in test_loader:
                x_sigs = batch["x_sigs"].to(self.device)
                cross_sigs = batch["cross_sigs"].to(self.device)
                date_feats = batch["date_feats"].to(self.device)
                fut_ret = batch["future_return_unscaled"].to(self.device)
                raw_dates = batch["dates_horizon"]

                dates = (
                    [list(col) for col in zip(*raw_dates)]
                    if isinstance(raw_dates[0], (list, tuple, np.ndarray))
                    else [raw_dates]
                )
                _, mu_hat = self.model(x_sigs, cross_sigs, date_feats)
                pred_w = F.softmax(mu_hat / self.args.temperature, dim=-1)

                bsz, horizon, _ = fut_ret.shape
                for b in range(bsz):
                    for h in range(horizon):
                        d_str = dates[b][h]
                        if d_str not in record:
                            record[d_str] = (
                                pred_w[b, h].cpu().numpy(),
                                fut_ret[b, h].cpu().numpy(),
                            )

        sorted_dates = sorted(record.keys())
        capital = 10_000.0
        equity_curve = [capital]
        daily_rets = []
        rows = []
        cost_rate = self.args.trade_cost_bps * 1e-4
        prev_w = np.zeros(len(asset_names), dtype=float)
        current_w = None

        for d_str in sorted_dates:
            pred_w, fut_ret_vec = record[d_str]
            cost = 0.0
            turnover = 0.0
            if current_w is None or d_str in REBAL_DATE_SET:
                current_w = pred_w
                turnover = float(np.abs(current_w - prev_w).sum())
                cost = turnover * cost_rate * capital
                prev_w = current_w.copy()

            prev_cap = capital
            pnl = float(np.dot(current_w, fut_ret_vec)) * prev_cap - cost
            capital += pnl
            equity_curve.append(capital)
            daily_rets.append(pnl / (prev_cap + 1e-12))

            row = {
                "Date": d_str,
                "DailyPnL": pnl,
                "Cost": cost,
                "Turnover": turnover if cost > 0 else 0.0,
                "CumulativeCapital": capital,
            }
            for i, name in enumerate(asset_names):
                row[f"Weight_{name}"] = float(current_w[i])
            rows.append(row)

        pd.DataFrame(rows).to_csv(csv_path, index=False)

        eq = np.asarray(equity_curve)
        rets = np.asarray(daily_rets)
        ann = 252
        sharpe = float((rets.mean() / (rets.std() + 1e-12)) * math.sqrt(ann))
        neg_std = float(rets[rets < 0].std()) + 1e-12
        sortino = float((rets.mean() / neg_std) * math.sqrt(ann))
        peak = np.maximum.accumulate(eq)
        max_dd = float(np.max((peak - eq) / (peak + 1e-12)))
        fin_wf = float(eq[-1] / eq[0])
        ann_ret = float(fin_wf ** (ann / len(rets)) - 1.0)
        ann_vol = float(rets.std() * math.sqrt(ann))
        win_rate = float((rets > 0).mean())

        pd.DataFrame([
            dict(
                Sharpe=sharpe,
                Sortino=sortino,
                MaxDrawdown=max_dd,
                AnnualReturn=ann_ret,
                AnnualVol=ann_vol,
                FinalWealthFactor=fin_wf,
                WinRate=win_rate,
            )
        ]).to_csv(met_path, index=False)

        plt.figure(figsize=(10, 5))
        plt.plot(eq, label="Equity")
        plt.title("Equity Curve - Test (Author 63 Rebalance Dates)")
        plt.xlabel("Step")
        plt.ylabel("Capital")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(fig_path)
        plt.close()
        print(f"[Eval] Sharpe={sharpe:.4f} | Sortino={sortino:.4f} | MDD={max_dd:.4f} | Wealth={fin_wf:.4f} -> {met_path}")
