"""Run interpretability extensions: Fig. 3 (signature-attention correlation) & Fig. 7 (dynamic gate)."""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_provider.data_factory import data_provider
from model import SIT
from utils.sit_run import AUTHOR_COMMON, FINAL_PROFILES, setting_name


def run_fig3(pools, cache_root: str, ckpt_dir: Path, fig_dir: Path, tab_dir: Path, gpu: int) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    summary = {}
    all_corrs = {}

    for pool in pools:
        p = FINAL_PROFILES[pool]
        args = SimpleNamespace(
            precomp_root=cache_root, data_pool=pool, window_size=60, horizon=20,
            d_model=p["d_model"], n_heads=p["n_heads"], num_layers=p["num_layers"],
            hidden_c=p["hidden_c"], ff_dim=p["ff_dim"], sig_input_dim=2,
            cross_sig_dim=1, time_feat_dim=3, max_position=5, dropout=0.1,
            batch_size=64, num_workers=0, ablation="none", dynamic_gate=False,
        )
        _, test_loader = data_provider(args, "test", False)
        rep_corrs, rep_means, rep_gammas = [], [], []

        for rep in range(3):
            s = setting_name(pool, "FinalAuthor", 1.3, rep)
            ckpt = ckpt_dir / s / "checkpoint.pth"
            model = SIT.Model(args).float().to(device)
            model.load_state_dict(torch.load(ckpt, map_location=device))
            model.eval()
            rep_gammas.append(float(F.softplus(model._cross_gate_raw).item()))

            corrs = []
            with torch.no_grad():
                for batch in test_loader:
                    x_sigs = batch["x_sigs"].to(device)
                    cross_sigs = batch["cross_sigs"].to(device)
                    date_feats = batch["date_feats"].to(device)
                    bsz, h, d, _ = x_sigs.shape

                    sig_emb = model.sig_embed(x_sigs)
                    date_emb = model.date_proj(date_feats).unsqueeze(2).expand(-1, -1, d, -1)
                    asset_emb = model.asset_id_embed(torch.arange(d, device=device)).view(1, 1, d, -1).expand(bsz, h, -1, -1)
                    x = model.concat_proj(torch.cat([sig_emb, date_emb, asset_emb], dim=-1))
                    beta_embeds = model.beta_mlp(cross_sigs)
                    gamma = model._compute_gamma(x)
                    tmask = torch.triu(torch.full((h, h), float("-inf"), device=device), diagonal=1)

                    last_attn = None
                    for layer in model.transformer_layers:
                        x_tmp = x.permute(0, 2, 1, 3).contiguous().view(bsz * d, h, -1)
                        x_tmp = layer.temporal_attn(x_tmp, attn_bias=tmask)
                        x_tmp = layer.temporal_ffn(x_tmp)
                        x_at = x_tmp.view(bsz, d, h, -1).permute(0, 2, 1, 3)

                        q_vec = layer.query_token_mlp(x_at).view(bsz, h, d, layer.num_heads, layer.bias_embed_dim)
                        beta = beta_embeds.view(bsz, h, d, d, layer.num_heads, layer.bias_embed_dim)
                        dyn_bias = torch.einsum("btjhe,btjlhe->bthjl", q_vec, beta)
                        asset_bias = (gamma * dyn_bias).view(bsz * h, layer.num_heads, d, d)

                        x_ast = x_at.reshape(bsz * h, d, -1)
                        attn_mod = layer.asset_attn
                        q_m = attn_mod.W_q(x_ast).view(bsz * h, d, attn_mod.num_heads, attn_mod.head_dim).transpose(1, 2)
                        k_m = attn_mod.W_k(x_ast).view(bsz * h, d, attn_mod.num_heads, attn_mod.head_dim).transpose(1, 2)
                        scores = torch.matmul(q_m, k_m.transpose(-2, -1)) / math.sqrt(attn_mod.head_dim) + asset_bias
                        last_attn = F.softmax(scores, dim=-1).view(bsz, h, attn_mod.num_heads, d, d)

                        x_ast = layer.asset_attn(x_ast, attn_bias=asset_bias)
                        x_ast = layer.asset_ffn(x_ast)
                        x = x_ast.view(bsz, h, d, -1)

                    inbound = last_attn[0, 0].mean(dim=(0, 1)).cpu().numpy()
                    cs = cross_sigs[0, 0, :, :, 0].abs().cpu().numpy()
                    sig_strength = (cs.sum(axis=0) + cs.sum(axis=1)) / (2.0 * (d - 1))
                    if sig_strength.std() > 1e-12 and inbound.std() > 1e-12:
                        r = float(np.corrcoef(sig_strength, inbound)[0, 1])
                        if math.isfinite(r):
                            corrs.append(r)
            rep_corrs.extend(corrs)
            rep_means.append(float(np.mean(corrs)))

        arr = np.asarray(rep_corrs)
        all_corrs[pool] = arr
        summary[str(pool)] = {
            "mean_r": float(arr.mean()),
            "std_r": float(arr.std()),
            "pos_frac": float((arr > 0).mean()),
            "repeat_means": rep_means,
            "gammas": rep_gammas,
            "n_steps": int(len(arr)),
        }

    (tab_dir / "fig3_sig_attn_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(1, len(pools), figsize=(5.25 * len(pools), 4.0), dpi=300)
    if len(pools) == 1:
        axes = [axes]
    for ax, pool in zip(axes, pools):
        arr, info = all_corrs[pool], summary[str(pool)]
        ax.hist(arr, bins=35, color="#2B5B84", alpha=0.82, edgecolor="white", linewidth=0.5)
        ax.axvline(info["mean_r"], color="#B22222", linestyle="--", linewidth=1.8,
                   label=f"Mean r = {info['mean_r']:.3f} ({info['pos_frac']*100:.1f}% > 0)")
        ax.axvline(0.0, color="#444444", linestyle=":", linewidth=1.0)
        ax.set_title(f"S&P 100 Asset {pool}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Pearson r (Sig Strength vs Inbound Attention)", fontsize=9.5)
        ax.set_ylabel("Frequency", fontsize=9.5)
        ax.legend(fontsize=8.8)
        ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig3_sig_attn_correlation.png", dpi=300)
    plt.close()
    print("[FIG3 DONE]", json.dumps(summary, indent=2))


def run_fig7(pools, cache_root: str, sit_dir: Path, ckpt_dir: Path, fig_dir: Path, tab_dir: Path, gpu: int) -> None:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    for pool in pools:
        p = FINAL_PROFILES[pool]
        cmd = [
            sys.executable, "-u", "run.py",
            "--is_training", "1", "--model_id", f"dp{pool}", "--model", "Signature",
            "--data", "FULL", "--data_pool", str(pool), "--precomp_root", cache_root,
            "--results_dir", str(sit_dir), "--checkpoints", str(ckpt_dir),
            "--window_size", "60", "--horizon", "20",
            "--d_model", str(p["d_model"]), "--n_heads", str(p["n_heads"]),
            "--num_layers", str(p["num_layers"]), "--hidden_c", str(p["hidden_c"]),
            "--ff_dim", str(p["ff_dim"]), "--sig_input_dim", "2", "--cross_sig_dim", "1",
            "--temperature", "1.3", "--train_epochs", str(AUTHOR_COMMON["train_epochs"]),
            "--patience", str(AUTHOR_COMMON["patience"]), "--lradj", str(AUTHOR_COMMON["lradj"]),
            "--itr", "3", "--seed", "2023", "--des", "DynAuthor", "--dynamic_gate",
        ]
        subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    summary = {}
    fig, axes = plt.subplots(len(pools), 1, figsize=(11.0, 3.2 * len(pools)), dpi=300)
    if len(pools) == 1:
        axes = [axes]

    for ax, pool in zip(axes, pools):
        p = FINAL_PROFILES[pool]
        args = SimpleNamespace(
            precomp_root=cache_root, data_pool=pool, window_size=60, horizon=20,
            d_model=p["d_model"], n_heads=p["n_heads"], num_layers=p["num_layers"],
            hidden_c=p["hidden_c"], ff_dim=p["ff_dim"], sig_input_dim=2,
            cross_sig_dim=1, time_feat_dim=3, max_position=5, dropout=0.1,
            batch_size=64, num_workers=0, ablation="none", dynamic_gate=True,
        )
        _, test_loader = data_provider(args, "test", False)
        gamma_list, dd_list, dates_ref = [], [], None
        sharpes, mdds = [], []

        for rep in range(3):
            s = setting_name(pool, "DynAuthor", 1.3, rep)
            pos_df = pd.read_csv(sit_dir / f"{s}_test_positions.csv")
            met_df = pd.read_csv(sit_dir / f"{s}_test_metrics.csv")
            sharpes.append(float(met_df["Sharpe"].iloc[0]))
            mdds.append(float(met_df["MaxDrawdown"].iloc[0]))

            caps = pos_df["CumulativeCapital"].to_numpy(dtype=np.float64)
            peak = np.maximum.accumulate(np.concatenate([[10000.0], caps]))[1:]
            dd = (caps - peak) / (peak + 1e-12)

            model = SIT.Model(args).float().to(device)
            model.load_state_dict(torch.load(ckpt_dir / s / "checkpoint.pth", map_location=device))
            model.eval()
            g_map = {}
            with torch.no_grad():
                for batch in test_loader:
                    g_val = float(
                        model.compute_dynamic_gamma(
                            batch["x_sigs"].to(device),
                            batch["cross_sigs"].to(device),
                            batch["date_feats"].to(device),
                        ).item()
                    )
                    g_map[batch["dates_horizon"][0][0]] = g_val
            g_aligned = pd.Series([g_map.get(d, np.nan) for d in pos_df["Date"]]).ffill().bfill().to_numpy()
            gamma_list.append(g_aligned)
            dd_list.append(dd)
            if dates_ref is None:
                dates_ref = pd.to_datetime(pos_df["Date"])

        mean_gamma = np.mean(gamma_list, axis=0)
        mean_dd = np.mean(dd_list, axis=0)
        corr = float(np.corrcoef(mean_gamma, np.abs(mean_dd))[0, 1])
        summary[str(pool)] = {
            "dyn_Sharpe_mean": float(np.mean(sharpes)),
            "dyn_Sharpe_std": float(np.std(sharpes, ddof=1)),
            "dyn_MDD_mean": float(np.mean(mdds)),
            "gamma_min": float(mean_gamma.min()),
            "gamma_max": float(mean_gamma.max()),
            "gamma_mean": float(mean_gamma.mean()),
            "corr_gamma_abs_dd": corr,
        }
        ax.fill_between(dates_ref, mean_dd * 100.0, 0.0, color="#CBD5E1", alpha=0.55)
        ax.plot(dates_ref, mean_dd * 100.0, color="#1B365D", linewidth=1.1)
        ax2 = ax.twinx()
        ax2.scatter(dates_ref, mean_gamma, c=mean_gamma, cmap="Reds", s=6, alpha=0.85)
        ax2.plot(dates_ref, mean_gamma, color="#B22222", alpha=0.45, linewidth=0.8)
        ax.set_ylabel("Drawdown (%)", color="#1B365D", fontsize=9.5)
        ax2.set_ylabel("Dynamic Gate γ_t", color="#B22222", fontsize=9.5)
        ax.set_title(f"Asset {pool}: Dynamic Gate γ_t vs Drawdown (corr = {corr:+.3f})", fontsize=10.5, fontweight="bold")
        ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(fig_dir / "fig7_drawdown_gamma.png", dpi=300)
    plt.close()
    (tab_dir / "fig7_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[FIG7 DONE]", json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("fig3", "fig7"), required=True)
    parser.add_argument("--pools", nargs="+", type=int, choices=(30, 40, 50), default=[40, 50])
    parser.add_argument("--gpus", nargs="+", type=int, default=[0])
    parser.add_argument("--cache-root", default="./data/signature_cache_6020")
    parser.add_argument("--out-root", type=Path, default=Path("results/final_exp"))
    args = parser.parse_args()

    sit_dir = args.out_root / "sit"
    ckpt_dir = args.out_root / "checkpoints"
    fig_dir = args.out_root / "figures"
    tab_dir = args.out_root / "tables"
    for d in (sit_dir, fig_dir, tab_dir):
        d.mkdir(parents=True, exist_ok=True)

    if args.mode == "fig3":
        run_fig3(args.pools, args.cache_root, ckpt_dir, fig_dir, tab_dir, args.gpus[0])
    else:
        run_fig7(args.pools, args.cache_root, sit_dir, ckpt_dir, fig_dir, tab_dir, args.gpus[0])


if __name__ == "__main__":
    main()
