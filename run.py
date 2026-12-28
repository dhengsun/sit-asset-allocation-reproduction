"""Unified CLI entry point for SIT training, ablation, sensitivity, and dynamic-gate runs."""

import argparse
import random

import numpy as np
import torch

from exp.exp_main import EXP_main


def build_parser() -> argparse.ArgumentParser:
    """Define CLI arguments for SIT architecture, training schedule, and ablation switches."""
    parser = argparse.ArgumentParser(description="Signature-Informed Transformer for Asset Allocation")

    # Task & seed
    parser.add_argument("--is_training", type=int, default=1)
    parser.add_argument("--model_id", type=str, required=True)
    parser.add_argument("--model", type=str, default="Signature")
    parser.add_argument("--seed", type=int, default=2023)

    # Data & cache paths
    parser.add_argument("--data", type=str, default="FULL")
    parser.add_argument("--root_path", type=str, default="./asset_data/")
    parser.add_argument("--data_path", type=str, default="full_dataset.csv")
    parser.add_argument("--freq", type=str, default="b")
    parser.add_argument("--precomp_root", type=str, default="./data/signature_cache_6020")
    parser.add_argument("--data_pool", type=int, default=50, choices=(30, 40, 50))
    parser.add_argument("--time_feat_dim", type=int, default=3)
    parser.add_argument("--window_size", type=int, default=60)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--checkpoints", type=str, default="./results/final_exp/checkpoints/")
    parser.add_argument("--results_dir", type=str, default="./results/final_exp/sit/")

    # Model architecture
    parser.add_argument("--d_model", type=int, default=8)
    parser.add_argument("--sig_input_dim", type=int, default=2)
    parser.add_argument("--cross_sig_dim", type=int, default=1)
    parser.add_argument("--hidden_c", type=int, default=64)
    parser.add_argument("--max_position", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--ff_dim", type=int, default=8)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--num_layers", type=int, default=2)

    # Portfolio objective & extensions
    parser.add_argument("--cvar_alpha", type=float, default=0.95)
    parser.add_argument("--temperature", type=float, default=1.3)
    parser.add_argument("--trade_cost_bps", type=float, default=0.0)
    parser.add_argument("--ablation", type=str, default="none",
                        choices=("none", "wo_cvar", "wo_asset_attn", "wo_financial_bias", "wo_gate"))
    parser.add_argument("--dynamic_gate", action="store_true", default=False)

    # Optimization (author 34e9c5a defaults)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--itr", type=int, default=3)
    parser.add_argument("--train_epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--lradj", type=str, default="type1", choices=("constant", "type1", "type2"))
    parser.add_argument("--des", type=str, default="Exp")

    # Device
    parser.add_argument("--use_gpu", type=bool, default=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--use_multi_gpu", action="store_true", default=False)
    parser.add_argument("--devices", type=str, default="0")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    random.seed(args.seed)	# Initialize RNG once per process (matches author 3-repeat protocol)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    args.use_gpu = bool(torch.cuda.is_available() and args.use_gpu)
    if args.use_gpu and args.use_multi_gpu:
        args.device_ids = [int(x) for x in args.devices.replace(" ", "").split(",")]
        args.gpu = args.device_ids[0]

    for ii in range(args.itr):
        setting = (
            f"{args.model_id}_{args.model}_{args.data}_dp{args.data_pool}_"
            f"sl{args.window_size}_pl{args.horizon}_dm{args.d_model}_nh{args.n_heads}_"
            f"nl{args.num_layers}_si{args.sig_input_dim}_sc{args.cross_sig_dim}_"
            f"hc{args.hidden_c}_mp{args.max_position}_ff{args.ff_dim}_"
            f"de{args.des}_tp{args.temperature}_cb{args.trade_cost_bps}_{ii}"
        )
        exp = EXP_main(args)
        if args.is_training:
            exp.train(setting)	# Train with CVaR_95 + early stopping
        exp.eval(setting, load=True)	# Evaluate on 63 author rebalance dates (1,237 days)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
