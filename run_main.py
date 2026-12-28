import argparse
import hashlib
import importlib.metadata
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from data_provider.benchmark_data import MarketData, PERIODS
from exp.main_experiment import (
    DEEP_MODELS, METHODS, candidates, device_for, evaluate, fit, loss_for, make_dataset,
    make_model, runtime_versions, set_seed, source_fingerprint, write_json,
)
from utils.portfolio import TRADITIONAL, optimize_weights


def parser():
    result = argparse.ArgumentParser(description="S&P main comparison: 13 methods, validation-only selection")
    result.add_argument("--stage", choices=("plan", "check", "search", "train", "evaluate", "summarize", "run"), default="check")
    result.add_argument("--experiment_id", default="snp_main_v1")
    result.add_argument("--output_root", default="results/main")
    result.add_argument("--csv_path", default="asset_data/full_dataset.csv")
    result.add_argument("--cache_root", default="data")
    result.add_argument("--pools", nargs="+", type=int, choices=(30, 40, 50), default=[30, 40, 50])
    result.add_argument("--models", nargs="+", choices=METHODS, default=list(METHODS))
    result.add_argument("--space", choices=("candidate", "fair_search", "paper_grid"), default="candidate")
    result.add_argument("--mode", choices=("mse", "dfl"), default="mse",
                        help="mse: 2-stage forecast+MeanCVaR (Table 1/5); dfl: end-to-end softmax+CVaR (Figure 4)")
    result.add_argument("--seeds", nargs="+", type=int, default=[2023, 2024, 2025])
    result.add_argument("--search_seed", type=int, default=2023)
    result.add_argument("--window", type=int, default=60)
    result.add_argument("--horizon", type=int, default=20)
    result.add_argument("--epochs", type=int, default=100)
    result.add_argument("--patience", type=int, default=10)
    result.add_argument("--batch_size", type=int, default=64)
    result.add_argument("--learning_rate", type=float, default=0.001)
    result.add_argument("--temperature", type=float, default=1.3)
    result.add_argument("--cvar_alpha", type=float, default=0.95)
    result.add_argument("--trade_cost_bps", type=float, default=0)
    result.add_argument("--num_workers", type=int, default=4)
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--resume", action="store_true", help="reuse only fully completed matching runs")
    return result


def validate(args):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.experiment_id):
        raise ValueError("experiment_id must use letters, digits, underscores or hyphens")
    if not re.fullmatch(r"cpu|cuda:[0-9]+", args.device):
        raise ValueError("device must be cpu or a logical CUDA device, e.g. cuda:0")
    for values in (args.pools, args.models, args.seeds):
        if len(values) != len(set(values)):
            raise ValueError("Duplicate pools, models or seeds")
    if min(args.epochs, args.patience, args.batch_size) < 1 or args.num_workers < 0:
        raise ValueError("Positive epochs/patience/batch_size and nonnegative num_workers required")
    if (not np.isfinite([args.learning_rate, args.temperature, args.cvar_alpha, args.trade_cost_bps]).all()
            or args.learning_rate <= 0 or args.temperature <= 0 or not 0 < args.cvar_alpha < 1
            or not 0 <= args.trade_cost_bps < 10_000):
        raise ValueError("Invalid learning rate, temperature, confidence or costs")
    if args.window != 60 or args.horizon != 20:
        raise ValueError("Current main protocol fixes W=60/K=20 to match S&P signatures")
    if min(args.seeds + [args.search_seed]) < 0:
        raise ValueError("Seeds must be nonnegative")


def market_for(args, pool):
    return MarketData(args.csv_path, pool, args.window, args.horizon)


def protocol(args):
    options = {key: value for key, value in vars(args).items()
               if key not in ("stage", "resume", "device", "num_workers")}
    is_dfl = args.mode == "dfl"
    return dict(version=1, options=options, source_fingerprint=source_fingerprint(),
                source_csv_sha256=hashlib.sha256(Path(args.csv_path).read_bytes()).hexdigest(),
                periods=list(PERIODS),
                target_return=("end_to_end_softmax_cvar" if is_dfl else "historical_cvar_mean_tradeoff_lambda0.2"),
                forecast_input="60 historical raw-return observations; training-only normalization",
                forecast_loss=("intra-scenario K-step empirical CVaR (softmax allocation)" if is_dfl
                               else "raw-return multi-step MSE; 20-step mean forecast + 60-day historical CVaR"),
                selection="validation objective only; independent final retraining",
                learning_rate_schedule="constant", rebalance="author_schedule",
                holding="fixed target weights between rebalances",
                date_convention="Date=t; realized return=P[t+1]/P[t]-1; known prices through t-1",
                space_label={"paper_grid": "paper-search-space",
                             "fair_search": "fair-compact-validation-search",
                             "candidate": "single-candidate; not grid-tuned"}[args.space])


def open_plan(args, root):
    expected = protocol(args)
    path = root / "plan.json"
    if root.exists():
        if args.stage == "plan":
            raise FileExistsError(f"Plan already exists: {root}")
        if not path.exists():
            raise FileExistsError(f"Existing directory lacks an experiment plan: {root}")
        value = json.loads(path.read_text())
        if value["protocol"] != expected:
            raise ValueError("Existing plan differs from current code/data/options; use a new experiment_id")
        return value
    if args.stage not in ("plan", "run"):
        raise FileNotFoundError("Create --stage plan first, or use --stage run for a new experiment")
    jobs = {str(pool): {name: candidates(name, pool, args.space) for name in args.models}
            for pool in args.pools}
    search_count = sum(len(v) for group in jobs.values() for v in group.values())
    final_count = len(args.pools) * len([m for m in args.models if m in DEEP_MODELS]) * len(args.seeds)
    value = dict(protocol=expected, candidates=jobs, search_training_runs=search_count,
                 final_training_runs=final_count,
                 traditional_backtests=len(args.pools)*len([m for m in args.models if m in TRADITIONAL]))
    root.mkdir(parents=True)
    write_json(path, value)
    print(f"PLAN {root}: search={search_count}, final={final_count}, "
          f"traditional={value['traditional_backtests']}", flush=True)
    return value


def training_record(directory, name, config, market, seed):
    if not (directory / "validation.json").is_file():
        raise FileExistsError(f"Incomplete run, inspect it or use a new experiment_id: {directory}")
    metadata = json.loads((directory / "config.json").read_text())
    if (metadata["model"] != name or metadata["pool"] != market.assets or metadata["seed"] != seed
            or metadata["config"] != config or metadata["source_csv_sha256"] != market.source_hash):
        raise ValueError(f"Run identity mismatch: {directory}")
    record = json.loads((directory / "validation.json").read_text())
    digest = hashlib.sha256((directory / "checkpoint.pth").read_bytes()).hexdigest()
    if digest != record["checkpoint_sha256"] or not np.isfinite(record["val_loss"]):
        raise ValueError(f"Checkpoint or validation record mismatch: {directory}")
    return record


def search(args, root, plan):
    for pool in args.pools:
        market = market_for(args, pool)
        for name in args.models:
            if name not in DEEP_MODELS:
                continue
            directory = root / "search" / f"pool_{pool}" / name
            selected = directory / "selected.json"
            if selected.exists():
                if not args.resume:
                    raise FileExistsError(selected)
                continue
            records = []
            for index, config in enumerate(plan["candidates"][str(pool)][name]):
                run_dir = directory / f"candidate_{index:04d}"
                if args.resume and run_dir.exists():
                    result = training_record(run_dir, name, config, market, args.search_seed)
                else:
                    model, result = fit(name, config, market, args, args.search_seed, run_dir)
                    del model
                records.append(dict(candidate=index, config=config, **result))
            winner = min(records, key=lambda item: (item["val_loss"], item["candidate"]))
            write_json(directory / "selection_records.json", records)
            write_json(selected, dict(model=name, pool=pool, criterion="validation_loss", **winner))


def final_config(root, pool, name, plan):
    directory = root / "search" / f"pool_{pool}" / name
    selected = json.loads((directory / "selected.json").read_text())
    records = json.loads((directory / "selection_records.json").read_text())
    winner = min(records, key=lambda item: (item["val_loss"], item["candidate"]))
    if (selected["model"] != name or selected["pool"] != pool
            or selected["config"] not in plan["candidates"][str(pool)][name]
            or any(selected[key] != value for key, value in winner.items())
            or len(records) != len(plan["candidates"][str(pool)][name])):
        raise ValueError("Invalid selected configuration")
    return selected["config"]


def train(args, root, plan):
    for pool in args.pools:
        market = market_for(args, pool)
        for name in args.models:
            if name not in DEEP_MODELS:
                continue
            config = final_config(root, pool, name, plan)
            for seed in args.seeds:
                directory = root / "final" / f"pool_{pool}" / name / f"seed_{seed}"
                if args.resume and directory.exists():
                    training_record(directory, name, config, market, seed)
                    continue
                model, _ = fit(name, config, market, args, seed, directory)
                del model


def run_evaluation(args, root, plan):
    import torch
    device = device_for(args) if any(name in DEEP_MODELS for name in args.models) else None
    for pool in args.pools:
        market = market_for(args, pool)
        for name in args.models:
            seeds = [None] if name in TRADITIONAL else args.seeds
            for seed in seeds:
                directory = root / "final" / f"pool_{pool}" / name
                model = None
                if seed is not None:
                    directory /= f"seed_{seed}"
                    config = final_config(root, pool, name, plan)
                    training_record(directory, name, config, market, seed)
                    set_seed(seed)
                    model = make_model(name, config, market, device, mode=args.mode)
                    model.load_state_dict(torch.load(directory / "checkpoint.pth", map_location=device, weights_only=True))
                    model.eval()
                elif not directory.exists():
                    directory.mkdir(parents=True)
                    write_json(directory / "config.json", dict(model=name, pool=pool, settings=vars(args),
                               source_csv_sha256=market.source_hash))
                complete = directory / "evaluation_complete.json"
                if args.resume and complete.exists():
                    record = json.loads(complete.read_text())
                    metrics_path = directory / "backtest" / "test_metrics.csv"
                    positions_path = directory / "backtest" / "test_positions.csv"
                    if (hashlib.sha256(metrics_path.read_bytes()).hexdigest() != record["metrics_sha256"]
                            or hashlib.sha256(positions_path.read_bytes()).hexdigest() != record["positions_sha256"]):
                        raise ValueError(f"Modified completed evaluation: {directory}")
                    continue
                evaluate(name, model, market, args, directory)
                metrics_path = directory / "backtest" / "test_metrics.csv"
                write_json(complete, dict(model=name, pool=pool, seed=seed,
                           metrics_sha256=hashlib.sha256(metrics_path.read_bytes()).hexdigest(),
                           positions_sha256=hashlib.sha256((directory / "backtest" / "test_positions.csv").read_bytes()).hexdigest(),
                           runtime=runtime_versions()))
                if model is not None:
                    del model


def summarize(args, root):
    rows = []
    common_dates = None
    for pool in args.pools:
        for name in args.models:
            seeds = [None] if name in TRADITIONAL else args.seeds
            for seed in seeds:
                directory = root / "final" / f"pool_{pool}" / name
                if seed is not None:
                    directory /= f"seed_{seed}"
                completion = json.loads((directory / "evaluation_complete.json").read_text())
                if (completion["model"], completion["pool"], completion["seed"]) != (name, pool, seed):
                    raise ValueError(f"Evaluation identity mismatch: {directory}")
                path = directory / "backtest" / "test_metrics.csv"
                if hashlib.sha256(path.read_bytes()).hexdigest() != completion["metrics_sha256"]:
                    raise ValueError(f"Metrics changed after evaluation: {path}")
                positions_path = directory / "backtest" / "test_positions.csv"
                if hashlib.sha256(positions_path.read_bytes()).hexdigest() != completion["positions_sha256"]:
                    raise ValueError(f"Positions changed after evaluation: {positions_path}")
                if not (directory / "backtest" / "test_equity_curve.png").is_file():
                    raise FileNotFoundError(f"Missing equity curve: {directory}")
                positions = pd.read_csv(positions_path)
                dates = positions[["Date", "RealizationDate"]].to_numpy().tolist()
                if common_dates is None:
                    common_dates = dates
                if common_dates != dates:
                    raise ValueError("Compared methods do not share identical test return intervals")
                metric = pd.read_csv(path)
                if len(metric) != 1 or int(metric.iloc[0]["TestDays"]) != len(dates):
                    raise ValueError(f"Invalid metric row: {path}")
                if not np.isfinite(metric[["Sharpe", "Sortino", "MaxDrawdown", "FinalWealthFactor"]].to_numpy()).all():
                    raise ValueError(f"Main metrics are undefined/non-finite: {path}")
                rows.append(dict(pool=pool, model=name, seed=seed, **metric.iloc[0].to_dict()))
    detail = pd.DataFrame(rows)
    keys = ["Sharpe", "Sortino", "MaxDrawdown", "FinalWealthFactor"]
    summary = detail.groupby(["pool", "model"], sort=False)[keys].agg(["mean", "std", "count"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()
    for key in keys:
        summary.loc[summary.model.isin(TRADITIONAL), f"{key}_std"] = 0.0
    completed = root / "complete.json"
    if args.resume and completed.exists():
        record = json.loads(completed.read_text())
        for filename, key in (("individual_results.csv", "individual_sha256"), ("main_table.csv", "table_sha256")):
            if hashlib.sha256((root / filename).read_bytes()).hexdigest() != record[key]:
                raise ValueError(f"Completed summary changed: {root / filename}")
        print(f"COMPLETE: verified existing summary at {root}")
        return
    for filename in ("individual_results.csv", "main_table.csv", "complete.json"):
        if (root / filename).exists():
            raise FileExistsError(f"Summary already exists: {root / filename}")
    detail.to_csv(root / "individual_results.csv", index=False)
    summary.to_csv(root / "main_table.csv", index=False)
    write_json(root / "complete.json", dict(expected_method_pools=len(args.pools)*len(args.models),
               completed_backtests=len(rows), test_days=len(common_dates),
               all_13_methods=set(args.models) == set(METHODS), all_snp_pools=set(args.pools) == {30, 40, 50},
               individual_sha256=hashlib.sha256((root / "individual_results.csv").read_bytes()).hexdigest(),
               table_sha256=hashlib.sha256((root / "main_table.csv").read_bytes()).hexdigest()))
    print(summary.to_string(index=False))


def check(args):
    import torch
    from torch.utils.data import DataLoader
    device = device_for(args)
    provenance = json.loads(Path("model/tslib/provenance.json").read_text())
    for record in provenance["tslib"]["files"]:
        path = Path("model/tslib") / record["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["local_sha256"]:
            raise ValueError(f"Vendored source changed: {path}")
    reference = provenance["rformer"]
    if hashlib.sha256(Path(reference["local_file"]).read_bytes()).hexdigest() != reference["sha256"]:
        raise ValueError("RFormer reference source changed")
    print("Versions:", {name: importlib.metadata.version(name) for name in (
        "torch", "numpy", "pandas", "scipy", "cvxpy", "clarabel")})
    for pool in args.pools:
        market = market_for(args, pool)
        origin = int(market.test_origins()[0])
        for name in args.models:
            set_seed(args.search_seed)
            if name in TRADITIONAL:
                optimize_weights(name, market.history(origin), args.cvar_alpha)
                print(f"CHECK {pool}/{name}: portfolio constraints passed", flush=True)
                continue
            config = candidates(name, pool, "candidate")[0]
            model = make_model(name, config, market, device, mode=args.mode)
            for split in ("train", "val", "test"):
                data = make_dataset(name, market, split, args)
                batch = next(iter(DataLoader(data, batch_size=2, num_workers=0)))
                model.eval()
                model.zero_grad(set_to_none=True)
                with torch.set_grad_enabled(split == "train"):
                    loss, _ = loss_for(model, name, batch, args, device)
                    if split == "train":
                        loss.backward()
                        grads = [p.grad for p in model.parameters() if p.grad is not None]
                        if not grads or not all(torch.isfinite(g).all() for g in grads):
                            raise ValueError(f"Invalid {name} decision gradients")
                print(f"CHECK {pool}/{name}/{split}: loss={loss.item():.8f}", flush=True)
            if name != "SIT" and args.mode == "mse":
                item = market.features(origin)
                with torch.no_grad():
                    predicted = model(*(torch.from_numpy(item[key]).unsqueeze(0).to(device)
                                        for key in ("x", "x_mark", "future_mark")))[0].cpu().numpy()
                optimize_weights("MeanCVaR", market.history(origin), args.cvar_alpha, predicted)
            del model
    print("READY: actual data interfaces, model losses/gradients and portfolio solvers checked; no training or outputs written")


def main():
    args = parser().parse_args()
    validate(args)
    if args.stage == "check":
        check(args)
        return
    root = Path(args.output_root) / args.experiment_id
    plan = open_plan(args, root)
    if args.stage in ("search", "run"):
        search(args, root, plan)
    if args.stage in ("train", "run"):
        train(args, root, plan)
    if args.stage in ("evaluate", "run"):
        run_evaluation(args, root, plan)
    if args.stage in ("summarize", "run"):
        summarize(args, root)


if __name__ == "__main__":
    main()
