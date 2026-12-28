import hashlib
import itertools
import importlib.metadata
import json
import random
import time
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from data_provider.benchmark_data import MarketData, ReturnDataset
from utils.portfolio import TRADITIONAL, optimize_weights, save_backtest


DEEP_MODELS = ("SIT", "Autoformer", "DLinear", "FEDformer", "PatchTST", "iTransformer",
               "NSformer", "TimesNet", "RFormer")
METHODS = DEEP_MODELS + TRADITIONAL


def write_json(path: Path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def runtime_versions() -> dict:
    import torch
    return dict(python=sys.version, cuda_build=torch.version.cuda,
                packages={name: importlib.metadata.version(name) for name in (
                    "torch", "numpy", "pandas", "scipy", "cvxpy", "clarabel",
                    "scikit-learn", "sympy")})


def candidates(name: str, pool: int, space: str) -> list[dict]:
    if name not in DEEP_MODELS:
        return []
    if space == "candidate":
        if name == "SIT":
            heads, layers, hidden, ff = {30: (8, 1, 32, 64), 40: (4, 2, 8, 32),
                                        50: (8, 2, 32, 8)}[pool]
            return [dict(d_model=8, ff_dim=ff, n_heads=heads, num_layers=layers, hidden_c=hidden)]
        if name == "RFormer":
            return [dict(d_model=16, n_heads=4, num_layers=1, sig_level=2, sig_patch=10)]
        base = dict(d_model=64, ff_dim=64, n_heads=4, num_layers=2)
        if name == "NSformer":
            base.update(p_hidden=128, p_layers=2)
        if name == "TimesNet":
            base["top_k"] = 5
        return [base]
    if space == "fair_search":
        if name == "DLinear":
            return candidates(name, pool, "candidate")
        if name == "SIT":
            return candidates(name, pool, "candidate")
        if name == "RFormer":
            return [dict(d_model=m, n_heads=h, num_layers=l, sig_level=s, sig_patch=10)
                    for m, h, l, s in itertools.product((8, 16, 32), (2, 4, 8), (1, 2), (2, 3))]
        base = [dict(d_model=m, ff_dim=m, n_heads=4, num_layers=l)
                for m in (32, 64, 128) for l in (1, 2)]
        if name == "NSformer":
            return [dict(item, p_hidden=ph, p_layers=pl)
                    for item in base for ph in (64, 128, 256) for pl in (1, 2)]
        if name == "TimesNet":
            return [dict(item, top_k=5) for item in base]
        return base
    if space != "paper_grid":
        raise ValueError(space)
    if name == "DLinear":
        # Latent width/heads/layers do not affect DLinear; do not retrain duplicates.
        return candidates(name, pool, "candidate")
    if name == "RFormer":
        return [dict(d_model=m, n_heads=h, num_layers=l, sig_level=s, sig_patch=10)
                for m, h, l, s in itertools.product((8, 16, 32), (2, 4, 8), (1, 2), (2, 3))]
    widths = (8, 16, 32, 64) if name == "SIT" else (32, 64, 128, 256)
    base = [dict(d_model=m, ff_dim=f, n_heads=h, num_layers=l)
            for m, f, h, l in itertools.product(widths, widths, (2, 4, 8), (1, 2))]
    if name == "SIT":
        return [dict(item, hidden_c=h) for item in base for h in (8, 16, 32)]
    if name == "NSformer":
        return [dict(item, p_hidden=h, p_layers=l) for item in base
                for h, l in itertools.product((64, 128, 256), (1, 2))]
    if name == "TimesNet":
        return [dict(item, top_k=k) for item in base for k in (3, 5, 7)]
    return base


def set_seed(seed: int):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_for(args):
    import torch
    if args.device == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; use --device cpu for a CPU check")
    return torch.device(args.device)


def make_model(name: str, config: dict, market: MarketData, device, mode: str = "mse"):
    if name == "SIT":
        from model.SIT import Model
        fields = dict(data_pool=market.assets, dropout=0.1, sig_input_dim=2, cross_sig_dim=1,
                      max_position=5, time_feat_dim=3, **config)
        return Model(SimpleNamespace(**fields)).to(device)
    from model.forecast_baselines import ForecastModel
    return ForecastModel(name, config, market.assets, market.window, market.horizon,
                         market.mean, market.std, raw_logits=(mode == "dfl")).to(device)


def make_dataset(name: str, market: MarketData, split: str, args):
    if name != "SIT":
        return ReturnDataset(market, split)
    from data_provider.data_loader import PrecomputedSigDataset
    cache_dir = Path(args.cache_root) / f"pool_{market.assets}"
    return PrecomputedSigDataset(str(cache_dir), split)


def _cvar_loss_from_logits(logits, future, temperature: float, cvar_alpha: float):
    import torch
    weights = torch.softmax(logits / temperature, -1)
    losses = -(weights * future).sum(-1)
    var = torch.quantile(losses, cvar_alpha, dim=1, keepdim=True)
    return (var.squeeze(1) + torch.relu(losses - var).mean(1) / (1 - cvar_alpha)).mean()


def loss_for(model, name: str, batch: dict, args, device):
    import torch
    if name == "SIT":
        _, logits = model(*(batch[key].to(device) for key in ("x_sigs", "cross_sigs", "date_feats")))
        future = batch["future_return_unscaled"].to(device)
        loss = _cvar_loss_from_logits(logits, future, args.temperature, args.cvar_alpha)
    else:
        logits = model(*(batch[key].to(device) for key in ("x", "x_mark", "future_mark")))
        future = batch["returns"].to(device)
        if logits.shape != future.shape:
            raise ValueError("Prediction and target shapes differ")
        if getattr(args, "mode", "mse") == "dfl":
            loss = _cvar_loss_from_logits(logits, future, args.temperature, args.cvar_alpha)
        else:
            loss = torch.nn.functional.mse_loss(logits, future)
    if not torch.isfinite(logits).all() or not torch.isfinite(future).all() or not torch.isfinite(loss):
        raise ValueError(f"Non-finite {name} prediction, target or loss")
    return loss, len(future)


def fit(name: str, config: dict, market: MarketData, args, seed: int, directory: Path):
    import torch
    from torch.utils.data import DataLoader
    if directory.exists():
        raise FileExistsError(f"Refusing to overwrite training run: {directory}")
    set_seed(seed)
    device = device_for(args)
    model = make_model(name, config, market, device, mode=getattr(args, "mode", "mse"))
    train_data = make_dataset(name, market, "train", args)
    val_data = make_dataset(name, market, "val", args)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, generator=generator, drop_last=False)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, drop_last=False)
    directory.mkdir(parents=True)
    write_json(directory / "config.json", dict(model=name, pool=market.assets, config=config,
               seed=seed, source_csv_sha256=market.source_hash, settings=vars(args),
               runtime=runtime_versions()))
    np.savez(directory / "return_scaler.npz", mean=market.mean, std=market.std)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    best, best_epoch, stale, history = float("inf"), -1, 0, []
    for epoch in range(args.epochs):
        start = time.time()
        model.train()
        train_sum, count = 0.0, 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss, size = loss_for(model, name, batch, args, device)
            loss.backward()
            for parameter in model.parameters():
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    raise ValueError(f"Non-finite gradient in {name}")
            optimizer.step()
            train_sum += loss.item() * size
            count += size
        if count == 0:
            raise ValueError("Empty training loader")
        model.eval()
        val_sum, val_count = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                loss, size = loss_for(model, name, batch, args, device)
                val_sum += loss.item() * size
                val_count += size
        if val_count == 0:
            raise ValueError("Empty validation loader")
        validation = val_sum / val_count
        history.append(dict(epoch=epoch + 1, train_loss=train_sum/count, val_loss=validation,
                            seconds=time.time()-start))
        pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
        print(f"{name} pool={market.assets} seed={seed} epoch={epoch+1} "
              f"train={train_sum/count:.8f} val={validation:.8f}", flush=True)
        if validation < best:
            best, best_epoch, stale = validation, epoch + 1, 0
            torch.save(model.state_dict(), directory / "checkpoint.pth")
        else:
            stale += 1
        if stale >= args.patience:
            break
    result = dict(val_loss=best, best_epoch=best_epoch, epochs_completed=len(history), seed=seed,
                  checkpoint_sha256=hashlib.sha256((directory / "checkpoint.pth").read_bytes()).hexdigest())
    write_json(directory / "validation.json", result)
    model.load_state_dict(torch.load(directory / "checkpoint.pth", map_location=device, weights_only=True))
    model.eval()
    return model, result


def prediction_policy(name: str, model, market: MarketData, args, directory: Path):
    import torch
    device = next(model.parameters()).device
    cache = make_dataset(name, market, "test", args) if name == "SIT" else None
    first = market.origins("test")[0]
    prediction_rows = []

    def policy(origin: int):
        with torch.no_grad():
            if name == "SIT":
                offset = origin - first
                sample = max(0, offset - market.horizon + 1)
                step = offset - sample
                item = cache[sample]
                tensors = [torch.from_numpy(np.array(item[key], copy=True)).unsqueeze(0).to(device)
                           for key in ("x_sigs", "cross_sigs", "date_feats")]
                _, logits = model(*tensors)
                predicted = logits[0, step].cpu().numpy()
                weights = torch.softmax(logits[0, step] / args.temperature, -1).cpu().numpy()
            else:
                item = market.features(origin)
                tensors = [torch.from_numpy(item[key]).unsqueeze(0).to(device)
                           for key in ("x", "x_mark", "future_mark")]
                if getattr(args, "mode", "mse") == "dfl":
                    pred_logits = model(*tensors)[0]
                    mean_logits = pred_logits.mean(dim=0)
                    predicted = mean_logits.cpu().numpy()
                    weights = torch.softmax(mean_logits / args.temperature, -1).cpu().numpy()
                else:
                    # Author 34e9c5a:exp/exp_main_DL.py: use full K-step forecast trajectory for Mean-CVaR.
                    pred_scn = model(*tensors)[0].cpu().numpy()
                    predicted = pred_scn.mean(axis=0)
                    weights = optimize_weights("MeanCVaR", market.history(origin), args.cvar_alpha, pred_scn)
        if not np.isfinite(predicted).all():
            raise ValueError("Non-finite evaluation prediction")
        prediction_rows.append(dict(Date=market.dates[origin].strftime("%Y-%m-%d"), **{
            f"Prediction_{asset}": float(value) for asset, value in zip(market.asset_names, predicted)}))
        return weights

    return policy, prediction_rows


def rebalance_dates() -> list[str]:
    # Read the author's schedule without importing the legacy experiment and its side effects.
    import ast
    source = Path(__file__).with_name("exp_main.py")
    tree = ast.parse(source.read_text())
    node = next(node for node in tree.body if isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "REBAL_DATES_STR" for t in node.targets))
    return ast.literal_eval(node.value)


def evaluate(name: str, model, market: MarketData, args, directory: Path):
    if name in TRADITIONAL:
        policy = lambda origin: optimize_weights(name, market.history(origin), args.cvar_alpha)
        rows = None
    else:
        policy, rows = prediction_policy(name, model, market, args, directory)
    metrics = save_backtest(directory / "backtest", market, policy, rebalance_dates(), args.trade_cost_bps)
    if rows is not None:
        pd.DataFrame(rows).to_csv(directory / "backtest" / "decision_predictions.csv", index=False)
    return metrics


def source_fingerprint() -> str:
    digest = hashlib.sha256()
    paths = [Path("run_main.py")]
    for folder in ("data_provider", "exp", "model", "utils"):
        paths.extend(sorted(Path(folder).rglob("*.py")))
    for path in sorted(paths):
        digest.update(str(path).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()
