"""Finalized SIT pool configurations and provenance helpers (2026-12-25)."""

import json
import re
import secrets
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

AUTHOR_COMMIT = "34e9c5a939ffcfcdf535baf71427518bb1eec741"

# Finalized S&P 100 pool profiles (30 & 50 exact author test.sh; 40 finalized Table 4 Panel E)
FINAL_PROFILES = {
    30: {"d_model": 8, "n_heads": 8, "num_layers": 1, "hidden_c": 64, "ff_dim": 64},
    40: {"d_model": 32, "n_heads": 8, "num_layers": 2, "hidden_c": 16, "ff_dim": 16},
    50: {"d_model": 8, "n_heads": 8, "num_layers": 2, "hidden_c": 64, "ff_dim": 8},
}
AUTHOR_PROFILES = FINAL_PROFILES

# Finalized author 34e9c5a training defaults
AUTHOR_COMMON = {
    "window_size": 60,
    "horizon": 20,
    "sig_input_dim": 2,
    "cross_sig_dim": 1,
    "time_feat_dim": 3,
    "max_position": 5,
    "dropout": 0.1,
    "temperature": 1.3,
    "cvar_alpha": 0.95,
    "trade_cost_bps": 0.0,
    "num_workers": 0,
    "itr": 3,
    "train_epochs": 30,
    "batch_size": 64,
    "patience": 3,
    "learning_rate": 0.001,
    "lradj": "type1",
    "seed": 2023,
    "des": "FinalAuthor",
}


def now() -> str:
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def new_run_id() -> str:
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
    return f"sit_{stamp}_{secrets.token_hex(3)}"


def validate_run_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError("run_id must start with a letter/digit and contain only letters, digits, _, - or .")
    return value


def json_file(path, data) -> None:
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, default=str)
        stream.write("\n")


def setting_name(pool: int, des: str, tau: float = 1.3, rep: int = 0, cost_bps: float = 0.0) -> str:
    p = FINAL_PROFILES[pool]
    return (
        f"dp{pool}_Signature_FULL_dp{pool}_sl60_pl20_dm{p['d_model']}_nh{p['n_heads']}_"
        f"nl{p['num_layers']}_si2_sc1_hc{p['hidden_c']}_mp5_ff{p['ff_dim']}_"
        f"de{des}_tp{tau}_cb{cost_bps}_{rep}"
    )
