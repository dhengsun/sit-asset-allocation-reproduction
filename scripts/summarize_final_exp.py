"""Summarize final_exp tables and print concise verification overview."""

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, default=Path("results/final_exp"))
    args = parser.parse_args()

    tab_dir = args.out_root / "tables"
    fig_dir = args.out_root / "figures"

    print(f"=== Final Experiment Summary ({args.out_root}) ===")
    for name in (
        "table5_pool30_main.csv",
        "table1_pool40_main.csv",
        "table1_pool50_main.csv",
        "table2_ablation_summary.csv",
        "fig4_mse_vs_dfl_summary.csv",
    ):
        p = tab_dir / name
        if p.exists():
            print(f"\n--- {name} ---")
            print(pd.read_csv(p).to_string(index=False))

    for jname in ("fig3_sig_attn_summary.json", "fig7_summary.json"):
        p = tab_dir / jname
        if p.exists():
            print(f"\n--- {jname} ---")
            print(json.dumps(json.loads(p.read_text(encoding="utf-8")), indent=2))

    figs = sorted(fig_dir.glob("*.png")) if fig_dir.exists() else []
    print(f"\nFigures ({len(figs)}):", [f.name for f in figs])


if __name__ == "__main__":
    main()
