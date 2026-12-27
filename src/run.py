"""Rebuild all paired trials and the offline report."""

import argparse
from pathlib import Path

from .experiment import INPUT, benchmark, read_scan


def run(out=Path("results"), data=INPUT, tables_only=False):
    out = Path(out)
    scan = read_scan(data)
    tables = benchmark(scan)
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(out / f"{name}.csv", float_format="%.12g", index=False, lineterminator="\n")
    if not tables_only:
        from .report import render
        render(scan, tables, out)
    view = tables["summary"].query("budget in (30,60,90)")
    print(view[["method", "budget", "mae", "rmse", "mean_baseline_mae", "gap", "hit_rate"]]
          .to_string(index=False, float_format="{:.5f}".format))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=INPUT)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    run(args.out, args.data, args.tables_only)
