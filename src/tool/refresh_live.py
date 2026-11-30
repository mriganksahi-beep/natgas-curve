"""Refresh the live monitor after new settlements arrive.

    python -m src.tool.refresh_live path/to/g4x_update.csv path/to/ng_futures_update.csv

1. Merges the uploaded option and futures settlements into the (git-ignored) licensed data files.
2. Clears the caches built at the live cut (RND_DATA_CUTOFF = 2026-12-31).
3. Recomputes one reading for every Friday since 6 November and for the latest settlement date.
4. Rewrites the public monitor log and figure (derived numbers only).
"""
import os
import sys
os.environ.setdefault("RND_DATA_CUTOFF", "2026-12-31")
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OPT = ROOT / "data/raw/options/ng_options_near_money_v2.csv.gz"
FUT = ROOT / "data/raw/ng_curve_daily.csv"


def merge(opt_upd, fut_upd):
    o = pd.read_csv(OPT, low_memory=False)
    u = pd.read_csv(opt_upd)
    u = u[u.settle > 0]
    key = ["date", "root", "cy", "cm", "cp", "k_raw"]
    o = pd.concat([o, u]).drop_duplicates(key, keep="last").sort_values(["date", "root", "cy", "cm", "cp", "k_raw"])
    o.to_csv(OPT, index=False, compression="gzip")
    f = pd.read_csv(FUT)
    g = pd.read_csv(fut_upd)
    g.loc[g.settle <= 0, 'settle'] = float('nan')
    key = ["date", "contract_year", "contract_month"]
    f = pd.concat([f, g[f.columns.intersection(g.columns)]]).drop_duplicates(key, keep="last").sort_values(
        ["contract_year", "contract_month", "date"])
    f.to_csv(FUT, index=False)
    print("options to", o[o.root == "G4X"].date.max(), "| futures to", f.date.max())
    for d in ["data/processed/research_tool_rnd", "data/processed/research_tool_composite", "data/processed/research_tool_map"]:
        for p in (ROOT / d).glob("*20261231*"):
            p.unlink()


def readings():
    from src.tool import monitor as M
    o = pd.read_csv(OPT, usecols=["date", "root"], low_memory=False)
    last_opt = o[o.root == "G4X"].date.max()
    last_fut = pd.read_csv(FUT, usecols=["date"]).date.max()
    last = min(last_opt, last_fut)
    dates = [d.strftime("%Y-%m-%d") for d in pd.date_range("2026-11-06", last, freq="W-FRI")]
    if last not in dates:
        dates.append(last)
    rows = []
    for d in dates:
        for back in range(4):
            dd = (pd.Timestamp(d) - pd.offsets.BDay(back)).strftime("%Y-%m-%d") if back else d
            r = M.reading(dd, 2027)
            if r.get("usable"):
                break
        rows.append({k: v for k, v in r.items() if not isinstance(v, (dict, tuple))})
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()})
    pd.DataFrame(rows).to_csv(ROOT / "data/processed/tool_live/readings.csv", index=False)
    d, route, _, _ = M.market_density(str(rows[-1]["as_of"]), 2027)
    np.savez(ROOT / "data/processed/tool_live/latest.npz", grid=d["grid"], cdf=d["cdf"], pdf=d["pdf"])


if __name__ == "__main__":
    if len(sys.argv) == 3:
        merge(sys.argv[1], sys.argv[2])
    readings()
    import runpy
    runpy.run_module("src.tool.monitor_log", run_name="__main__")
    runpy.run_module("src.tool.monitor_figure", run_name="__main__")
