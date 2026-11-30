# Colab cell: refresh the squeeze-premium monitor with the latest NYMEX settlements.
# Paste into a new Colab cell and run. Needs the DATABENTO_API_KEY Colab secret (same as before).
# It prints the cost first and stops if it is above MAX_USD. Output: two small CSV files in
# MyDrive/natgas_options/ - upload both to Claude. Licensed data: do not commit them to GitHub.
!pip -q install databento pandas
from google.colab import drive, userdata
drive.mount("/content/drive")
import re
from pathlib import Path
import numpy as np, pandas as pd, databento as db

START = "2026-11-18"          # overlaps the last data we have
MAX_USD = 10
DS = "GLBX.MDP3"
OUT = Path("/content/drive/MyDrive/natgas_options"); OUT.mkdir(parents=True, exist_ok=True)
client = db.Historical(userdata.get("DATABENTO_API_KEY"))
END = client.metadata.get_dataset_range(dataset=DS)["end"][:10]
SYMS = ["G4X.OPT", "NG.FUT"]
cost = client.metadata.get_cost(dataset=DS, symbols=SYMS, stype_in="parent", schema="statistics", start=START, end=END)
print(f"{START} -> {END}: ${cost:.2f}")
assert cost <= MAX_USD, "More than MAX_USD - paste this output to Claude instead"

KEEP = {db.StatType.SETTLEMENT_PRICE: "settle", db.StatType.CLEARED_VOLUME: "volume", db.StatType.OPEN_INTEREST: "oi"}
df = client.timeseries.get_range(dataset=DS, symbols=SYMS, stype_in="parent", schema="statistics",
                                 start=START, end=END).to_df(map_symbols=True)
df = df[df["stat_type"].isin(list(KEEP))].copy()
df["date"] = pd.to_datetime(df["ts_ref"]).dt.tz_convert("UTC").dt.normalize().dt.tz_localize(None)
df["field"] = df["stat_type"].map(KEEP)
df["value"] = np.where(df["stat_type"] == db.StatType.SETTLEMENT_PRICE, df["price"], df["quantity"])
last = df.sort_index().groupby(["date", "symbol", "field"], as_index=False)["value"].last()
w = last.pivot_table(index=["date", "symbol"], columns="field", values="value", aggfunc="last").reset_index()
MC = {c: i + 1 for i, c in enumerate("FGHJKMNQUVXZ")}
def full_year(d, y):
    y = int(y); f = 2000 + y if y >= 10 else (d.year // 10) * 10 + y
    return f + 10 if f < d.year - 1 else f

# options on the March-April spread (G4X)
po = re.compile(r"^G4X(?P<m>[FGHJKMNQUVXZ])(?P<y>\d{1,2})\s+(?P<cp>[CP])(?P<k>-?\d+)$")
o = []
for r in w.itertuples():
    m = po.match(str(r.symbol).strip())
    if m and getattr(r, "settle", np.nan) == getattr(r, "settle", np.nan):
        o.append(dict(date=r.date.date(), root="G4X", cy=full_year(r.date, m["y"]), cm=MC[m["m"]], cp=m["cp"],
                      k_raw=int(m["k"]), settle=r.settle, volume=getattr(r, "volume", np.nan), oi=getattr(r, "oi", np.nan)))
o = pd.DataFrame(o); o.to_csv(OUT / "g4x_update.csv", index=False)

# outright NG futures
pf = re.compile(r"^NG(?P<m>[FGHJKMNQUVXZ])(?P<y>\d{1,2})$")
f = []
for r in w.itertuples():
    m = pf.match(str(r.symbol).strip())
    if m:
        f.append(dict(date=r.date.date(), symbol=r.symbol, contract_year=full_year(r.date, m["y"]), contract_month=MC[m["m"]],
                      settle=getattr(r, "settle", np.nan), volume=getattr(r, "volume", np.nan), open_interest=getattr(r, "oi", np.nan)))
f = pd.DataFrame(f); f.to_csv(OUT / "ng_futures_update.csv", index=False)
print("options rows", len(o), "dates", o.date.min(), "->", o.date.max())
print("futures rows", len(f), "dates", f.date.min(), "->", f.date.max())
print("Saved g4x_update.csv and ng_futures_update.csv in", OUT)
