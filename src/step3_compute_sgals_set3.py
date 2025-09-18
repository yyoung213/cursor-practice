# -*- coding: utf-8 -*-
# set3: S7~S8 계산
import json, pandas as pd, numpy as np
from pathlib import Path

def read_csv_any(p, encs):
    last=None
    for e in encs:
        try: return pd.read_csv(p, encoding=e, low_memory=False)
        except Exception as ex: last=ex
    raise RuntimeError(f"read fail: {p} ({last})")

CFG = json.load(open(r"C:\bigdata_contest\config\signals_config.json","r",encoding="utf-8"))
BASE = Path(CFG["data"]["base_dir"])
SET3 = BASE/CFG["data"]["set3_path"]
ENC = CFG["data"]["encoding_try"]
SV  = CFG["data"]["sentinel_missing"]
KEY, YM = CFG["keys"]["store_id"], CFG["keys"]["year_month"]
c = CFG["columns"]
col_new, col_reu = c["new_ratio"], c["reu_ratio"]

df = read_csv_any(SET3, ENC).replace(SV, np.nan)
df = df.loc[~pd.concat([df[KEY], df[YM]], axis=1).duplicated()].copy()
df["_YM_INT"] = pd.to_numeric(df[YM], errors="coerce")
df = df.sort_values([KEY, "_YM_INT", YM]).drop(columns=["_YM_INT"]).reset_index(drop=True)

def two_month_sum_drop(d, col, thr):
    v = pd.to_numeric(d[col], errors="coerce")
    sum2_now  = v + v.shift(1)
    sum2_prev = v.shift(2) + v.shift(3)
    return ( (sum2_now - sum2_prev) <= thr ).astype(int)

thr7 = CFG["signals"]["S7_new_ratio_cooldown"]["two_month_drop_ppt"]
thr8 = CFG["signals"]["S8_reu_ratio_erosion"]["two_month_drop_ppt"]

g = df.groupby(KEY, group_keys=False)
out = pd.DataFrame({KEY: df[KEY], YM: df[YM]})
out["S7"] = g.apply(lambda d: two_month_sum_drop(d, col_new, thr7)).reset_index(level=0, drop=True)
out["S8"] = g.apply(lambda d: two_month_sum_drop(d, col_reu, thr8)).reset_index(level=0, drop=True)

OUT = BASE/"outputs_signals"; OUT.mkdir(exist_ok=True, parents=True)
out_path = OUT/"signals_set3.csv"
out.to_csv(out_path, index=False, encoding="utf-8-sig")

print(f"[OK] {out_path} rows={len(out):,}")
print(out.head(10).to_string(index=False))
print("\n[발생비율(%)]:")
print((out[["S7","S8"]].sum()/len(out)*100).round(2).to_string())
