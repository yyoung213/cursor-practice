# -*- coding: utf-8 -*-
# set2: S1~S6 계산
import json, pandas as pd, numpy as np
from pathlib import Path

def read_csv_any(p, encs):
    last=None
    for e in encs:
        try: return pd.read_csv(p, encoding=e, low_memory=False)
        except Exception as ex: last=ex
    raise RuntimeError(f"read fail: {p} ({last})")

# ---- load config
CFG = json.load(open(r"C:\bigdata_contest\config\signals_config.json","r",encoding="utf-8"))
BASE = Path(CFG["data"]["base_dir"])
SET2 = BASE/CFG["data"]["set2_path"]
ENC = CFG["data"]["encoding_try"]
SV  = CFG["data"]["sentinel_missing"]
KEY, YM = CFG["keys"]["store_id"], CFG["keys"]["year_month"]

c = CFG["columns"]
col_rc_sales = c["rc_sales_class"]
col_ind_rate = c["industry_sales_rate"]
col_ind_pct12= c["industry_pct12"]
col_rc_uniq  = c["rc_unique_cust_class"]
col_rc_tx    = c["rc_tx_class"]

ORD = CFG["ordinal_map"]["RC_map_1to6"]

df = read_csv_any(SET2, ENC).replace(SV, np.nan)
df = df.loc[~pd.concat([df[KEY], df[YM]], axis=1).duplicated()].copy()
df["_YM_INT"] = pd.to_numeric(df[YM], errors="coerce")
df = df.sort_values([KEY, "_YM_INT", YM]).drop(columns=["_YM_INT"]).reset_index(drop=True)

# 서열 매핑
for c_ in [col_rc_sales, col_rc_uniq, col_rc_tx]:
    if c_ in df.columns:
        df[c_+"_num"] = df[c_].map(ORD).astype(float)

g = df.groupby(KEY, group_keys=False)

# S1: 연속 악화(3개월) — +1씩 3회 연속
def s1_func(d):
    x = d[col_rc_sales+"_num"]
    diff = x.diff()
    hit = (diff >= 1).astype(int)
    return ((hit.rolling(3, min_periods=3).sum() == 3)).astype(int)

# EWMA 보조함수
def rolling_sigma_via_mr(x, w=6):
    d2=1.128; mr=x.diff().abs()
    return mr.rolling(w, min_periods=3).mean() / d2

lam, W, L = CFG["signals"]["S2_ewma_alarm"]["lambda"], CFG["signals"]["S2_ewma_alarm"]["W"], CFG["signals"]["S2_ewma_alarm"]["L"]
def s2_ewma(d):
    x = d[col_rc_sales+"_num"]
    mu = x.rolling(W, min_periods=3).mean()
    sigma = rolling_sigma_via_mr(x, W)
    ewma = x.ewm(alpha=lam, adjust=False).mean()
    sigma_e = sigma * np.sqrt(lam/(2 - lam))
    ucl = mu + L*sigma_e
    return (ewma >= ucl).astype(int)

def s3_yoy(d):
    v = pd.to_numeric(d[col_ind_rate], errors="coerce")
    yoy = v - v.shift(12)
    return (yoy <= CFG["signals"]["S3_yoy_drop_ppt"]["yoy_drop_ppt"]).astype(int)

def s4_pctlow(d):
    v = pd.to_numeric(d[col_ind_pct12], errors="coerce")
    cond = v >= CFG["signals"]["S4_industry_pct_low2"]["threshold"]
    return (cond & cond.shift(1)).astype(int)

def s5_uc(d):
    x = d[col_rc_uniq+"_num"]; diff = x - x.shift(1)
    return (diff >= CFG["signals"]["S5_unique_cust_drop2"]["steps"]).astype(int)

def s6_tx(d):
    x = d[col_rc_tx+"_num"]; diff = x - x.shift(1)
    return (diff >= CFG["signals"]["S6_tx_drop2"]["steps"]).astype(int)

out = pd.DataFrame({KEY: df[KEY], YM: df[YM]})
out["S1"] = g.apply(s1_func).reset_index(level=0, drop=True)
out["S2"] = g.apply(s2_ewma).reset_index(level=0, drop=True)
out["S3"] = g.apply(s3_yoy).reset_index(level=0, drop=True)
out["S4"] = g.apply(s4_pctlow).reset_index(level=0, drop=True)
out["S5"] = g.apply(s5_uc).reset_index(level=0, drop=True)
out["S6"] = g.apply(s6_tx).reset_index(level=0, drop=True)

OUT = BASE/"outputs_signals"; OUT.mkdir(exist_ok=True, parents=True)
out_path = OUT/"signals_set2.csv"
out.to_csv(out_path, index=False, encoding="utf-8-sig")

print(f"[OK] {out_path} rows={len(out):,}")
print(out.head(10).to_string(index=False))
print("\n[발생비율(%)]:")
print((out[["S1","S2","S3","S4","S5","S6"]].sum()/len(out)*100).round(2).to_string())

