# -*- coding: utf-8 -*-
"""
S1~S8 신호 CSV(set2/set3)를 읽어 점수화(RAG) 및 요약 산출.
- 입력: outputs_signals/signals_set2.csv, signals_set3.csv
- 출력:
  1) outputs_signals/signals_all.csv        # 신호 합본
  2) outputs_rag/rag_by_store_month.csv     # 점포×월 점수+등급
  3) outputs_rag/topk_recent.csv            # 최근 N개월 Top-K 위험 점포
  4) outputs_rag/monthly_counts.csv         # 월별 신호 발생 건수
"""
import json, pandas as pd, numpy as np
from pathlib import Path

CFG = json.load(open(r"C:\bigdata_contest\config\signals_config.json","r",encoding="utf-8"))
BASE = Path(CFG["data"]["base_dir"])
KEY, YM = CFG["keys"]["store_id"], CFG["keys"]["year_month"]
W_T1, W_T2 = CFG["weights"]["tier1"], CFG["weights"]["tier2"]
RED_MIN, AMB_MIN = CFG["thresholds"]["red_min"], CFG["thresholds"]["amber_min"]
RECENT_M = CFG["scoring"]["topk_recent_months"]
TOPK_FRAC = CFG["scoring"]["topk_fraction"]

SIG_DIR = BASE/"outputs_signals"; RAG_DIR = BASE/"outputs_rag"
RAG_DIR.mkdir(exist_ok=True, parents=True)

s2 = pd.read_csv(SIG_DIR/"signals_set2.csv", low_memory=False)
s3 = pd.read_csv(SIG_DIR/"signals_set3.csv", low_memory=False)

# merge by (store, ym) — 신호만 합치기 (원본 데이터 병합 아님)
all_sig = s2.merge(s3, on=[KEY, YM], how="outer")
# NA → 0 (신호 플래그이므로)
for c in ["S1","S2","S3","S4","S5","S6","S7","S8"]:
    if c in all_sig.columns:
        all_sig[c] = pd.to_numeric(all_sig[c], errors="coerce").fillna(0).astype(int)

# 점수 계산
all_sig["score"] = (
    W_T1 * (all_sig["S1"] + all_sig["S2"] + all_sig["S3"] + all_sig["S4"]) +
    W_T2 * (all_sig["S5"] + all_sig["S6"] + all_sig["S7"] + all_sig["S8"])
)
def to_rag(s):
    if s >= RED_MIN: return "RED"
    if s >= AMB_MIN: return "AMBER"
    return "GREEN"
all_sig["RAG"] = all_sig["score"].apply(to_rag)

# 정렬
all_sig["_YM_INT"] = pd.to_numeric(all_sig[YM], errors="coerce")
all_sig = all_sig.sort_values([KEY, "_YM_INT", YM]).drop(columns=["_YM_INT"]).reset_index(drop=True)

# 저장 (합본)
all_path = SIG_DIR/"signals_all.csv"
all_sig.to_csv(all_path, index=False, encoding="utf-8-sig")
print(f"[OK] {all_path} rows={len(all_sig):,}")

# 1) 점포×월 RAG 테이블
rag_cols = [KEY, YM, "score", "RAG", "S1","S2","S3","S4","S5","S6","S7","S8"]
rag_tbl = all_sig[rag_cols].copy()
rag_path = RAG_DIR/"rag_by_store_month.csv"
rag_tbl.to_csv(rag_path, index=False, encoding="utf-8-sig")
print(f"[OK] {rag_path}")

# 2) 최근 N개월 Top-K 위험 점포
# 최근 N개월 = 전체 TA_YM 고유값을 정렬 → 마지막 N개
ym_unique = pd.to_numeric(all_sig[YM], errors="coerce").dropna().astype(int).sort_values().unique()
recent_ym = ym_unique[-RECENT_M:] if len(ym_unique) >= RECENT_M else ym_unique
recent_mask = all_sig[YM].astype(int).isin(recent_ym)

grp = all_sig.loc[recent_mask].groupby(KEY)
topk = grp.agg(
    recent_score_sum = ("score","sum"),
    red_cnt = ("RAG", lambda s: (s=="RED").sum()),
    amber_cnt = ("RAG", lambda s: (s=="AMBER").sum()),
    green_cnt = ("RAG", lambda s: (s=="GREEN").sum())
).reset_index()

# 정렬 기준: red_cnt desc → recent_score_sum desc
topk = topk.sort_values(["red_cnt","recent_score_sum"], ascending=[False, False])

K = max(1, int(len(topk) * TOPK_FRAC))
topk_out = topk.head(K)
topk_path = RAG_DIR/"topk_recent.csv"
topk_out.to_csv(topk_path, index=False, encoding="utf-8-sig")
print(f"[OK] {topk_path} (Top {TOPK_FRAC*100:.0f}%, {K}개)")

# 3) 월별 신호 발생 건수
mcounts = all_sig.groupby(all_sig[YM].astype(int)).agg(
    S1=("S1","sum"), S2=("S2","sum"), S3=("S3","sum"), S4=("S4","sum"),
    S5=("S5","sum"), S6=("S6","sum"), S7=("S7","sum"), S8=("S8","sum"),
    RED=("RAG", lambda s: (s=="RED").sum()),
    AMBER=("RAG", lambda s: (s=="AMBER").sum()),
    GREEN=("RAG", lambda s: (s=="GREEN").sum())
).reset_index().rename(columns={YM:"TA_YM"})
mc_path = RAG_DIR/"monthly_counts.csv"
mcounts.to_csv(mc_path, index=False, encoding="utf-8-sig")
print(f"[OK] {mc_path}")

# 콘솔 미리보기
print("\n[샘플 — rag_by_store_month]")
print(rag_tbl.head(10).to_string(index=False))
print("\n[샘플 — topk_recent]")
print(topk_out.head(10).to_string(index=False))
print("\n[샘플 — monthly_counts]")
print(mcounts.head(10).to_string(index=False))
