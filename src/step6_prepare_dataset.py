# -*- coding: utf-8 -*-
r"""
학습 데이터셋 준비 (STEP 6 - 준비 단계)

입력:
  - outputs/dataset2_sorted_no_ymdt.csv   (set2: 등급/지표)
  - outputs/dataset3_sorted_no_ymdt.csv   (set3: 고객 비율 지표)
  - outputs_signals/signals_all.csv       (S1~S8, score, RAG)

출력:
  - outputs_ml/train_dataset.csv          (X + y_next_red + 메타(ENCODED_MCT, TA_YM))

타깃 정의:
  - y_next_red = "다음 달 RAG == RED"
  - YM_DT를 만들지 않고, TA_YM(YYYYMM 정수)만 사용
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ------------------------
# 경로/상수
# ------------------------
BASE = Path(r"C:\bigdata_contest")
SET2 = BASE / "data" / "dataset2_sorted.csv"
SET3 = BASE / "data" / "dataset3_sorted.csv"
SIGS = BASE / "outputs_signals" / "signals_all.csv"

OUTD = BASE / "outputs_ml"
OUTD.mkdir(parents=True, exist_ok=True)

KEY, YM = "ENCODED_MCT", "TA_YM"
SV = -999999.9

# 서열 매핑(1~6)
ORD = {
    "1_10%이하": 1,
    "2_10-25%": 2,
    "3_25-50%": 3,
    "4_50-75%": 4,
    "5_75-90%": 5,
    "6_90%초과(하위 10% 이하)": 6,
}

# ------------------------
# 유틸
# ------------------------
def read_csv_any(p: Path) -> pd.DataFrame:
    """여러 인코딩을 시도하여 CSV 로드"""
    for enc in ["utf-8", "cp949", "euc-kr", "latin1"]:
        try:
            return pd.read_csv(p, encoding=enc, low_memory=False)
        except Exception:
            pass
    raise RuntimeError(f"CSV read failed: {p}")

def sort_unique(df: pd.DataFrame) -> pd.DataFrame:
    """(KEY, TA_YM) 중복 제거 후, ENCODED_MCT → TA_YM(정수) 오름차순 정렬"""
    df = df.replace(SV, np.nan).copy()
    df = df.loc[~pd.concat([df[KEY], df[YM]], axis=1).duplicated()].copy()
    df["_YM_INT"] = pd.to_numeric(df[YM], errors="coerce")
    df = df.sort_values([KEY, "_YM_INT", YM]).drop(columns=["_YM_INT"]).reset_index(drop=True)
    return df

def next_ym_int(ym: int) -> int:
    """YYYYMM -> 다음달 YYYYMM"""
    ym = int(ym)
    y, m = ym // 100, ym % 100
    y2, m2 = (y + 1, 1) if m == 12 else (y, m + 1)
    return y2 * 100 + m2

# ------------------------
# 1) 데이터 로드/정렬
# ------------------------
s2 = sort_unique(read_csv_any(SET2))
s3 = sort_unique(read_csv_any(SET3))
sig = sort_unique(read_csv_any(SIGS))

# ------------------------
# 2) 사용할 컬럼/파생 정의
# ------------------------
# set2: 핵심 컬럼 확보(없으면 NaN 채움)
use2 = [
    "RC_M1_SAA",
    "M1_SME_RY_SAA_RAT",
    "M12_SME_RY_SAA_PCE_RT",
    "RC_M1_UE_CUS_CN",
    "RC_M1_TO_UE_CT",
    "RC_M1_AV_NP_AT",
]
for c in use2:
    if c not in s2.columns:
        s2[c] = np.nan

# 등급형 → 숫자형
for c in ["RC_M1_SAA", "RC_M1_UE_CUS_CN", "RC_M1_TO_UE_CT", "RC_M1_AV_NP_AT"]:
    if c in s2.columns:
        s2[c + "_num"] = s2[c].map(ORD).astype(float)

# set3: 고객 비율
use3 = ["MCT_UE_CLN_NEW_RAT", "MCT_UE_CLN_REU_RAT"]
for c in use3:
    if c not in s3.columns:
        s3[c] = np.nan

# ------------------------
# 3) set2 파생(그룹별 lag/변화/롤링)
# ------------------------
def add_time_feats(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(KEY, group_keys=False)

    # 간단 별칭(가독성)
    df["SAA_num"] = df.get("RC_M1_SAA_num")
    df["UE_num"]  = df.get("RC_M1_UE_CUS_CN_num")
    df["TX_num"]  = df.get("RC_M1_TO_UE_CT_num")
    df["AV_num"]  = df.get("RC_M1_AV_NP_AT_num")

    base_cols = [
        "SAA_num",
        "UE_num",
        "TX_num",
        "AV_num",
        "M1_SME_RY_SAA_RAT",
        "M12_SME_RY_SAA_PCE_RT",
    ]
    for col in base_cols:
        if col not in df.columns:
            df[col] = np.nan
        df[col + "_lag1"]   = g[col].shift(1)
        df[col + "_chg1"]   = df[col] - df[col + "_lag1"]
        df[col + "_rmean3"] = g[col].rolling(3, min_periods=2).mean().reset_index(level=0, drop=True)
        df[col + "_rstd3"]  = g[col].rolling(3, min_periods=2).std().reset_index(level=0, drop=True)
    return df

s2 = add_time_feats(s2)

# ------------------------
# 4) set3 파생
# ------------------------
g3 = s3.groupby(KEY, group_keys=False)
for col in use3:
    s3[col + "_lag1"]   = g3[col].shift(1)
    s3[col + "_chg1"]   = s3[col] - s3[col + "_lag1"]
    s3[col + "_rmean3"] = g3[col].rolling(3, min_periods=2).mean().reset_index(level=0, drop=True)

# ------------------------
# 5) set2↔set3 (KEY, YM)로 필요한 열만 병합 (학습용)
# ------------------------
feat_cols2 = [c for c in s2.columns if c.endswith(("_num","_lag1","_chg1","_rmean3","_rstd3"))] \
             + ["M1_SME_RY_SAA_RAT","M12_SME_RY_SAA_PCE_RT"]

feat_cols3 = [c for c in s3.columns if c.endswith(("_lag1","_chg1","_rmean3")) and ("NEW_RAT" in c or "REU_RAT" in c)] \
             + use3

X = s2[[KEY, YM] + feat_cols2].merge(
    s3[[KEY, YM] + feat_cols3],
    on=[KEY, YM], how="left"
)

# ------------------------
# 6) 타깃 y: "다음 달 RAG == RED" (왼쪽: 현재월, 오른쪽: 다음월)
# ------------------------
sig2 = sig[[KEY, YM, "RAG"]].copy()
sig2["TA_YM_NEXT"] = sig2[YM].apply(next_ym_int)
sig2 = sig2.rename(columns={"RAG": "RAG_NEXT"})

data = X.merge(
    sig2[[KEY, "TA_YM_NEXT", "RAG_NEXT"]],
    left_on=[KEY, "TA_YM"],
    right_on=[KEY, "TA_YM_NEXT"],
    how="left"
).drop(columns=["TA_YM_NEXT"])

data["y_next_red"] = (data["RAG_NEXT"] == "RED").astype(int)

# ------------------------
# 7) “정확히 다음 달 관측이 존재”하는 행만 남기기 (NA 안전 처리)
# ------------------------
def next_exists_flag(df: pd.DataFrame) -> pd.Series:
    ym = pd.to_numeric(df[YM], errors="coerce").astype("Int64")
    nxt = ym.shift(-1)

    def next_calc(v):
        if pd.isna(v):
            return np.nan
        v = int(v)
        y, m = v // 100, v % 100
        y2, m2 = (y + 1, 1) if m == 12 else (y, m + 1)
        return y2 * 100 + m2

    target_next = ym.apply(next_calc)
    # 비교 결과에 NA가 있을 수 있으므로 False로 채운 뒤 int로 변환
    exists_bool = (nxt == target_next).fillna(False)
    return exists_bool.astype(int)

exists_mask = s2.groupby(KEY, group_keys=False).apply(next_exists_flag).reset_index(level=0, drop=True)

# data는 s2를 기반으로 만들어졌기 때문에 동일한 행 순서/길이 전제
if len(exists_mask) == len(data):
    data = data.loc[exists_mask == 1].reset_index(drop=True)
else:
    # 길이가 다를 경우를 대비해 (KEY, YM) 기준으로 재계산
    tmp = s2[[KEY, YM]].copy()
    tmp["exists"] = exists_mask.values
    data = data.merge(tmp, on=[KEY, YM], how="left")
    data = data.loc[data["exists"] == 1].drop(columns=["exists"]).reset_index(drop=True)

# ------------------------
# 8) 저장 & 미리보기
# ------------------------
out_path = OUTD / "train_dataset.csv"
data.to_csv(out_path, index=False, encoding="utf-8-sig")

print(f"[OK] {out_path} rows={len(data):,}, cols={data.shape[1]}")
print(data[[KEY, YM, "y_next_red"]].head(10).to_string(index=False))
