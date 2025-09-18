"""
dataset2, dataset3를 각각
- (ENCODED_MCT, TA_YM) 기준 중복 제거(첫 행 유지)
- ENCODED_MCT, TA_YM(숫자 변환 기준) 오름차순 정렬
저장: C:\bigdata_contest\data\dataset2_sorted.csv, dataset3_sorted.csv
"""
import argparse
import pandas as pd, numpy as np
from pathlib import Path

BASE = Path(r"C:\bigdata_contest")
DATA = BASE / "data"
OUT  = BASE / "data"; OUT.mkdir(parents=True, exist_ok=True)

KEY, YM = "ENCODED_MCT", "TA_YM"
SV = -999999.9

def read_csv_any(p: Path) -> pd.DataFrame:
    for enc in ["utf-8","cp949","euc-kr","latin1"]:
        try: return pd.read_csv(p, encoding=enc, low_memory=False)
        except: pass
    raise RuntimeError(f"CSV read failed: {p}")

def process_one(inname: str, outname: str):
    df = read_csv_any(DATA/inname).replace(SV, np.nan)

    if KEY not in df.columns or YM not in df.columns:
        raise RuntimeError(f"필수 컬럼 누락: {KEY}/{YM}")

    # (ENCODED_MCT, TA_YM) 중복 제거
    before = len(df)
    df = df.loc[~pd.concat([df[KEY], df[YM]], axis=1).duplicated()].copy()
    removed = before - len(df)

    # TA_YM을 정렬용으로만 숫자 변환(파일에는 원본 그대로 저장)
    ym_int = pd.to_numeric(df[YM], errors="coerce")
    df["_YM_INT_SORTKEY"] = ym_int

    # ENCODED_MCT → _YM_INT_SORTKEY → TA_YM 순으로 정렬(숫자 NaN은 맨 뒤)
    df = df.sort_values([KEY, "_YM_INT_SORTKEY", YM]).drop(columns=["_YM_INT_SORTKEY"]).reset_index(drop=True)

    out = OUT/outname
    df.to_csv(out, index=False, encoding="utf-8-sig")

    # 콘솔 미리보기
    show_cols = [c for c in [KEY, YM, "RC_M1_SAA", "M1_SME_RY_SAA_RAT"] if c in df.columns]
    print(f"[{inname}] -> [{outname}] rows={len(df):,}, removed_dupes={removed}")
    if show_cols:
        print(df[show_cols].head(10).to_string(index=False))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["set2","set3","both"], default="both")
    args = ap.parse_args()

    if args.which in ["set2","both"]:
        process_one("big_data_set2_f.csv", "dataset2_sorted.csv")
    if args.which in ["set3","both"]:
        process_one("big_data_set3_f.csv", "dataset3_sorted.csv")