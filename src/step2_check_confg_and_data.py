"""
signals_config.json을 읽어
- 파일 경로 확인
- 필수 컬럼 존재 여부
- 기간(202301~202412) 커버리지
- 핵심 컬럼 샘플/분포
을 콘솔에 출력합니다. (저장 X)
"""
import json, pandas as pd, numpy as np
from pathlib import Path

def read_csv_any(p: Path, encs):
    last = None
    for e in encs:
        try:
            return pd.read_csv(p, encoding=e, low_memory=False)
        except Exception as ex:
            last = ex
    raise RuntimeError(f"CSV read failed: {p} ({last})")

if __name__ == "__main__":
    CONFIG = json.load(open(r"C:\bigdata_contest\config\signals_config.json", "r", encoding="utf-8"))
    base = Path(CONFIG["data"]["base_dir"])
    set2 = base / CONFIG["data"]["set2_path"]
    set3 = base / CONFIG["data"]["set3_path"]
    encs = CONFIG["data"]["encoding_try"]
    sv = CONFIG["data"]["sentinel_missing"]

    KEY = CONFIG["keys"]["store_id"]; YM = CONFIG["keys"]["year_month"]
    cols = CONFIG["columns"]

    # --- load
    df2 = read_csv_any(set2, encs).replace(sv, np.nan)
    df3 = read_csv_any(set3, encs).replace(sv, np.nan)

    # --- basic checks
    def check_cols(df, need, name):
        miss = [c for c in need if c not in df.columns]
        print(f"[{name}] rows={len(df):,}, cols={df.shape[1]}  missing_cols={miss}")
    need2 = [KEY, YM, cols["rc_sales_class"], cols["industry_sales_rate"], cols["industry_pct12"],
             cols["rc_unique_cust_class"], cols["rc_tx_class"]]
    need3 = [KEY, YM, cols["new_ratio"], cols["reu_ratio"]]
    check_cols(df2, need2, "set2")
    check_cols(df3, need3, "set3")

    # --- period coverage
    def ym_minmax(df):
        y = pd.to_numeric(df[YM], errors="coerce")
        return int(y.min()), int(y.max())
    print("[기간] set2:", ym_minmax(df2), "set3:", ym_minmax(df3))
    print("[설정 기간]", CONFIG["period"]["start"], "~", CONFIG["period"]["end"])

    # --- sample previews
    show2 = [KEY, YM, cols["rc_sales_class"], cols["industry_sales_rate"], cols["industry_pct12"]]
    show3 = [KEY, YM, cols["new_ratio"], cols["reu_ratio"]]
    print("\n[set2 샘플]")
    print(df2[show2].head(10).to_string(index=False))
    print("\n[set3 샘플]")
    print(df3[show3].head(10).to_string(index=False))

    # --- key RC value distribution (for mapping sanity)
    print("\n[RC_M1_SAA 값 분포 상위]")
    print(df2[cols["rc_sales_class"]].value_counts(dropna=False).head(10).to_string())
