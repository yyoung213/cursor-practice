# -*- coding: utf-8 -*-
"""
signals_config.json 생성/갱신 스크립트
- 파일이 없으면 생성, 있으면 덮어씀
- 저장 후 주요 항목 콘솔 프린트
"""
import json
from pathlib import Path

CONFIG_DIR = Path(r"C:\bigdata_contest\config")
CONFIG_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_PATH = CONFIG_DIR / "signals_config.json"


CONFIG = {
    "data": {
        "base_dir": r"C:\bigdata_contest",
        "set2_path": r"data\dataset2_sorted.csv",
        "set3_path": r"data\dataset3_sorted.csv",
        "encoding_try": ["utf-8", "cp949", "euc-kr", "latin1"],
        "sentinel_missing": -999999.9
    },
    "keys": {"store_id": "ENCODED_MCT", "year_month": "TA_YM"},
    "period": {"start": 202301, "end": 202412},
    "ordinal_map": {
        "RC_map_1to6": {
            "1_10%이하":1, "2_10-25%":2, "3_25-50%":3,
            "4_50-75%":4, "5_75-90%":5, "6_90%초과(하위 10% 이하)":6
        }
    },
    "columns": {
        "rc_sales_class":"RC_M1_SAA",
        "industry_sales_rate":"M1_SME_RY_SAA_RAT",
        "industry_pct12":"M12_SME_RY_SAA_PCE_RT",
        "rc_unique_cust_class":"RC_M1_UE_CUS_CN",
        "rc_tx_class":"RC_M1_TO_UE_CT",
        "new_ratio":"MCT_UE_CLN_NEW_RAT",
        "reu_ratio":"MCT_UE_CLN_REU_RAT"
    },
    "weights": {"tier1":2, "tier2":1},
    "thresholds": {"red_min":4, "amber_min":2},
    "signals": {
        "S1_triple_deterioration": {"use":True, "dataset":"set2","tier":1,"col":"@rc_sales_class","min_steps":3},
        "S2_ewma_alarm": {"use":True,"dataset":"set2","tier":1,"col":"@rc_sales_class","lambda":0.2,"W":6,"L":3.0},
        "S3_yoy_drop_ppt": {"use":True,"dataset":"set2","tier":1,"col":"@industry_sales_rate","yoy_drop_ppt":-15},
        "S4_industry_pct_low2": {"use":True,"dataset":"set2","tier":1,"col":"@industry_pct12","threshold":80,"streak":2},

        "S5_unique_cust_drop2": {"use":True,"dataset":"set2","tier":2,"col":"@rc_unique_cust_class","steps":2},
        "S6_tx_drop2": {"use":True,"dataset":"set2","tier":2,"col":"@rc_tx_class","steps":2},
        "S7_new_ratio_cooldown": {"use":True,"dataset":"set3","tier":2,"col":"@new_ratio","two_month_drop_ppt":-8},
        "S8_reu_ratio_erosion": {"use":True,"dataset":"set3","tier":2,"col":"@reu_ratio","two_month_drop_ppt":-8}
    },
    "scoring": {"group_overlap_rule":"none","topk_recent_months":3,"topk_fraction":0.05},
    "options": {"no_ymdt":True,"sort_by_numeric_ta_ym":True,"print_preview_rows":10}
}

if __name__ == "__main__":
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(CONFIG, f, ensure_ascii=False, indent=2)
    print(f"[저장] {CONFIG_PATH}")
    print(f"- set2: {CONFIG['data']['set2_path']}")
    print(f"- set3: {CONFIG['data']['set3_path']}")
    print(f"- period: {CONFIG['period']['start']} ~ {CONFIG['period']['end']}")
    print(f"- weights(tier1/tier2): {CONFIG['weights']['tier1']}/{CONFIG['weights']['tier2']}")
    print(f"- thresholds(RED/AMBER): {CONFIG['thresholds']['red_min']}/{CONFIG['thresholds']['amber_min']}")
    print(f"- signals 사용 개수:", sum(1 for k,v in CONFIG["signals"].items() if v.get("use")))