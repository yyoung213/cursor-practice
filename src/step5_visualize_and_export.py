# -*- coding: utf-8 -*-
"""
RAG/신호 결과를 시각화하고 요약 리포트를 저장합니다.
- 입력: outputs_rag/*.csv
- 출력: outputs_rag/plots/*.png, risk_summary.xlsx
"""
import json, argparse
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

CFG = json.load(open(r"C:\bigdata_contest\config\signals_config.json","r",encoding="utf-8"))
BASE = Path(CFG["data"]["base_dir"])
KEY, YM = CFG["keys"]["store_id"], CFG["keys"]["year_month"]

SIG_DIR = BASE/"outputs_signals"
RAG_DIR = BASE/"outputs_rag"; PLOT_DIR = RAG_DIR/"plots"; PLOT_DIR.mkdir(parents=True, exist_ok=True)

def load_or_die(name):
    p = RAG_DIR/name
    if not p.exists():
        raise FileNotFoundError(f"'{p}' not found. 먼저 step4_score_rag.py 실행하세요.")
    return pd.read_csv(p, low_memory=False)

def plot_monthly_counts(mcounts):
    x = mcounts["TA_YM"].astype(str)
    # 1) RAG stacked bar
    fig = plt.figure(figsize=(12,5))
    width = 0.6
    plt.bar(x, mcounts["GREEN"], label="GREEN")
    plt.bar(x, mcounts["AMBER"], bottom=mcounts["GREEN"], label="AMBER")
    plt.bar(x, mcounts["RED"], bottom=mcounts["GREEN"]+mcounts["AMBER"], label="RED")
    plt.xticks(rotation=45)
    plt.title("월별 등급 건수 (GREEN/AMBER/RED)")
    plt.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR/"monthly_rag_stacked.png", dpi=150)
    plt.close(fig)

    # 2) Signals line
    fig = plt.figure(figsize=(12,5))
    for s in ["S1","S2","S3","S4","S5","S6","S7","S8"]:
        if s in mcounts.columns:
            plt.plot(x, mcounts[s], marker="o", label=s)
    plt.xticks(rotation=45)
    plt.title("월별 신호 발생 건수 (S1~S8)")
    plt.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR/"monthly_signals_line.png", dpi=150)
    plt.close(fig)

def plot_store_timeline(rag_tbl, store_id, save_name="store_timeline.png"):
    d = rag_tbl[rag_tbl[KEY].astype(str)==str(store_id)].copy()
    if d.empty:
        print(f"[warn] {store_id} 데이터가 없습니다.")
        return
    d = d.sort_values(YM)
    x = d[YM].astype(str)
    fig = plt.figure(figsize=(12,5))
    # 점수 라인
    plt.plot(x, d["score"], marker="o", label="score")
    # RED/AMBER 구간 강조 (간단히 점으로)
    red_x = x[d["RAG"]=="RED"]; red_y = d.loc[d["RAG"]=="RED","score"]
    amb_x = x[d["RAG"]=="AMBER"]; amb_y = d.loc[d["RAG"]=="AMBER","score"]
    plt.scatter(red_x, red_y, marker="s", label="RED")
    plt.scatter(amb_x, amb_y, marker="^", label="AMBER")

    plt.xticks(rotation=45)
    plt.title(f"{store_id} — 월별 점수/등급")
    plt.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR/save_name, dpi=150)
    plt.close(fig)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="", help="특정 가맹점 타임라인 플롯(예: 000F03E44A)")
    ap.add_argument("--topk_only", action="store_true", help="Top-K 점포만 엑셀에 포함")
    args = ap.parse_args()

    rag_tbl = load_or_die("rag_by_store_month.csv")
    topk = load_or_die("topk_recent.csv")
    mcounts = load_or_die("monthly_counts.csv")

    # 플롯들
    plot_monthly_counts(mcounts)
    if args.store:
        save_name = f"timeline_{args.store}.png"
        plot_store_timeline(rag_tbl, args.store, save_name)

    # 엑셀 요약
    xlsx = RAG_DIR/"risk_summary.xlsx"
    with pd.ExcelWriter(xlsx, engine="xlsxwriter") as xw:
        rag_tbl.to_excel(xw, sheet_name="rag_by_store_month", index=False)
        topk.to_excel(xw, sheet_name="topk_recent", index=False)
        mcounts.to_excel(xw, sheet_name="monthly_counts", index=False)
    print(f"[OK] {xlsx}")
    print(f"[OK] plots saved: {PLOT_DIR}")
