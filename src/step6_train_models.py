# -*- coding: utf-8 -*-
"""
9개 분류모델 비교 학습:
1) Linear Classifier (SGDClassifier hinge = 선형 SVM)
2) Logistic Regression
3) Naive Bayes (Gaussian)
4) KNN
5) SVM (RBF)
6) Decision Tree
7) Random Forest
8) XGBoost
9) LightGBM

- 시간기반 검증: 월(YYYYMM) 단위 롤링 홀드아웃
- 평가: ROC-AUC, PR-AUC, F1, Recall@Top5%
- 출력:
  outputs_ml\model_leaderboard.csv
  outputs_ml\predictions_<model>.csv
  outputs_ml\models\<model>.pkl
"""
import warnings, joblib
warnings.filterwarnings("ignore")

import pandas as pd, numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_recall_fscore_support
from sklearn.metrics import precision_recall_curve
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None
try:
    from lightgbm import LGBMClassifier
except Exception:
    LGBMClassifier = None

BASE = Path(r"C:\bigdata_contest")
INP  = BASE/"outputs_ml/train_dataset.csv"
OUTD = BASE/"outputs_ml"; (OUTD/"models").mkdir(parents=True, exist_ok=True)

KEY, YM = "ENCODED_MCT", "TA_YM"

df = pd.read_csv(INP, low_memory=False)
y = df["y_next_red"].astype(int)
meta = df[[KEY, YM]].copy()

# 피처 컬럼: 메타/라벨 제외한 모든 수치
drop_cols = {KEY, YM, "RAG_NEXT", "y_next_red"}
feat_cols = [c for c in df.columns if c not in drop_cols]
X = df[feat_cols].copy()

# 수치형 전처리: 결측 대치 + 표준화 (트리/부스팅은 스케일 영향 적지만 통일)
num_pre = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
pre = ColumnTransformer([("num", num_pre, feat_cols)])

# 시간기반 검증 분할: 월 정렬 후 후행 홀드아웃 4회
ym_sorted = np.sort(df[YM].unique())
folds = []
if len(ym_sorted) < 8:
    # 데이터가 적으면 단일 홀드아웃(최근 4개월)
    split_ym = ym_sorted[-4:] if len(ym_sorted)>=4 else ym_sorted[-1:]
    tr_mask = ~df[YM].isin(split_ym)
    te_mask = df[YM].isin(split_ym)
    folds.append((tr_mask, te_mask))
else:
    # 롤링 방식: 마지막 8개월 구간에서 4번 평가
    for i in range(4,0,-1):
        test_months = ym_sorted[-i]  # 뒤에서 i번째 한 달을 테스트
        te_mask = (df[YM]==test_months)
        tr_mask = (df[YM] < test_months)
        folds.append((tr_mask, te_mask))

def recall_at_topk(y_true, y_score, k_frac=0.05):
    n = len(y_true); k = max(1, int(n * k_frac))
    idx = np.argsort(-y_score)[:k]
    return (y_true[idx].sum() / max(1, y_true.sum()))

def calc_metrics(y_true, y_score, y_pred):
    m = {}
    m["roc_auc"] = roc_auc_score(y_true, y_score) if len(np.unique(y_true))>1 else np.nan
    m["pr_auc"]  = average_precision_score(y_true, y_score) if y_true.sum()>0 else np.nan
    m["f1"]      = f1_score(y_true, y_pred) if len(np.unique(y_true))>1 else np.nan
    m["recall@5%"] = recall_at_topk(y_true.values, y_score)
    return m

models = []

# 1 Linear (SGD hinge)
models.append(("Linear_SGD_hinge",
    Pipeline([("pre", pre),
              ("clf", SGDClassifier(loss="hinge", class_weight="balanced", random_state=42, max_iter=2000))])))

# 2 Logistic
models.append(("Logistic",
    Pipeline([("pre", pre),
              ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", solver="saga", n_jobs=-1, random_state=42))])))

# 3 Naive Bayes (Gaussian)
models.append(("GaussianNB",
    Pipeline([("pre", ColumnTransformer([("num", SimpleImputer(strategy="median"), feat_cols)])),
              ("clf", GaussianNB())])))

# 4 KNN
models.append(("KNN",
    Pipeline([("pre", pre),
              ("clf", KNeighborsClassifier(n_neighbors=15))])))

# 5 SVM (RBF)
models.append(("SVM_RBF",
    Pipeline([("pre", pre),
              ("clf", SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=42))])))

# 6 Decision Tree
models.append(("DecisionTree",
    Pipeline([("pre", ColumnTransformer([("num", SimpleImputer(strategy="median"), feat_cols)])),
              ("clf", DecisionTreeClassifier(random_state=42, class_weight="balanced", min_samples_leaf=50))])))

# 7 Random Forest
models.append(("RandomForest",
    Pipeline([("pre", ColumnTransformer([("num", SimpleImputer(strategy="median"), feat_cols)])),
              ("clf", RandomForestClassifier(
                  n_estimators=300, random_state=42, class_weight="balanced_subsample",
                  max_depth=None, min_samples_leaf=50, n_jobs=-1))])))

# 8 XGBoost
if XGBClassifier is not None:
    # scale_pos_weight = neg/pos
    pos = y.sum(); neg = len(y) - pos
    spw = (neg / max(1, pos)) if pos>0 else 1.0
    models.append(("XGB",
        Pipeline([("pre", ColumnTransformer([("num", SimpleImputer(strategy="median"), feat_cols)])),
                  ("clf", XGBClassifier(
                      n_estimators=500, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                      reg_lambda=1.0, objective="binary:logistic", eval_metric="aucpr",
                      tree_method="hist", random_state=42, n_jobs=-1, scale_pos_weight=spw))])))
# 9 LightGBM
if LGBMClassifier is not None:
    pos = y.sum(); neg = len(y) - pos
    scale_pos_weight = (neg / max(1, pos)) if pos>0 else 1.0
    models.append(("LGBM",
        Pipeline([("pre", ColumnTransformer([("num", SimpleImputer(strategy="median"), feat_cols)])),
                  ("clf", LGBMClassifier(
                      n_estimators=600, num_leaves=64, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                      reg_lambda=1.0, random_state=42, n_jobs=-1, class_weight=None,
                      objective="binary", scale_pos_weight=scale_pos_weight))])))

leader_rows = []
for name, pipe in models:
    print(f"\n=== {name} ===")
    y_scores_all = np.zeros(len(y)); y_preds_all = np.zeros(len(y))
    for fi, (tr_mask, te_mask) in enumerate(folds, 1):
        X_tr, y_tr = X[tr_mask], y[tr_mask]
        X_te, y_te = X[te_mask], y[te_mask]
        # 적합
        pipe.fit(X_tr, y_tr)
        # 확률/점수
        if hasattr(pipe.named_steps.get("clf"), "predict_proba"):
            y_score = pipe.predict_proba(X_te)[:,1]
        else:
            # decision_function 대체
            if hasattr(pipe.named_steps.get("clf"), "decision_function"):
                s = pipe.decision_function(X_te)
                # min-max 정규화로 0~1 점수화
                y_score = (s - s.min()) / (s.max() - s.min() + 1e-9)
            else:
                # 없는 모델은 예측값 자체를 점수처럼
                y_score = pipe.predict(X_te).astype(float)
        y_pred = (y_score >= 0.5).astype(int)

        # 저장
        y_scores_all[te_mask.values] = y_score
        y_preds_all[te_mask.values]  = y_pred

    # 메트릭 계산(전체 기간)
    metrics = calc_metrics(y, y_scores_all, y_preds_all)
    print(metrics)

    # 리더보드 행
    row = {"model": name, **metrics}
    leader_rows.append(row)

    # 예측 저장
    pred = pd.DataFrame({
        KEY: meta[KEY], YM: meta[YM],
        "y_true": y, "y_score": y_scores_all, "y_pred": y_preds_all.astype(int)
    })
    pred_path = OUTD/f"predictions_{name}.csv"
    pred.to_csv(pred_path, index=False, encoding="utf-8-sig")

    # 모델 저장(최근 전체 데이터로 재학습 후 저장)
    pipe.fit(X, y)
    joblib.dump(pipe, OUTD/"models"/f"{name}.pkl")

# 리더보드 저장
leader = pd.DataFrame(leader_rows).sort_values(["pr_auc","recall@5%","roc_auc","f1"], ascending=False)
leader.to_csv(OUTD/"model_leaderboard.csv", index=False, encoding="utf-8-sig")
print("\n[OK] model_leaderboard.csv")
print(leader.to_string(index=False))
