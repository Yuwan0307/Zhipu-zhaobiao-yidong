import pandas as pd, json, time
from pathlib import Path
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_fscore_support
import joblib

INP = Path("data/training_set.parquet")
CSV_INP = Path("data/training_set.csv")
ART = Path("training/artifacts"); ART.mkdir(parents=True, exist_ok=True)

def load_df():
    if INP.exists():
        return pd.read_parquet(INP)
    return pd.read_csv(CSV_INP)

def main():
    df = load_df()
    cat_cols = ["method","region_province","category"]
    num_cols = ["budget_log","has_budget","lead_time","name_len","desc_len"]
    X = pd.get_dummies(df[cat_cols + num_cols], dummy_na=True)
    y = df["y_target"].astype(int)

    # —— 样本/类别兜底 —— #
    if len(df) < 50:
        print(f"[WARN] 样本仅 {len(df)} 条，建议先扩充数据；将用较小容量模型。")
    if y.nunique() < 2:
        median_budget = df["budget_cny"].fillna(0).median()
        y = (df["budget_cny"].fillna(0) >= median_budget).astype(int)

    strat = y if y.nunique()==2 else None
    test_size = 0.25 if len(df) >= 20 else 0.5
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=42, stratify=strat)

    clf = LGBMClassifier(
        n_estimators=200, learning_rate=0.08, max_depth=-1,
        reg_lambda=1.0, subsample=0.9, colsample_bytree=0.9,
        min_data_in_leaf=5
    )
    clf.fit(Xtr, ytr)

    try:
        proba = clf.predict_proba(Xte)[:,1]
        auc = roc_auc_score(yte, proba) if y.nunique()==2 else float('nan')
        p, r, f1, _ = precision_recall_fscore_support(yte, (proba>0.5).astype(int), average="binary", zero_division=0)
    except Exception:
        auc, p, r, f1 = float('nan'), 0.0, 0.0, 0.0

    ts = time.strftime("%Y%m%d-%H%M%S")
    model_path = ART / f"lgbm_{ts}.pkl"
    feat_path  = ART / f"lgbm_{ts}.features.json"
    joblib.dump(clf, model_path)
    with open(feat_path, "w", encoding="utf-8") as f:
        json.dump({"columns": list(X.columns)}, f, ensure_ascii=False, indent=2)

    print("Saved:", model_path)
    print("Metrics:", {"AUC": (None if pd.isna(auc) else round(float(auc),3)), "F1": round(float(f1),3), "P": round(float(p),3), "R": round(float(r),3)})
    print("Features:", len(X.columns))

if __name__ == "__main__":
    main()
