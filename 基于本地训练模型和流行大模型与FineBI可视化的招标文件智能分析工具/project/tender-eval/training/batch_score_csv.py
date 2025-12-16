import pandas as pd, json, joblib
from pathlib import Path
import math

SRC = Path("data/training_set.parquet")
ART = Path("training/artifacts")
OUT = Path("data/scores.csv")

def latest_model():
    pkl = sorted(ART.glob("lgbm_*.pkl"))[-1]
    feat = Path(str(pkl).replace(".pkl", ".features.json"))
    return pkl, feat

def load_features(df):
    # 与训练一致
    cat_cols = ["method","region_province","category"]
    num_cols = ["budget_log","has_budget","lead_time","name_len","desc_len"]
    X = pd.get_dummies(df[cat_cols + num_cols], dummy_na=True)
    return X

def main():
    df = pd.read_parquet(SRC)
    X = load_features(df)

    model_path, feat_path = latest_model()
    clf = joblib.load(model_path)
    with open(feat_path, "r", encoding="utf-8") as f:
        feat_cols = json.load(f)["columns"]

    # 缺的列补 0，多余的丢弃
    for c in feat_cols:
        if c not in X.columns:
            X[c] = 0
    X = X[feat_cols]

    proba = clf.predict_proba(X)[:,1]
    df_out = df.copy()
    df_out["base_score"] = proba
    df_out["decision"] = pd.cut(df_out["base_score"], bins=[-1,0.5,0.7,1.01], labels=["no","hold","go"])
    cols = ["base_score","decision","project_name","buyer_name","budget_cny","publish_date","method","region_province","notice_url","notice_id_hash"]
    df_out[cols].sort_values("base_score", ascending=False).to_csv(OUT, index=False, encoding="utf-8-sig")
    print("已输出打分清单：", OUT)

if __name__ == "__main__":
    main()
