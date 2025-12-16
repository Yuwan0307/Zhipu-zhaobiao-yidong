from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel, Field
from pathlib import Path
import pandas as pd, json, joblib, math, io

ART = Path("training/artifacts")
DATA = Path("data")
DATA.mkdir(exist_ok=True, parents=True)

app = FastAPI(title="TenderEval API", version="1.0")

def latest_model():
    pkl = sorted(ART.glob("lgbm_*.pkl"))
    if not pkl:
        raise FileNotFoundError("未找到模型，请先训练一次。")
    pkl = pkl[-1]
    feat = Path(str(pkl).replace(".pkl",".features.json"))
    return pkl, feat

def featurize_df(df):
    # 与训练保持一致
    for c in ["method","region_province","category"]:
        if c not in df.columns: df[c] = ""
    for c in ["budget_log","has_budget","lead_time","name_len","desc_len"]:
        if c not in df.columns:
            # on-the-fly 计算
            df["budget_cny"] = pd.to_numeric(df.get("budget_cny", 0), errors="coerce")
            df["budget_log"] = (df["budget_cny"].fillna(0) + 1).map(lambda x: math.log(x))
            df["has_budget"] = df["budget_cny"].notna().astype(int)
            df["lead_time"] = (pd.to_datetime(df.get("deadline_date"), errors="coerce")
                               - pd.to_datetime(df.get("publish_date"), errors="coerce")).dt.days
            df["lead_time"] = df["lead_time"].fillna(0).clip(lower=0, upper=60)
            df["name_len"] = df.get("project_name","").fillna("").map(len)
            df["desc_len"] = df.get("desc_text","").fillna("").map(len)
            break
    X = pd.get_dummies(df[["method","region_province","category",
                           "budget_log","has_budget","lead_time","name_len","desc_len"]], dummy_na=True)
    return X

def align_to_features(X, feat_cols):
    for c in feat_cols:
        if c not in X.columns:
            X[c] = 0
    return X[feat_cols]

class Item(BaseModel):
    project_name: str = Field(..., description="项目名称")
    budget_cny: float | None = 0
    method: str | None = ""
    region_province: str | None = ""
    category: str | None = ""
    desc_text: str | None = ""
    publish_date: str | None = None
    deadline_date: str | None = None

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/score_item")
def score_item(item: Item):
    model_path, feat_path = latest_model()
    clf = joblib.load(model_path)
    feat_cols = json.loads(Path(feat_path).read_text(encoding="utf-8"))["columns"]
    df = pd.DataFrame([item.model_dump()])
    X = featurize_df(df)
    X = align_to_features(X, feat_cols)
    proba = float(clf.predict_proba(X)[:,1][0])
    decision = "go" if proba>=0.7 else ("hold" if proba>=0.5 else "no")
    return {"base_score": round(proba,4), "decision": decision}

@app.post("/score_batch")
async def score_batch(file: UploadFile = File(...)):
    if not file.filename.endswith((".csv",".parquet",".parq",".pq")):
        raise HTTPException(400, "仅支持 CSV/Parquet 上传")
    if file.filename.endswith(".csv"):
        content = await file.read()
        df = pd.read_csv(io.BytesIO(content))
    else:
        content = await file.read()
        df = pd.read_parquet(io.BytesIO(content))

    # 简单数据校验（必须有 project_name/ budget_cny/ method 至少这三项）
    miss = [c for c in ["project_name","budget_cny","method"] if c not in df.columns]
    if miss:
        raise HTTPException(400, f"缺少必要列: {miss}")

    model_path, feat_path = latest_model()
    clf = joblib.load(model_path)
    feat_cols = json.loads(Path(feat_path).read_text(encoding="utf-8"))["columns"]

    X = featurize_df(df.copy())
    X = align_to_features(X, feat_cols)
    proba = clf.predict_proba(X)[:,1]
    df["base_score"] = proba
    df["decision"] = pd.cut(df["base_score"], [-1,0.5,0.7,1.01], labels=["no","hold","go"])
    out = df[["base_score","decision","project_name","budget_cny","method","region_province","notice_url"]].copy()
    # 返回前 100 行预览，完整结果另存文件
    out_path = DATA / "scores_api.csv"
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    return {"preview": out.sort_values("base_score", ascending=False).head(100).to_dict(orient="records"),
            "saved": str(out_path)}

@app.get("/scores_latest")
def scores_latest():
    p = DATA / "scores.csv"
    if not p.exists():
        raise HTTPException(404, "尚未生成 scores.csv，请先跑批或调用 /score_batch")
    return {"path": str(p), "rows": int(sum(1 for _ in open(p, "r", encoding="utf-8-sig"))-1)}
