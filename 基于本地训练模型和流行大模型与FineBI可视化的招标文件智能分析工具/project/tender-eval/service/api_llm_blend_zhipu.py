from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel, Field
from pathlib import Path
import os, io, json, math
import pandas as pd
import joblib

# ------------------- 配置 -------------------
ART = Path("training/artifacts")
DATA = Path("data")
DATA.mkdir(parents=True, exist_ok=True)

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "zhipuai").lower()  # 默认 zhipuai
ZHIPUAI_API_KEY = os.getenv("ZHIPUAI_API_KEY", "")
ZHIPUAI_MODEL = os.getenv("ZHIPUAI_MODEL", "glm-4")
BLEND_ALPHA = float(os.getenv("BLEND_ALPHA", "0.6"))

# ------------------- LLM（ZhipuAI） -------------------
def llm_judge(project_row: dict) -> dict:
    """
    统一输出：
    {
      "llm_score": 0.0~1.0,
      "rationale": "一句话原因",
      "risks": ["...","..."],
      "opportunities": ["...","..."]
    }
    """
    title = (project_row.get("project_name") or "")[:200]
    budget = float(project_row.get("budget_cny") or 0)
    method = (project_row.get("method") or "")[:40]
    prov = (project_row.get("region_province") or "")[:20]
    desc = (project_row.get("desc_text") or "")[:1000]

    # 无 LLM/未配 Key：启发式兜底
    if LLM_PROVIDER != "zhipuai" or not ZHIPUAI_API_KEY:
        heur = 0.3
        if any(k in title for k in ["信息化","平台","数据","电信","网络","云","系统","安全","运维","智慧"]):
            heur += 0.3
        if any(k in method for k in ["公开招标","竞争性磋商"]):
            heur += 0.2
        if ("湖北" in prov) or ("宜昌" in title):
            heur += 0.1
        heur += min(0.2, math.log10(max(budget, 1))/10)
        return {
            "llm_score": max(0.0, min(1.0, heur)),
            "rationale": "无LLM，规则兜底评估。",
            "risks": ["非语义推理","对文本细节不敏感"],
            "opportunities": ["零依赖","成本低"]
        }

    # 调用智谱 SDK
    try:
        from zhipuai import ZhipuAI
        client = ZhipuAI(api_key=ZHIPUAI_API_KEY)
        system = (
            "你是招投标价值评估助手。请根据IT/信息化项目常识，从需求清晰度、预算与范围匹配、交付复杂度、竞争态势等维度做简要判断。\n"
            "只输出JSON，键：llm_score(0~1小数)、rationale(一句话原因)、risks(3条)、opportunities(3条)。"
        )
        user = f"""项目信息：
标题：{title}
预算（元）：{budget}
采购方式：{method}
省份：{prov}
概要：{desc}
请给出0~1打分（越高越值得投标），并按要求输出JSON。
"""
        resp = client.chat.completions.create(
            model=ZHIPUAI_MODEL,
            messages=[
                {"role":"system","content":system},
                {"role":"user","content":user}
            ],
            temperature=0.2
        )
        text = resp.choices[0].message.content.strip()
        # 解析 JSON（容错）
        try:
            obj = json.loads(text)
        except Exception:
            left, right = text.find("{"), text.rfind("}")
            obj = json.loads(text[left:right+1]) if left!=-1 and right!=-1 else {}
        llm_score = float(obj.get("llm_score", 0.5))
        llm_score = max(0.0, min(1.0, llm_score))
        return {
            "llm_score": llm_score,
            "rationale": obj.get("rationale", ""),
            "risks": obj.get("risks", []),
            "opportunities": obj.get("opportunities", []),
        }
    except Exception as e:
        return {
            "llm_score": 0.5,
            "rationale": f"LLM调用失败回退：{e}",
            "risks": ["无响应/鉴权失败/网络不可达"],
            "opportunities": ["检查 API Key/模型名/网络后可恢复"]
        }

# ------------------- ML 特征与加载 -------------------
def latest_model():
    pkl_list = sorted(ART.glob("lgbm_*.pkl"))
    if not pkl_list:
        raise FileNotFoundError("未找到模型，请先训练一次（training/train_lgbm_csv.py）")
    pkl = pkl_list[-1]
    feat = Path(str(pkl).replace(".pkl",".features.json"))
    return pkl, feat

def featurize_df(df: pd.DataFrame) -> pd.DataFrame:
    for c in ["method","region_province","category"]:
        if c not in df.columns: df[c] = ""
    df["budget_cny"] = pd.to_numeric(df.get("budget_cny", 0), errors="coerce")
    df["budget_log"] = (df["budget_cny"].fillna(0) + 1).map(lambda x: math.log(x))
    from pandas import to_datetime
    pub = to_datetime(df.get("publish_date"), errors="coerce")
    ddl = to_datetime(df.get("deadline_date"), errors="coerce")
    lead = (ddl - pub).dt.days
    df["lead_time"] = lead.fillna(0).clip(lower=0, upper=60)
    df["has_budget"] = df["budget_cny"].notna().astype(int)
    df["name_len"]  = df.get("project_name","").fillna("").map(len)
    df["desc_len"]  = df.get("desc_text","").fillna("").map(len)
    X = pd.get_dummies(df[["method","region_province","category",
                           "budget_log","has_budget","lead_time","name_len","desc_len"]], dummy_na=True)
    return X

def align_to_features(X: pd.DataFrame, feat_cols: list[str]) -> pd.DataFrame:
    for c in feat_cols:
        if c not in X.columns: X[c] = 0
    return X[feat_cols]

# ------------------- API -------------------
app = FastAPI(title="TenderEval Fusion API (ZhipuAI)", version="1.0")

class Item(BaseModel):
    project_name: str = Field(..., description="项目名称")
    budget_cny: float | None = 0
    method: str | None = ""
    region_province: str | None = ""
    category: str | None = ""
    desc_text: str | None = ""
    publish_date: str | None = None
    deadline_date: str | None = None
    notice_url: str | None = None

@app.get("/health")
def health():
    return {
        "ok": True,
        "llm_provider": LLM_PROVIDER,
        "zhipu_model": ZHIPUAI_MODEL if ZHIPUAI_API_KEY else None
    }

@app.post("/score_item_blend")
def score_item_blend(item: Item):
    pkl, feat = latest_model()
    clf = joblib.load(pkl)
    feat_cols = json.loads(Path(feat).read_text(encoding="utf-8"))["columns"]

    df = pd.DataFrame([item.model_dump()])
    X = featurize_df(df.copy())
    X = align_to_features(X, feat_cols)
    ml_score = float(clf.predict_proba(X)[:,1][0])

    llm = llm_judge(df.iloc[0].to_dict())
    llm_score = float(llm.get("llm_score", 0.5))

    final_score = BLEND_ALPHA*ml_score + (1-BLEND_ALPHA)*llm_score
    decision = "go" if final_score>=0.7 else ("hold" if final_score>=0.5 else "no")

    return {
        "ml_score": round(ml_score,4),
        "llm_score": round(llm_score,4),
        "final_score": round(final_score,4),
        "decision": decision,
        "rationale": llm.get("rationale",""),
        "risks": llm.get("risks",[]),
        "opportunities": llm.get("opportunities",[])
    }

@app.post("/score_batch_blend")
async def score_batch_blend(file: UploadFile = File(...)):
    if not file.filename.endswith((".csv",".parquet",".parq",".pq")):
        raise HTTPException(400, "仅支持 CSV/Parquet")
    content = await file.read()
    if file.filename.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(content))
    else:
        df = pd.read_parquet(io.BytesIO(content))

    # 必要列兜底
    for c in ["project_name","budget_cny","method","region_province","category","desc_text","publish_date","deadline_date","notice_url"]:
        if c not in df.columns: df[c] = ""

    # ML 批量
    pkl, feat = latest_model()
    clf = joblib.load(pkl)
    feat_cols = json.loads(Path(feat).read_text(encoding="utf-8"))["columns"]
    X = featurize_df(df.copy())
    X = align_to_features(X, feat_cols)
    ml_scores = clf.predict_proba(X)[:,1]

    # LLM：默认对 ML Top-K 做精评，其他样本用启发式（控制成本）
    K = min(50, len(df))
    order = ml_scores.argsort()[::-1]
    llm_scores = [None]*len(df)
    for rank, idx in enumerate(order):
        if rank < K:
            llm_scores[idx] = llm_judge(df.iloc[idx].to_dict()).get("llm_score", 0.5)
        else:
            llm_scores[idx] = llm_judge({"project_name": df.iloc[idx].get("project_name",""),
                                         "budget_cny": df.iloc[idx].get("budget_cny",0),
                                         "method": df.iloc[idx].get("method",""),
                                         "region_province": df.iloc[idx].get("region_province",""),
                                         "desc_text": df.iloc[idx].get("desc_text","")}).get("llm_score", 0.5)

    final_scores = BLEND_ALPHA*ml_scores + (1-BLEND_ALPHA)*pd.Series(llm_scores).astype(float).values
    decisions = pd.cut(final_scores, [-1, 0.5, 0.7, 1.01], labels=["no","hold","go"])

    out = df.copy()
    out["ml_score"] = ml_scores
    out["llm_score"] = llm_scores
    out["final_score"] = final_scores
    out["decision"] = decisions

    out_path = DATA / "scores_blend.csv"
    out.sort_values("final_score", ascending=False).to_csv(out_path, index=False, encoding="utf-8-sig")
    return {"saved": str(out_path), "rows": int(len(out)), "topK_llm": int(K)}
 