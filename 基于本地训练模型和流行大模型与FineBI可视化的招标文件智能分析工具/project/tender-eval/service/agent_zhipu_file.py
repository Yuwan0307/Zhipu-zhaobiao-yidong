from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
from pydantic import BaseModel
from pathlib import Path
import os, io, re, json, math, typing as T
import pandas as pd
import joblib
from dotenv import load_dotenv
load_dotenv()

from typing import Dict, Any

# ======== 中文化结果映射（新增/保留） ========
def _decision_zh(dec: str | None) -> str | None:
    if dec is None:
        return None
    if dec.lower() in ("go", "pass", "accept", "yes"):
        return "通过"
    if dec.lower() in ("hold", "pending", "neutral"):
        return "观望"
    if dec.lower() in ("drop", "no", "reject", "deny"):
        return "放弃"
    return dec

def translate_keys(result: Dict[str, Any]) -> Dict[str, Any]:
    ext = result.get("extracted", {}) or {}
    return {
        "机器学习评分": result.get("ml_score"),
        "大模型评分": result.get("llm_score"),
        "综合评分": result.get("final_score"),
        "决策建议": _decision_zh(result.get("decision")),
        "提取信息": {
            "项目名称": ext.get("project_name"),
            "所属省份": ext.get("region_province"),
            "项目类别": ext.get("category"),
            "项目描述": ext.get("desc_text"),
            "公告链接": ext.get("notice_url"),
            "招标方式": ext.get("method"),
            "公告日期": ext.get("publish_date"),
            "截止日期": ext.get("deadline_date"),
            "预算金额(元)": ext.get("budget_cny"),
        },
        "综合评估": result.get("rationale"),
        "主要风险": result.get("risks", []),
        "潜在机会": result.get("opportunities", []),
    }

# ========================= 全局配置 =========================
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "zhipuai").lower()
ZHIPUAI_API_KEY = os.getenv("ZHIPUAI_API_KEY", "")
ZHIPUAI_MODEL = os.getenv("ZHIPUAI_MODEL", "glm-4-flash")
BLEND_ALPHA = float(os.getenv("BLEND_ALPHA", "0.6"))   # 融合权重：越大越偏向ML分

ART = Path("training/artifacts")  # 模型工件目录：lgbm_*.pkl + .features.json
DATA = Path("data"); DATA.mkdir(parents=True, exist_ok=True)

# 文档分组（中文）
tags_metadata = [
    {"name": "健康检查", "description": "用于检测 API 服务是否正常运行，并查看模型工件列表"},
    {"name": "分析功能", "description": "提供文本、文件、网页三种方式的招标信息智能分析与评分"},
    {"name": "调试工具", "description": "用于排查模型文件/环境变量等问题的辅助端点"}
]

# FastAPI 应用（中文标题 & 描述；Swagger UI 参数使用中文）
app = FastAPI(
    title="招标智能评审助手（本地模型 + 智谱AI）",
    description=(
        "本服务将本地 LightGBM 模型与智谱AI（GLM）结合，对新到的招标文本/文件/网页进行综合评审打分。\n\n"
        "输出包含：ML分、LLM分、融合分（final_score）、决策（go/hold/no）、理由、风险、机会以及自动抽取的关键字段。"
    ),
    version="1.0.0",
    openapi_tags=tags_metadata,
    swagger_ui_parameters={
        "lang": "zh-CN",
        "defaultModelsExpandDepth": -1,
        "displayRequestDuration": True,
    },
    redoc_url="/redoc"
)

# ========================= 文本解析工具 =========================
def read_txt(b: bytes) -> str:
    # 多编码容错
    try:
        import chardet
        enc = chardet.detect(b).get("encoding") or "utf-8"
    except Exception:
        enc = "utf-8"
    try:
        return b.decode(enc, errors="ignore")
    except Exception:
        return b.decode("utf-8", errors="ignore")

def read_pdf(b: bytes) -> str:
    from pdfminer.high_level import extract_text
    with io.BytesIO(b) as fb:
        try:
            text = extract_text(fb) or ""
        except Exception:
            text = ""
    return text

def read_docx(b: bytes) -> str:
    import docx, tempfile
    with tempfile.NamedTemporaryFile(suffix=".docx", delete=True) as tmp:
        tmp.write(b); tmp.flush()
        doc = docx.Document(tmp.name)
        return "\n".join(p.text for p in doc.paragraphs)

def read_html(b: bytes) -> str:
    from bs4 import BeautifulSoup
    from readability import Document
    raw = read_txt(b)
    try:
        # 借助 readability 提取正文
        doc = Document(raw)
        summary_html = doc.summary(html_partial=True)
        soup = BeautifulSoup(summary_html, "lxml")
        for s in soup(["script", "style"]): s.extract()
        return soup.get_text("\n")
    except Exception:
        soup = BeautifulSoup(raw, "lxml")
        for s in soup(["script","style"]): s.extract()
        return soup.get_text("\n")

def fetch_url(url: str) -> str:
    import requests
    r = requests.get(url, timeout=20, proxies={"http": None, "https": None})
    r.raise_for_status()
    ct = r.headers.get("content-type","").lower()
    if "pdf" in ct:
        return read_pdf(r.content)
    if "msword" in ct or "officedocument.wordprocessingml" in ct:
        return read_docx(r.content)
    return read_html(r.content)

def clip(txt: str, n=4000) -> str:
    if not txt: return ""
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    return txt[:n]

# ========================= 字段轻抽取（启发式） =========================
def light_extract(text: str) -> dict:
    d = {}
    # 预算/最高限价
    m = re.search(r"(预算|最高限价)[：:\s]*([0-9]+(?:\.[0-9]+)?)\s*(亿|万元|万|元)", text)
    if m:
        val = float(m.group(2)); unit = m.group(3)
        if "亿" in unit: d["budget_cny"] = val * 1e8
        elif "万" in unit: d["budget_cny"] = val * 1e4
        else: d["budget_cny"] = val
    # 采购方式
    mm = re.search(r"(公开招标|竞争性磋商|竞争性谈判|询价|单一来源)", text)
    if mm: d["method"] = mm.group(1)
    # 省份（示例优先湖北/宜昌）
    if re.search(r"湖北|宜昌", text): d["region_province"] = "湖北"
    # 类别（信息化相关关键词）
    if re.search(r"信息化|平台|大数据|网络|云|系统|软件|安全|运维", text):
        d["category"] = "信息化"
    # 日期（首次出现的日期当作发布日期）
    dm = re.search(r"(20\d{2}[年/-]\d{1,2}[月/-]\d{1,2})", text)
    if dm:
        d["publish_date"] = dm.group(1).replace("年","-").replace("月","-").replace("日","")
    return d

# ========================= ML：加载与特征 =========================
def latest_model():
    pkl_list = sorted(ART.glob("lgbm_*.pkl"))
    if not pkl_list:
        raise FileNotFoundError("未找到模型，请先训练一次（training/train_lgbm_csv.py）")
    pkl = pkl_list[-1]
    feat = Path(str(pkl).replace(".pkl",".features.json"))
    if not feat.exists():
        raise FileNotFoundError("缺少 features.json，请重新训练以生成。")
    return pkl, feat

def featurize_df(df: pd.DataFrame) -> pd.DataFrame:
    for c in ["method","region_province","category"]:
        if c not in df.columns: df[c] = ""
    df["budget_cny"] = pd.to_numeric(df.get("budget_cny", 0), errors="coerce")
    df["budget_log"] = (df["budget_cny"].fillna(0) + 1).map(lambda x: math.log(x))
    pub = pd.to_datetime(df.get("publish_date"), errors="coerce")
    ddl = pd.to_datetime(df.get("deadline_date"), errors="coerce")
    lead = (ddl - pub).dt.days if ddl is not None else 0
    df["lead_time"] = (lead if hasattr(lead, "fillna") else 0)
    if "lead_time" in df.columns:
        df["lead_time"] = df["lead_time"].fillna(0)
    df["has_budget"] = df["budget_cny"].notna().astype(int)
    df["name_len"] = df.get("project_name","").fillna("").map(len)
    df["desc_len"] = df.get("desc_text","").fillna("").map(len)
    X = pd.get_dummies(df[["method","region_province","category",
                           "budget_log","has_budget","lead_time","name_len","desc_len"]], dummy_na=True)
    return X

def align_to_features(X: pd.DataFrame, feat_cols: T.List[str]) -> pd.DataFrame:
    for c in feat_cols:
        if c not in X.columns: X[c] = 0
    return X[feat_cols]

def ml_score_one(row: dict) -> float:
    pkl, feat = latest_model()
    clf = joblib.load(pkl)
    feat_cols = json.loads(Path(feat).read_text(encoding="utf-8"))["columns"]
    df = pd.DataFrame([row])
    X = align_to_features(featurize_df(df), feat_cols)
    return float(clf.predict_proba(X)[:,1][0])

# ========================= 智谱 LLM 评审 =========================
AGENT_RUBRIC = (
    "你是政府/国企信息化类招标评审专家。请基于常识与经验，从以下维度简要评估项目的投标价值：\n"
    "1) 需求清晰度与落地性；2) 预算与范围匹配度；3) 交付复杂度与风险；4) 竞争程度（方式/范围暗示）；"
    "5) 区域与行业契合度（湖北/宜昌/电信/信息化）。\n"
    "只输出严格 JSON（不要额外文本），键：\n"
    "{\n"
    "  \"llm_score\": 0~1的小数（越高越值得投标）, \n"
    "  \"rationale\": \"一句话理由\", \n"
    "  \"risks\": [\"三条风险\"], \n"
    "  \"opportunities\": [\"三条机会\"] \n"
    "}\n"
    "注意：若文本信息不足，请保守给分并明确不确定性来源。"
)

def zhipu_judge(row: dict) -> dict:
    title = (row.get("project_name") or "")[:200]
    budget = float(row.get("budget_cny") or 0)
    method = (row.get("method") or "")[:40]
    prov = (row.get("region_province") or "")[:20]
    desc = clip(row.get("desc_text") or "", 1200)

    # 无LLM：规则兜底
    if LLM_PROVIDER != "zhipuai" or not ZHIPUAI_API_KEY:
        heur = 0.3
        if any(k in title for k in ["信息化","平台","数据","电信","网络","云","系统","安全","运维"]): heur += 0.3
        if any(k in method for k in ["公开招标","竞争性磋商"]): heur += 0.2
        if ("湖北" in prov) or ("宜昌" in title): heur += 0.1
        heur += min(0.2, math.log10(max(budget, 1))/10)
        return {
            "llm_score": max(0.0, min(1.0, heur)),
            "rationale": "规则兜底：关键词/方式/区域/预算启发式。",
            "risks": ["非语义推理","文本细节不敏感","可能过于保守或乐观"],
            "opportunities": ["零依赖","低成本","快速响应"]
        }

    try:
        from zhipuai import ZhipuAI
        client = ZhipuAI(api_key=ZHIPUAI_API_KEY)
        user_msg = (
            f"项目信息：\n标题：{title}\n预算（元）：{budget}\n方式：{method}\n省份：{prov}\n"
            f"正文摘要：{desc}\n请按评分规则给出JSON。"
        )
        resp = client.chat.completions.create(
            model=ZHIPUAI_MODEL,
            messages=[{"role":"system","content":AGENT_RUBRIC},
                      {"role":"user","content":user_msg}],
            temperature=0.2
        )
        text = resp.choices[0].message.content.strip()
        try:
            obj = json.loads(text)
        except Exception:
            left, right = text.find("{"), text.rfind("}")
            obj = json.loads(text[left:right+1]) if left!=-1 and right!=-1 else {}
        llm_score = float(obj.get("llm_score", 0.5))
        llm_score = max(0.0, min(1.0, llm_score))
        return {
            "llm_score": llm_score,
            "rationale": obj.get("rationale",""),
            "risks": obj.get("risks", []),
            "opportunities": obj.get("opportunities", [])
        }
    except Exception as e:
        return {
            "llm_score": 0.5,
            "rationale": f"LLM失败回退：{e}",
            "risks": ["无响应/鉴权失败/网络不可达"],
            "opportunities": ["检查 Key/模型名/网络后可恢复"]
        }

# ========================= 融合与决策 =========================
def fuse_scores(ml_score: float, llm_score: float) -> T.Tuple[float, str]:
    final_score = BLEND_ALPHA*ml_score + (1-BLEND_ALPHA)*llm_score
    decision = "go" if final_score>=0.7 else ("hold" if final_score>=0.5 else "no")
    return round(final_score,4), decision

# ========================= 数据模型 =========================
class TextIn(BaseModel):
    project_name: str
    text: str
    region_province: str | None = "湖北"
    category: str | None = "信息化"
    notice_url: str | None = None

# ========================= API 端点 =========================
@app.get("/health", tags=["健康检查"])
def health():
    arts = sorted([p.name for p in ART.glob("*")])
    return {
        "ok": True,
        "llm_provider": LLM_PROVIDER,
        "zhipu_model": ZHIPUAI_MODEL if ZHIPUAI_API_KEY else None,
        "artifacts_tail": arts[-5:]
    }

@app.get("/debug_artifacts", tags=["调试工具"])
def debug_artifacts():
    files = [p.name for p in ART.glob("*")]
    return {
        "artifacts_dir": str(ART.resolve()),
        "files": files,
        "has_pkl": any(f.endswith(".pkl") for f in files),
        "has_features": any(f.endswith(".features.json") for f in files),
        "LLM_PROVIDER": os.getenv("LLM_PROVIDER"),
        "ZHIPUAI_MODEL": os.getenv("ZHIPUAI_MODEL")
    }

@app.post("/analyze_text", tags=["分析功能"])
def analyze_text(body: TextIn):
    """
    输入一段完整文本（例如从公告复制的正文），返回【中文字段】的 ML+LLM 融合评分与分析结论。
    """
    # 轻抽取
    fields = {
        "project_name": body.project_name,
        "region_province": body.region_province or "",
        "category": body.category or "",
        "desc_text": clip(body.text, 4000),
        "notice_url": body.notice_url
    }
    fields.update(light_extract(body.text))

    # ML
    ml = ml_score_one(fields)

    # LLM
    llm = zhipu_judge(fields)

    # 融合
    final, decision = fuse_scores(ml, float(llm.get("llm_score", 0.5)))

    # 英文 raw → 中文返回
    raw_result = {
        "ml_score": round(ml,4),
        "llm_score": round(float(llm.get("llm_score",0.5)),4),
        "final_score": final,
        "decision": decision,
        "extracted": fields,
        "rationale": llm.get("rationale",""),
        "risks": llm.get("risks",[]),
        "opportunities": llm.get("opportunities",[])
    }
    return translate_keys(raw_result)

@app.post("/analyze_file", tags=["分析功能"])
async def analyze_file(file: UploadFile = File(...),
                       project_name: str = Form("未命名项目"),
                       region_province: str = Form("湖北"),
                       category: str = Form("信息化")):
    """
    上传 PDF / DOCX / HTML / TXT 文件进行分析（仅返回中文字段）。
    """
    b = await file.read()
    name = (file.filename or "").lower()
    if name.endswith(".pdf"):
        text = read_pdf(b)
    elif name.endswith(".docx"):
        text = read_docx(b)
    elif name.endswith(".html") or name.endswith(".htm"):
        text = read_html(b)
    else:
        text = read_txt(b)
    if not text:
        raise HTTPException(400, "无法从文件解析到文本")
    return analyze_text(TextIn(project_name=project_name, text=text,
                               region_province=region_province, category=category))

@app.post("/analyze_url", tags=["分析功能"])
def analyze_url(url: str = Query(..., description="公告页URL"),
                project_name: str = Query("未命名项目"),
                region_province: str = Query("湖北"),
                category: str = Query("信息化")):
    """
    输入公告网页 URL，自动抓取正文后进行分析（仅返回中文字段）。
    """
    try:
        text = fetch_url(url)
    except Exception as e:
        raise HTTPException(400, f"抓取失败：{e}")
    return analyze_text(TextIn(project_name=project_name, text=text,
                               region_province=region_province, category=category,
                               notice_url=url))
