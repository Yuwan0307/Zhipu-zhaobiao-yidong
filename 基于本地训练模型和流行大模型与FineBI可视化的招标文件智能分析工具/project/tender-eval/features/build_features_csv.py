import pandas as pd
import numpy as np
from pathlib import Path
import math, hashlib, re
from datetime import datetime, timedelta

SRC = Path("data/tenders.csv")
OUT_PARQUET = Path("data/training_set.parquet")
OUT_CSV = Path("data/training_set.csv")

def to_date(s):
    return pd.to_datetime(s, errors="coerce")

def ensure_columns(df):
    # 统一字段名（兼容 title/budget/pub_date/source_url 风格）
    cols = {c.lower(): c for c in df.columns}
    if "project_name" not in df.columns and "title" in cols:
        df = df.rename(columns={cols["title"]: "project_name"})
    if "budget_cny" not in df.columns and "budget" in cols:
        df = df.rename(columns={cols["budget"]: "budget_cny"})
    if "publish_date" not in df.columns and "pub_date" in cols:
        df = df.rename(columns={cols["pub_date"]: "publish_date"})
    if "notice_url" not in df.columns and "source_url" in cols:
        df = df.rename(columns={cols["source_url"]: "notice_url"})

    must = ["project_name","buyer_name","budget_cny","publish_date","deadline_date",
            "method","region_province","region_city","category","desc_text",
            "notice_id_hash","notice_url","source_site","project_code","plan_record_no"]
    for c in must:
        if c not in df.columns:
            df[c] = ""
    # 给缺少的 hash/source_site 合理默认
    if (df["notice_id_hash"] == "").any():
        def mk(row):
            key = f"{row.get('project_name','')}|{row.get('region_province','')}|{row.get('region_city','')}|{row.get('publish_date','')}"
            return hashlib.md5(key.encode("utf-8")).hexdigest()
        df["notice_id_hash"] = [mk(r) for _, r in df.iterrows()]
    if (df["source_site"] == "").any():
        df.loc[:, "source_site"] = "custom"

    return df

def build(df: pd.DataFrame):
    # 类型与缺失处理
    df["budget_cny"]   = pd.to_numeric(df["budget_cny"], errors="coerce")
    df["publish_date"] = to_date(df["publish_date"])
    df["deadline_date"]= to_date(df["deadline_date"])

    # 如果 publish_date 全空，给一个稳妥的默认（不参与真实训练，只为跑通流程）
    if df["publish_date"].isna().all():
        today = pd.Timestamp(datetime.today().date())
        df["publish_date"] = today
        df["deadline_date"] = today + pd.Timedelta(days=10)

    # 若单条/很多条 deadline 缺失，给一个相对 publish 的默认
    mask_dead_na = df["deadline_date"].isna()
    if mask_dead_na.any():
        df.loc[mask_dead_na, "deadline_date"] = df.loc[mask_dead_na, "publish_date"] + pd.Timedelta(days=10)

    # 数值/统计特征
    df["budget_log"] = (df["budget_cny"].fillna(0) + 1).map(lambda x: math.log(x))
    df["has_budget"] = df["budget_cny"].notna().astype(int)
    df["lead_time"]  = (df["deadline_date"] - df["publish_date"]).dt.days
    df["lead_time"]  = df["lead_time"].fillna(0).clip(lower=0, upper=60)
    df["name_len"]   = df["project_name"].fillna("").map(len).clip(0, 1200)
    df["desc_len"]   = df["desc_text"].fillna("").map(len).clip(0, 20000)

    # 类别截断
    for c in ["method","region_province","region_city","category"]:
        df[c] = df[c].fillna("").astype(str).str.slice(0, 40)

    # —— 改进弱标签：多规则打分 + 分位数阈值 —— #
    title = df["project_name"].fillna("").astype(str)
    method = df["method"].fillna("").astype(str)
    prov = df["region_province"].fillna("").astype(str)
    city = df["region_city"].fillna("").astype(str)

    kw_title = title.str.contains("信息化|平台|数据|网络|电信|机房|云|系统|安全|运维|智慧|大数据|云计算", na=False)
    kw_method = method.str.contains("公开招标|竞争性磋商|竞争性谈判|询价", na=False)
    kw_region = prov.str.contains("湖北", na=False) | city.str.contains("宜昌", na=False)

    # 预算分位数阈值（数据少时回退到常数）
    valid_budget = df["budget_cny"].dropna()
    if len(valid_budget) >= 10:
        thr_hi = valid_budget.quantile(0.6)   # 顶部40%
        thr_mid= valid_budget.quantile(0.4)
    else:
        # 如果预算记录太少，给一个温和默认值
        thr_hi, thr_mid = 800000, 500000

    budget_hi  = (df["budget_cny"] >= thr_hi)
    budget_mid = (df["budget_cny"] >= thr_mid)

    # 规则打分：满足条件越多，分越高
    score = (
        kw_title.astype(int) +
        kw_method.astype(int) +
        kw_region.astype(int) +
        budget_mid.astype(int) +
        (df["lead_time"] >= 7).astype(int)
    )

    # 生成二分类弱标签：分数≥3为正类；若正类太少，再退一档；若仍全 0，用预算高低切一半
    y = (score >= 3).astype(int)
    if y.sum() == 0:
        y = (score >= 2).astype(int)
    if y.nunique() < 2:
        median_b = df["budget_cny"].fillna(0).median()
        y = (df["budget_cny"].fillna(0) >= median_b).astype(int)

    df["y_target"] = y

    keep_cols = [
        "notice_id_hash","notice_url","source_site",
        "project_name","buyer_name","budget_cny","publish_date","deadline_date",
        "method","region_province","region_city","category","desc_text",
        "project_code","plan_record_no",
        "budget_log","has_budget","lead_time","name_len","desc_len","y_target"
    ]
    return df[keep_cols]

def main():
    if not SRC.exists():
        raise FileNotFoundError(f"找不到 {SRC}")
    raw = pd.read_csv(SRC)
    df = ensure_columns(raw)
    df = build(df)

    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    # parquet 可选
    try:
        df.to_parquet(OUT_PARQUET)
        print("已写入：", OUT_PARQUET)
    except Exception as e:
        print("跳过 parquet：", e)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"特征集已输出：{OUT_CSV}  样本数：{len(df)}  正样本：{int(df['y_target'].sum())}")

if __name__ == "__main__":
    main()
