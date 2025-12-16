# tools/score_from_docs.py
import requests, re, os, sys, pandas as pd
from bs4 import BeautifulSoup

API = "http://127.0.0.1:8010/score_item_blend"

def fetch_text_from_url(url: str) -> str:
    try:
        html = requests.get(url, timeout=20).text
        soup = BeautifulSoup(html, "html.parser")
        # 去掉脚本/样式
        for s in soup(["script","style"]): s.extract()
        text = soup.get_text("\n")
        return re.sub(r"\n{2,}", "\n", text)[:4000]  # 截断，控制LLM成本
    except Exception as e:
        return f"[抓取失败:{e}]"

def guess_fields(text: str):
    # 非严格：粗略从文本里猜预算/日期/方式
    budget = None
    m = re.search(r"预算[：:]\s*([0-9\.]+)\s*万", text)
    if m: budget = float(m.group(1)) * 10000
    method = "公开招标" if re.search(r"公开招标|竞争性磋商|竞争性谈判|询价", text) else ""
    pub = None
    dm = re.search(r"(20\d{2}[-/年]\d{1,2}[-/月]\d{1,2})", text)
    if dm: pub = dm.group(1).replace("年","-").replace("月","-").replace("日","")
    return budget, method, pub

def score_one(title, url, province="湖北", category="信息化"):
    desc = fetch_text_from_url(url)
    budget, method, pub = guess_fields(desc)
    payload = {
        "project_name": title,
        "budget_cny": budget or 0,
        "method": method,
        "region_province": province,
        "category": category,
        "desc_text": desc[:1200],          # LLM只需要摘要
        "publish_date": pub,
        "deadline_date": None,
        "notice_url": url
    }
    r = requests.post(API, json=payload, timeout=60)
    r.raise_for_status()
    res = r.json()
    return {
        **payload,
        "ml_score": res["ml_score"],
        "llm_score": res["llm_score"],
        "final_score": res["final_score"],
        "decision": res["decision"],
        "rationale": res.get("rationale","")
    }

def main():
    # 示例：你可以把下面的列表换成你自己的一批 URL
    samples = [
        ("宜昌市政务外网运维与安全加固", "http://ggzyjy.yichang.gov.cn/TPFront/infodetail/?infoid=e70eab7c-2c13-40cb-b0a6-1f583a34af61&categoryNum=003002001001"),
        # 你可以继续添加
    ]
    rows = [score_one(title, url) for title, url in samples]
    df = pd.DataFrame(rows)
    os.makedirs("data", exist_ok=True)
    df.sort_values("final_score", ascending=False).to_csv("data/scores_blend.csv", index=False, encoding="utf-8-sig")
    print("已输出：data/scores_blend.csv  共", len(df), "条")

if __name__ == "__main__":
    main()
