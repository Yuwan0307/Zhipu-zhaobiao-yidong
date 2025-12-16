from __future__ import annotations
from urllib.parse import urljoin, urlparse
from time import sleep
import re
import html as ihtml

from parsel import Selector

from scraper.pipeline.file_store import write_rows, load_seen, make_notice_hash, save_raw_html
from scraper.utils.normalize import parse_amount_cny, parse_date, parse_region

# ===================== 配置 =====================
KEYWORDS = ["中标", "成交", "结果公告", "中标公告", "成交公告", "结果公示"]
MAX_LINKS_PER_PAGE = 30        # 每个列表页最多采多少条
PAUSE = (0.8, 2.0)             # polite sleep 区间(s)

# 常用字段的容错正则
RE_TITLE = [r"<h1[^>]*>(.*?)</h1>",
            r"class=['\"]title['\"][^>]*>(.*?)</",
            r"公告标题[:：]\s*([^\n<]{4,100})"]
RE_PROJECT_CODE = r"(?:项目编号|招标编号|采购编号)[:：]?\s*([A-Za-z0-9\-_\/\.]{4,})"
RE_PLAN_NO = r"(?:采购计划备案号|备案号|计划备案号)[:：]?\s*([A-Za-z0-9\-_\/\.]{3,})"
RE_PROJECT_NAME = r"(?:项目名称|采购项目名称|标段名称)[:：]?\s*([^\n\r<>{}]{2,120})"
RE_BUYER = r"(?:采购人|采购单位|招标人)[:：]?\s*([\u4e00-\u9fa5A-Za-z0-9（）()·\-\s]{2,120})"
RE_METHOD = r"(?:采购方式|招标方式)[:：]?\s*([^\s<]{2,30})"
RE_BUDGET = r"(?:预算|控制价|最高限价|金额|价)[:：]?\s*([0-9\.,]+(?:\.\d+)?\s*(?:[万亿]*元|人民币)?)"
RE_PUBLISH = r"(?:公告日期|发布日期|发布时间)[:：]?\s*([0-9年/\-月日\. :]{6,})"
RE_DEADLINE = r"(?:投标截止|递交投标|开标)[:：]?\s*([0-9年/\-月日\. :]{6,})"


# ===================== 工具函数 =====================
def _inner_text(html: str):
    """粗糙去标签，得到纯文本（用于正则匹配）"""
    txt = re.sub(r"<script.*?</script>|<style.*?</style>", "", html, flags=re.S | re.I)
    txt = re.sub(r"<[^>]+>", "\n", txt)
    txt = re.sub(r"\n{2,}", "\n", txt)
    return txt

def _extract_first(pattern, text):
    """pattern 可为字符串或列表；返回第一处命中"""
    if isinstance(pattern, list):
        for p in pattern:
            m = re.search(p, text, flags=re.S | re.I)
            if m:
                return re.sub(r"\s+", " ", m.group(1)).strip()
        return None
    m = re.search(pattern, text, flags=re.S | re.I)
    return m.group(1).strip() if m else None

def _sleep(a, b):
    import random, time
    time.sleep(random.uniform(a, b))

def _clean_title(s: str | None) -> str | None:
    """清理标题中的 HTML 标签和模板占位符，避免抓到 <span ...> 或 ${...}"""
    if not s:
        return None
    s = re.sub(r"<[^>]+>", " ", s)                 # 去标签
    s = re.sub(r"\$\{[^}]+\}|\{\{[^}]+\}\}", " ", s)  # 去模板占位符
    s = ihtml.unescape(s)                           # HTML 实体解码
    s = re.sub(r"\s+", " ", s).strip()
    if not s or s.lower().startswith(("innerhtml", "span")):
        return None
    return s


# ===================== 列表页 → 发现详情链接 =====================
def discover_detail_links(listing_html: str, base_url: str) -> list[str]:
    """
    发现疑似详情页链接：
    - 规则1：链接文字包含关键字（中标/成交/结果公告…）
    - 规则2：URL 包含常见详情路径片段（infodetail/infoid/content/detail）
    仅抓与 base_url 同域的链接
    """
    sel = Selector(text=listing_html)
    links = []
    base_host = urlparse(base_url).netloc

    for a in sel.css("a"):
        text = (a.css("::text").get() or "").strip()
        href = a.attrib.get("href")
        if not href:
            continue
        url = urljoin(base_url, href)
        if urlparse(url).netloc != base_host:
            continue

        hit_text = any(k in text for k in KEYWORDS) if text else False
        hit_url = any(key in url.lower() for key in ["infodetail", "infoid", "content", "detail"])

        if hit_text or hit_url:
            links.append(url)

        if len(links) >= MAX_LINKS_PER_PAGE:
            break

    # 去重保序
    deduped, seen = [], set()
    for u in links:
        if u not in seen:
            seen.add(u)
            deduped.append(u)
    return deduped


# ===================== 详情页解析 =====================
def parse_detail(html: str):
    txt = _inner_text(html)

    # 优先 meta og:title / <title>；再回退 h1/项目名称；最后清洗
        # 先取 meta og:title / <title>
    meta_title = re.search(
        r'<meta[^>]+property=["\']og:title["\'][^>]+content=["\'](.*?)["\']',
        html, flags=re.I | re.S
    )
    doc_title = re.search(r"<title[^>]*>(.*?)</title>", html, flags=re.I | re.S)
    t0_raw = meta_title.group(1).strip() if meta_title else (doc_title.group(1).strip() if doc_title else None)
    t0 = _clean_title(t0_raw)

    # 如果 t0 很短、包含域名/站名等，则视为不可信
    if t0 and (len(t0) < 6 or re.search(r"(gov\.cn|公共资源|交易中心|政务|政府采购|首页)$", t0)):
        t0 = None

    # 再回退 h1/h2/正文里的“项目名称”
    t1 = _extract_first(RE_TITLE, html) or _extract_first(RE_PROJECT_NAME, _inner_text(html))

    # 额外：尝试提取“……中标(结果|成交)公告/公示”一类标题行
    txt = _inner_text(html)
    m_res = re.search(r"([^\n]{4,60}?)(中标|成交|结果|公示)[^\n]{0,20}(公告|公示)?", txt)
    t2 = m_res.group(0).strip() if m_res else None

    title = _clean_title(t0) or _clean_title(t1) or _clean_title(t2) or "未命名项目"


        # 采购人
    buyer = _extract_first(RE_BUYER, txt)
    if not buyer:
        # 有些页面用“招标人”“采购单位名称”
        buyer = re.search(r"(?:采购单位名称|招标人名称|采购人名称)[:：]?\s*([^\n<]{2,80})", txt)
        buyer = buyer.group(1).strip() if buyer else None

    # 预算
    budget_text = _extract_first(RE_BUDGET, txt)
    if not budget_text:
        # 兜底：抓“金额/价”后若干字符
        m_amt = re.search(r"(?:金额|价)[：:]\s*([0-9\.,]+(?:\.\d+)?\s*(?:[万亿]*元|人民币)?)", txt)
        budget_text = m_amt.group(1) if m_amt else None

    method = _extract_first(RE_METHOD, txt)
    publish_text = _extract_first(RE_PUBLISH, txt)
    deadline_text = _extract_first(RE_DEADLINE, txt)

    project_code = _extract_first(RE_PROJECT_CODE, txt)
    plan_no = _extract_first(RE_PLAN_NO, txt)
    province, city = parse_region(txt)

    return {
        "title": title,
        "buyer": buyer,
        "budget_cny": parse_amount_cny(budget_text or ""),
        "method": method,
        "publish_date": parse_date(publish_text),
        "deadline_date": parse_date(deadline_text),
        "project_code": project_code,
        "plan_record_no": plan_no,
        "region_province": province,
        "region_city": city,
        "desc_text": txt[:2000]  # 控制大小，足够训练检索
    }


# ===================== 两种抓取入口 =====================
def crawl_listing(driver, listing_url: str, source_site: str = "univ"):
    """从列表页自动发现详情链接 → 解析 → 写入 CSV"""
    seen = load_seen()
    print(f"[LIST] {listing_url}")
    driver.get(listing_url)
    _sleep(*PAUSE)
    listing_html = driver.page_source
    links = discover_detail_links(listing_html, listing_url)
    print(f"发现候选详情链接：{len(links)} 条")

    rows = []
    for url in links:
        try:
            driver.execute_script("window.open(arguments[0], '_blank');", url)
            driver.switch_to.window(driver.window_handles[-1])
            _sleep(*PAUSE)
            html = driver.page_source

            d = parse_detail(html)
            if not d.get("title"):
                driver.close(); driver.switch_to.window(driver.window_handles[0]); continue

            h = make_notice_hash(d.get("title"), d.get("buyer"), d.get("publish_date"))
            if h in seen:
                driver.close(); driver.switch_to.window(driver.window_handles[0]); continue

            # 保存原始HTML快照（调试用）
            try:
                save_raw_html(h, html)
            except Exception:
                pass

            row = {
                "source_site": source_site,
                "notice_url": url,
                "notice_id_hash": h,
                "project_code": d.get("project_code"),
                "plan_record_no": d.get("plan_record_no"),
                "project_name": d.get("title"),
                "category": "",
                "region_province": d.get("region_province") or "",
                "region_city": d.get("region_city") or "",
                "buyer_name": d.get("buyer") or "",
                "budget_cny": d.get("budget_cny") or "",
                "method": d.get("method") or "",
                "publish_date": d.get("publish_date") or "",
                "deadline_date": d.get("deadline_date") or "",
                "desc_text": d.get("desc_text") or "",
            }
            rows.append(row)
        except Exception as e:
            print("[ERR] detail:", e)
        finally:
            try:
                driver.close()
                driver.switch_to.window(driver.window_handles[0])
            except:
                pass

    if rows:
        write_rows(rows)
        print(f"写入 CSV：{len(rows)} 条")
    else:
        print("本页无新增记录。")


def crawl_detail_url(driver, detail_url: str, source_site: str = "univ"):
    """直接抓一个详情页 → 解析 → 写入 CSV（不经过列表发现）"""
    seen = load_seen()
    driver.get(detail_url)
    _sleep(*PAUSE)
    html = driver.page_source

    d = parse_detail(html)
    if not d.get("title"):
        print("[WARN] 未能解析出标题，跳过：", detail_url); return

    h = make_notice_hash(d.get("title"), d.get("buyer"), d.get("publish_date"))
    if h in seen:
        print("[SKIP] 已存在：", d.get("title")); return

    # 保存原始HTML快照（调试用）
    try:
        save_raw_html(h, html)
    except Exception:
        pass

    row = {
        "source_site": source_site,
        "notice_url": detail_url,
        "notice_id_hash": h,
        "project_code": d.get("project_code"),
        "plan_record_no": d.get("plan_record_no"),
        "project_name": d.get("title"),
        "category": "",
        "region_province": d.get("region_province") or "",
        "region_city": d.get("region_city") or "",
        "buyer_name": d.get("buyer") or "",
        "budget_cny": d.get("budget_cny") or "",
        "method": d.get("method") or "",
        "publish_date": d.get("publish_date") or "",
        "deadline_date": d.get("deadline_date") or "",
        "desc_text": d.get("desc_text") or "",
    }
    write_rows([row])
    print(f"[OK] 写入 CSV 详情：{row['project_name']}")
def crawl_listing_paginated(driver, seed_url: str, source_site: str = "univ", max_pages: int = 3):
    """
    从列表页起始 URL 连续抓取多页：
      - 每页：发现详情链接 → 逐个解析 → 写入 CSV
      - 尝试三种翻页方式（命中任一即可）：
        1) a[rel=next] 或 文本含“下一页”
        2) 常用 class/id 的下一页按钮
        3) URL 页码参数 ?page=2 / _2.html / index_2.html 等
    """
    from parsel import Selector
    from urllib.parse import urlparse, urljoin, urlencode, parse_qs

    def goto(url):
        driver.get(url)
        _sleep(*PAUSE)
        return Selector(text=driver.page_source)

    def try_click_next(sel):
        # 1) rel=next 或 文字包含“下一页/下页/后一页”
        for a in sel.css("a[rel='next'], a:contains('下一页'), a:contains('下页'), a:contains('后一页')"):
            href = a.attrib.get("href")
            if href:
                driver.execute_script("window.open(arguments[0],'_self')", urljoin(driver.current_url, href))
                _sleep(*PAUSE)
                return True
        # 2) 常见 class/id
        cand = sel.css("a.next, a.page-next, .next > a, #next, .pagination li.next a")
        if cand:
            href = cand[0].attrib.get("href")
            if href:
                driver.execute_script("window.open(arguments[0],'_self')", urljoin(driver.current_url, href))
                _sleep(*PAUSE)
                return True
        return False

    def try_url_increment(curr_url, page_no):
        # 常见几类：?page=2； index_2.html； list_2.shtml；/2.html
        from urllib.parse import urlsplit, urlunsplit
        u = urlsplit(curr_url)
        q = parse_qs(u.query)
        if "page" in q or "Page" in q or "p" in q:
            # ?page=2
            key = "page" if "page" in q else ("Page" if "Page" in q else "p")
            q[key] = [str(page_no)]
            new_query = urlencode({k: v[0] for k, v in q.items()})
            return urlunsplit((u.scheme, u.netloc, u.path, new_query, u.fragment))

        # index.html -> index_2.html
        if re.search(r"index(\.s?html?)?$", u.path, flags=re.I):
            new_path = re.sub(r"index(\.s?html?)?$", f"index_{page_no}.html", u.path, flags=re.I)
            return urlunsplit((u.scheme, u.netloc, new_path, u.query, u.fragment))

        # list.shtml -> list_2.shtml
        m = re.search(r"(.*?)(\.\w+)$", u.path)
        if m:
            new_path = f"{m.group(1)}_{page_no}{m.group(2)}"
            return urlunsplit((u.scheme, u.netloc, new_path, u.query, u.fragment))

        return None

    # —— 从第一页开始 —— #
    curr = seed_url
    for p in range(1, max_pages + 1):
        print(f"[PAGE] {p}/{max_pages}  {curr}")
        sel = goto(curr)

        # 本页：发现详情并解析
        links = discover_detail_links(sel.get(), curr)
        print(f"  发现详情链接：{len(links)}")
        if links:
            # 复用已有流程
            for url in links:
                try:
                    driver.execute_script("window.open(arguments[0], '_blank');", url)
                    driver.switch_to.window(driver.window_handles[-1])
                    _sleep(*PAUSE)
                    html = driver.page_source
                    d = parse_detail(html)
                    if not d.get("title"):
                        driver.close(); driver.switch_to.window(driver.window_handles[0]); continue
                    h = make_notice_hash(d.get("title"), d.get("buyer"), d.get("publish_date"))
                    from scraper.pipeline.file_store import load_seen, save_raw_html, write_rows
                    if h in load_seen():
                        driver.close(); driver.switch_to.window(driver.window_handles[0]); continue
                    try:
                        save_raw_html(h, html)
                    except Exception:
                        pass
                    row = {
                        "source_site": source_site,
                        "notice_url": url,
                        "notice_id_hash": h,
                        "project_code": d.get("project_code"),
                        "plan_record_no": d.get("plan_record_no"),
                        "project_name": d.get("title"),
                        "category": "",
                        "region_province": d.get("region_province") or "",
                        "region_city": d.get("region_city") or "",
                        "buyer_name": d.get("buyer") or "",
                        "budget_cny": d.get("budget_cny") or "",
                        "method": d.get("method") or "",
                        "publish_date": d.get("publish_date") or "",
                        "deadline_date": d.get("deadline_date") or "",
                        "desc_text": d.get("desc_text") or "",
                    }
                    write_rows([row])
                finally:
                    try:
                        driver.close()
                        driver.switch_to.window(driver.window_handles[0])
                    except:
                        pass
        else:
            print("  本页没有找到详情链接（可能不是列表页，或需登录/脚本渲染）。")

        # 最后一页就停
        if p == max_pages:
            break

        # 尝试点击“下一页”
        if try_click_next(sel):
            curr = driver.current_url
            continue

        # 尝试 URL 递增
        nxt = try_url_increment(curr, p + 1)
        if nxt:
            curr = nxt
            continue

        print("  未找到翻页方式，提前结束。")
        break
