from dotenv import load_dotenv
from scraper.utils.browser import make_driver
from scraper.spiders.universal_cn_tender import crawl_listing_paginated, crawl_detail_url

# 1) 放入一个或多个“列表页 URL”（建议先放 1 个测试）
SEED_URLS = [
    # "http://你的列表页地址/xxx/index.html",
]

# 2) 如有若干“单个详情页 URL”，也可以顺带抓（可留空）
DETAIL_URLS = [
     "http://ggzyjy.yichang.gov.cn/TPFront/infodetail/?infoid=e70eab7c-2c13-40cb-b0a6-1f583a34af61&categoryNum=003002001001",
     "https://bulletin.cebpubservice.com/biddingBulletin/2025-07-07/16727798.html?time__2652=eqmx9Dc7DQitDtD8%2BD%2FFnxBKe8lKG%3D%3DOaq4D",
     "http://www.ccgp.gov.cn/cggg/zygg/gkzb/202507/t20250708_24927394.htm",
     "https://wssc.hubeigp.gov.cn/upgrade/fixed_project_notices/496183"
]

MAX_PAGES_PER_SEED = 3  # 每个列表最多翻几页，先 3 页试运行

def main():
    load_dotenv()
    d = make_driver()
    try:
        for u in DETAIL_URLS:
            crawl_detail_url(d, u, source_site="seed")
        for url in SEED_URLS:
            crawl_listing_paginated(d, url, source_site="seed", max_pages=MAX_PAGES_PER_SEED)
    finally:
        try: d.quit()
        except: pass

if __name__ == "__main__":
    main()
