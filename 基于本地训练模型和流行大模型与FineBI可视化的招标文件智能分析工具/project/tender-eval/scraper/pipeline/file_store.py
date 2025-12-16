from __future__ import annotations
import csv
import hashlib
import os
from pathlib import Path
from filelock import FileLock

# ---------------- 基本路径 ----------------
DATA_DIR = Path("data")
CSV_FILE = DATA_DIR / "tenders.csv"
SEEN_FILE = DATA_DIR / "seen_hashes.txt"
RAW_DIR = DATA_DIR / "raw"

# 统一列顺序（便于后续训练 / BI）
COLUMNS = [
    "source_site","notice_url","notice_id_hash",
    "project_code","plan_record_no","project_name","category",
    "region_province","region_city","buyer_name",
    "budget_cny","method","publish_date","deadline_date","desc_text"
]

# ---------------- 基础工具 ----------------
def ensure_dirs():
    DATA_DIR.mkdir(exist_ok=True)
    RAW_DIR.mkdir(exist_ok=True)

def load_seen() -> set[str]:
    """读取已抓过的哈希集合（用于去重）"""
    ensure_dirs()
    if not SEEN_FILE.exists():
        return set()
    return {
        line.strip()
        for line in SEEN_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

def append_seen(h: str):
    """把新哈希追加到去重集合文件"""
    with open(SEEN_FILE, "a", encoding="utf-8") as f:
        f.write(h + "\n")
        f.flush()
        os.fsync(f.fileno())

def make_notice_hash(title: str|None, buyer: str|None, publish_date: str|None) -> str:
    """根据标题/采购人/发布日期生成稳定的去重键"""
    key = f"{(title or '').strip()}|{(buyer or '').strip()}|{publish_date or ''}"
    return hashlib.md5(key.encode("utf-8")).hexdigest()

def save_raw_html(notice_id_hash: str, html: str):
    """保存原始 HTML 快照到 data/raw/<hash>.html，便于调试解析"""
    ensure_dirs()
    p = RAW_DIR / f"{notice_id_hash}.html"
    p.write_text(html, encoding="utf-8")
    return str(p)

# ---------------- 核心：写 CSV ----------------
def write_rows(rows: list[dict], overwrite: bool = False):
    """
    将 records 追加（或覆盖）写入 CSV：
      - 自动创建 data 目录与 CSV 表头
      - 每次写入后立刻 flush + fsync，确保落盘
      - 同步更新 seen_hashes.txt 以便去重
    参数：
      rows: 由字段字典组成的列表
      overwrite: True 则本次写入前清空并重建文件（默认 False 追加）
    """
    ensure_dirs()
    rows = [r for r in rows if r]
    if not rows:
        return

    # 填补缺失列，按固定顺序写
    for r in rows:
        for c in COLUMNS:
            r.setdefault(c, "")

    lock = FileLock(str(CSV_FILE) + ".lock")
    with lock:
        # 是否需要写表头
        need_header = overwrite or (not CSV_FILE.exists())

        # 覆盖模式：先删除旧文件
        if overwrite and CSV_FILE.exists():
            CSV_FILE.unlink(missing_ok=True)

        # 追加写入 CSV（utf-8-sig 便于 Excel/FineBI）
        with open(CSV_FILE, "a", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
            if need_header:
                writer.writeheader()
            writer.writerows(rows)
            # 立即刷盘
            f.flush()
            os.fsync(f.fileno())

    # 更新去重集合文件
    for r in rows:
        h = r.get("notice_id_hash")
        if h:
            append_seen(h)
