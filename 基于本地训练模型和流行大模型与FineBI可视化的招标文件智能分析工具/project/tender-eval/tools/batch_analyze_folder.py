# -*- coding: utf-8 -*-
"""
批量分析一个文件夹下的招标文件，写出 data/scores_blend.csv（中文列名，UTF-8 BOM）。
改进点：
- 启动前探活 API
- 失败也写行（带“错误信息”），避免“空表”
- 支持 --dry-run 仅列文件
- 更详细的日志
"""

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import List

import requests

ALLOW_EXT = {".txt", ".pdf", ".docx", ".html", ".htm"}

def list_files(src: Path) -> List[Path]:
    files = []
    for p in src.rglob("*"):
        if p.is_file() and p.suffix.lower() in ALLOW_EXT:
            # 排除无关目录
            if any(seg.lower() in (".venv", "venv", "__pycache__", ".git", "site-packages") for seg in p.parts):
                continue
            files.append(p)
    return sorted(files)

def ensure_parent(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)

def ping(api_root: str) -> bool:
    url = api_root.rstrip("/") + "/health"
    try:
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            print("[OK] 健康检查通过：", r.json())
            return True
        print(f"[ERR] 健康检查 HTTP {r.status_code}: {r.text[:200]}")
        return False
    except Exception as e:
        print("[ERR] 健康检查失败：", e)
        return False

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="要扫描的文件夹（只处理 TXT/PDF/DOCX/HTML）")
    ap.add_argument("--out", default="data/scores_blend.csv", help="输出 CSV 路径（中文列名）")
    ap.add_argument("--api", default="http://127.0.0.1:8020", help="本地服务根地址")
    ap.add_argument("--timeout", type=int, default=120, help="单文件超时时间（秒）")
    ap.add_argument("--dry-run", action="store_true", help="只列文件，不调用 API")
    args = ap.parse_args()

    src = Path(args.src)
    out = Path(args.out)
    ensure_parent(out)

    api_file = args.api.rstrip("/") + "/analyze_file"

    # 1) 健康检查
    if not args.dry_run and not ping(args.api):
        print("!!! 服务不可用，请先启动：uvicorn service.agent_zhipu_file:app --host 127.0.0.1 --port 8020 --reload")
        return

    # 2) 枚举文件
    files = list_files(src)
    print(f"[INFO] 待处理文件数：{len(files)}")
    if len(files) == 0:
        print("!!! 没找到可处理的文件。确认 --src 指向正确目录，且包含 .txt/.pdf/.docx/.html/.htm")
        return

    if args.dry_run:
        for p in files:
            print(" -", p)
        print("[DRY] 仅列文件，未调用 API。")
        return

    # 3) CSV 列（中文）
    fieldnames = [
        "文件名",
        "项目名称",
        "所属省份",
        "项目类别",
        "招标方式",
        "公告日期",
        "截止日期",
        "预算金额(元)",
        "机器学习评分",
        "大模型评分",
        "综合评分",
        "决策建议",
        "综合评估",
        "主要风险",
        "潜在机会",
        "公告链接",
        "错误信息",   # 新增：失败时记录错误
    ]

    # 4) 写入
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for i, fp in enumerate(files, start=1):
            base_row = {
                "文件名": fp.name,
                "项目名称": "",
                "所属省份": "",
                "项目类别": "",
                "招标方式": "",
                "公告日期": "",
                "截止日期": "",
                "预算金额(元)": "",
                "机器学习评分": "",
                "大模型评分": "",
                "综合评分": "",
                "决策建议": "",
                "综合评估": "",
                "主要风险": "",
                "潜在机会": "",
                "公告链接": "",
                "错误信息": "",
            }
            try:
                with open(fp, "rb") as fb:
                    files_payload = {"file": (fp.name, fb, "application/octet-stream")}
                    data_payload = {
                        "project_name": fp.stem,
                        "region_province": "湖北",
                        "category": "信息化",
                    }
                    resp = requests.post(api_file, files=files_payload, data=data_payload, timeout=args.timeout)

                if resp.status_code != 200:
                    base_row["错误信息"] = f"HTTP {resp.status_code}: {resp.text[:200]}"
                    writer.writerow(base_row)
                    print(f"[{i}/{len(files)}] {fp.name} ... FAIL -> {base_row['错误信息']}")
                    continue

                obj = resp.json()
                ext = obj.get("提取信息", {}) or {}
                row = base_row.copy()
                row.update({
                    "项目名称": ext.get("项目名称"),
                    "所属省份": ext.get("所属省份"),
                    "项目类别": ext.get("项目类别"),
                    "招标方式": ext.get("招标方式"),
                    "公告日期": ext.get("公告日期"),
                    "截止日期": ext.get("截止日期"),
                    "预算金额(元)": ext.get("预算金额(元)"),
                    "机器学习评分": obj.get("机器学习评分"),
                    "大模型评分": obj.get("大模型评分"),
                    "综合评分": obj.get("综合评分"),
                    "决策建议": obj.get("决策建议"),
                    "综合评估": obj.get("综合评估"),
                    "主要风险": "；".join(obj.get("主要风险", [])),
                    "潜在机会": "；".join(obj.get("潜在机会", [])),
                    "公告链接": ext.get("公告链接"),
                })
                writer.writerow(row)
                print(f"[{i}/{len(files)}] {fp.name} ... OK")

                time.sleep(0.2)  # 轻微节流

            except requests.exceptions.RequestException as e:
                base_row["错误信息"] = f"请求失败：{e}"
                writer.writerow(base_row)
                print(f"[{i}/{len(files)}] {fp.name} ... FAIL -> {base_row['错误信息']}")
            except json.JSONDecodeError as e:
                base_row["错误信息"] = f"非JSON响应：{e}"
                writer.writerow(base_row)
                print(f"[{i}/{len(files)}] {fp.name} ... FAIL -> {base_row['错误信息']}")
            except Exception as e:
                base_row["错误信息"] = f"异常：{e}"
                writer.writerow(base_row)
                print(f"[{i}/{len(files)}] {fp.name} ... FAIL -> {base_row['错误信息']}")

    print(f"\n[DONE] 已生成：{out.resolve()}")
    print("提示：CSV 已包含“错误信息”列，方便排查。")
    
if __name__ == "__main__":
    main()
