# -*- coding: utf-8 -*-
import sys, requests, pathlib

API = "http://127.0.0.1:8020/analyze_file"  # 智能体：文件接口

def main():
    if len(sys.argv) < 2:
        print("用法: python tools/score_one_file.py <文件路径>")
        sys.exit(1)
    p = pathlib.Path(sys.argv[1])
    if not p.exists():
        print("文件不存在：", p)
        sys.exit(1)

    with open(p, "rb") as f:
        files = {"file": (p.name, f, "application/octet-stream")}
        data = {"project_name": p.stem, "region_province": "湖北", "category": "信息化"}
        r = requests.post(API, files=files, data=data, timeout=60,
                          proxies={"http": None, "https": None})
    print("HTTP", r.status_code)
    print(r.text)

if __name__ == "__main__":
    main()