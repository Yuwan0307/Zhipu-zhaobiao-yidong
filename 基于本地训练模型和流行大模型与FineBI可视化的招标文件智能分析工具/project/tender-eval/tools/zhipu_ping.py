# -*- coding: utf-8 -*-
import os, requests, json

API = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
KEY = os.environ.get("ZHIPUAI_API_KEY")  # 请先在终端 $env:ZHIPUAI_API_KEY="xxx"

payload = {
    "model": os.environ.get("ZHIPUAI_MODEL", "glm-4-flash"),
    "messages": [{"role":"user", "content":"你好，用10个字回应我：已连接成功"}],
    "temperature": 0.3
}
headers = {
    "Authorization": f"Bearer {KEY}",
    "Content-Type": "application/json"
}

r = requests.post(API, headers=headers, json=payload, timeout=30)
print("HTTP", r.status_code)
print(r.text[:500])
