import requests

# API 地址
url = "http://127.0.0.1:8010/predict"

# 模拟一条招标信息
payload = {
    "title": "宜昌市电信公司信息化平台建设项目",
    "content": "本项目为湖北省宜昌市的政务信息化建设，涉及数据中心和网络升级..."
}

# 调用接口
resp = requests.post(url, json=payload)

# 打印返回结果
print(resp.status_code)
print(resp.json())
