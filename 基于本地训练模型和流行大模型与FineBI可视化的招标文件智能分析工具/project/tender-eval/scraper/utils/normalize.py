import re
from dateutil import parser

_PROVINCES = "北京|天津|河北|山西|内蒙古|辽宁|吉林|黑龙江|上海|江苏|浙江|安徽|福建|江西|山东|河南|湖北|湖南|广东|广西|海南|重庆|四川|贵州|云南|西藏|陕西|甘肃|青海|宁夏|新疆"
_CITY_HINT = r"(市|地区|盟|自治州)"

def parse_amount_cny(text: str|None):
    if not text: return None
    t = re.sub(r"[,\s￥¥]", "", text)
    m = re.search(r"(\d+(?:\.\d+)?)(万|亿)?元?", t)
    if not m: return None
    val = float(m.group(1)); unit = m.group(2) or ""
    factor = {"万":1e4, "亿":1e8}.get(unit, 1)
    return val*factor

def parse_date(s: str|None):
    if not s: return None
    s = s.replace("年","-").replace("月","-").replace("日","")
    try:
        return parser.parse(s).date().isoformat()
    except:
        return None

def parse_region(text: str|None):
    """从整页文本里粗略抽省/市（够用的启发式，后面可替换成行政区划库）"""
    if not text: return None, None
    prov = re.search(fr"({_PROVINCES})", text)
    city = re.search(fr"({_PROVINCES}).{0,8}?([\u4e00-\u9fa5A-Za-z]+{_CITY_HINT})", text)
    return (prov.group(1) if prov else None,
            city.group(2) if city else None)
