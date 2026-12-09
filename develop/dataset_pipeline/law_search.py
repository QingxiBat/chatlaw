import json
import os
import pickle
import re
import sys

import jieba

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INDEX_PATH = os.path.join(PROJECT_ROOT, "chatlaw", "resources", "vectorstore", "law_article_index.json")
CACHE_PATH = os.path.join(PROJECT_ROOT, "develop", "resources", "law_bm25_cache.pkl")

CN_NUM = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
CN_UNIT = {"十": 10, "百": 100, "千": 1000}

OLD_LAW_TO_CURRENT = {
    "合同法": {"law": "民法典", "ranges": [(1, 204), (463, 988)]},
    "物权法": {"law": "民法典", "ranges": [(205, 462)]},
    "侵权责任法": {"law": "民法典", "ranges": [(1164, 1258)]},
    "民法总则": {"law": "民法典", "ranges": [(1, 204)]},
    "民法通则": {"law": "民法典", "ranges": [(1, 204)]},
    "婚姻法": {"law": "民法典", "ranges": [(1040, 1118)]},
    "继承法": {"law": "民法典", "ranges": [(1119, 1163)]},
    "担保法": {"law": "民法典", "ranges": [(386, 457), (681, 702)]},
    "食品安全法": {"law": "食品安全法", "ranges": None},
    "著作权法": {"law": "著作权法", "ranges": None},
    "未成年人保护法": {"law": "未成年人保护法", "ranges": None},
    "民事诉讼法": {"law": "民事诉讼法", "ranges": None},
    "刑事诉讼法": {"law": "刑事诉讼法", "ranges": None},
    "刑法": {"law": "刑法", "ranges": None},
}

CORE_LAWS = {
    "民法典",
    "刑法",
    "劳动合同法",
    "劳动法",
    "消费者权益保护法",
    "个人信息保护法",
    "著作权法",
    "专利法",
    "商标法",
    "反不正当竞争法",
    "反垄断法",
    "食品安全法",
    "未成年人保护法",
    "预防未成年人犯罪法",
    "道路交通安全法",
    "环境保护法",
    "环境影响评价法",
    "电子商务法",
    "保险法",
    "民事诉讼法",
    "刑事诉讼法",
    "行政诉讼法",
    "英雄烈士保护法",
    "反电信网络诈骗法",
    "税收征收管理法",
    "水法",
    "渔业法",
    "安全生产法",
    "旅游法",
    "家庭教育促进法",
    "涉外民事关系法律适用法",
    "外商投资法",
    "公司法",
    "民用航空法",
    "老年人权益保障法",
    "妇女权益保障法",
    "药品管理法",
    "海商法",
}


def cn_to_int(text):
    text = text.strip()
    if text.isdigit():
        return int(text)
    text = text.replace("第", "").replace("条", "")
    total = 0
    section = 0
    number = 0
    for ch in text:
        if ch in CN_NUM:
            number = CN_NUM[ch]
            if number == 0 and section == 0 and total == 0:
                pass
        elif ch in CN_UNIT:
            unit = CN_UNIT[ch]
            if number == 0:
                number = 1
            section += number * unit
            number = 0
        elif ch == "万":
            total += (section + number) * 10000
            section = 0
            number = 0
        else:
            continue
    return total + section + number


def normalize_name(name):
    s = name.strip().replace("《", "").replace("》", "")
    s = re.sub(r"_(\d{8})$", "", s)
    s = re.sub(r"[（(]\d{4}[^）)]*[）)]$", "", s)
    s = s.replace("中华人民共和国", "")
    s = s.replace("<", "〈").replace(">", "〉")
    s = re.sub(r"\s+", "", s)
    return s


def load_index():
    return json.load(open(INDEX_PATH, encoding="utf-8"))


def build_corpus(index):
    keys = []
    docs = []
    for key, item in index.items():
        law = item.get("law_name_norm") or normalize_name(item.get("law_name_raw", ""))
        article = item.get("article", "")
        content = item.get("content", "")
        keys.append((key, law, article, content))
        docs.append(list(jieba.cut_for_search(law + " " + article + " " + content)))
    return keys, docs


def get_bm25():
    if os.path.isfile(CACHE_PATH):
        with open(CACHE_PATH, "rb") as f:
            return pickle.load(f)
    from rank_bm25 import BM25Okapi

    index = load_index()
    keys, docs = build_corpus(index)
    bm25 = BM25Okapi(docs)
    payload = {"keys": keys, "bm25": bm25}
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    with open(CACHE_PATH, "wb") as f:
        pickle.dump(payload, f)
    return payload


def allowed_matcher(allowed):
    if not allowed:
        return lambda law, art: True
    return lambda law, art: any(law == a["law"] and (not a["ranges"] or any(lo <= cn_to_int(art) <= hi for lo, hi in a["ranges"])) for a in allowed)


def search(query, allowed=None, top_k=30, payload=None):
    payload = payload or get_bm25()
    keys = payload["keys"]
    bm25 = payload["bm25"]
    tokens = list(jieba.cut_for_search(query))
    scores = bm25.get_scores(tokens)
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    matcher = allowed_matcher(allowed)
    out = []
    for idx in order:
        key, law, article, content = keys[idx]
        if not matcher(law, article):
            continue
        out.append({"key": key, "law_name_norm": law, "article": article, "content": content, "score": float(scores[idx])})
        if len(out) >= top_k:
            break
    return out


def allowed_for_laws(law_norms):
    allowed = []
    for law in law_norms:
        if law in OLD_LAW_TO_CURRENT:
            allowed.append(OLD_LAW_TO_CURRENT[law])
        elif law in CORE_LAWS:
            allowed.append({"law": law, "ranges": None})
    return allowed or None


def _load_cases():
    path = os.path.join(PROJECT_ROOT, "develop", "resources", "cases_structured.json")
    return json.load(open(path, encoding="utf-8"))


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "FBM-CLI.C.513906"
    cases = _load_cases()
    case = next(c for c in cases if target in c["source_file"] or target == c["case_id"])
    cited = [c["law_name_norm"] for c in case["citations"]]
    allowed = allowed_for_laws(cited)
    query = "\n".join([case["title"], case["keywords"], case["rule"], case["facts"][:1200], case["reasoning"][:1200]])
    results = search(query, allowed=allowed, top_k=15)
    print("CASE:", case["title"])
    print("CITED:", cited)
    print("ALLOWED:", allowed)
    for i, r in enumerate(results, 1):
        print(f"{i}. [{r['law_name_norm']} {r['article']}] score={r['score']:.2f} {r['content'][:80]}")
