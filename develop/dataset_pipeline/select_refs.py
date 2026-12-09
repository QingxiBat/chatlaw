import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import law_search as ls
from deepseek_client import chat_json

PROJECT_ROOT = ls.PROJECT_ROOT
CASES_PATH = os.path.join(PROJECT_ROOT, "develop", "resources", "cases_structured.json")
OUT_PATH = os.path.join(PROJECT_ROOT, "develop", "resources", "resolved_refs.json")
FAIL_PATH = os.path.join(PROJECT_ROOT, "develop", "resources", "selection_failures.json")

SYSTEM_PROMPT = """你是中国法律数据处理专家。你的任务：为给定案例挑选 1-3 条“现行有效”的法条，作为法律咨询回答的依据。

要求：
1. 只能从【候选法条】中选择，禁止编造法律名称、条号或条文内容。
2. 优先选择直接支撑案例裁判规则/要旨的实体法条文。
3. 如果案例引用的是已废止的旧法（合同法、物权法、侵权责任法、民法总则、民法通则、婚姻法、继承法、担保法等），必须改选现行《民法典》中对应条文。
4. 优先选择《民法典》《刑法》《劳动合同法》《消费者权益保护法》《著作权法》《个人信息保护法》等常用实体法；程序法（民事诉讼法、刑事诉讼法）和司法解释仅在无实体法可依据时选择。
5. 不要选择仅规定立法目的、基本原则且与争点无直接关系的条文；避免选择《民法典》第6条公平原则、第7条诚信原则、第9条绿色原则等总则原则性条文，除非裁判规则本身就是在适用该原则且没有更具体的规则。
6. 优先选择能直接对应“构成要件/权利义务/责任承担”的具体规则条文。
7. 最多 3 条，最少 1 条，按重要性排序。
8. 只输出 JSON：{"selected":[{"id":候选编号,"reason":"简短理由"}],"mapping_note":"旧法→现行法对应说明，若无则空字符串"}"""


def clean_law_name(raw):
    name = raw or ""
    name = name.split("_")[0]
    return name


def expand_terms(case):
    prompt = "\n".join(
        [
            f"标题：{case['title']}",
            f"副标题：{case.get('subtitle','')}",
            f"关键词：{case.get('keywords','')}",
            f"裁判规则/要旨：{case.get('rule','')[:1200]}",
            f"基本案情：{case.get('facts','')[:1200]}",
            f"裁判理由：{case.get('reasoning','')[:1200]}",
            "原引用法条："
            + ("；".join(f"《{c['law_name']}》{c['article']}" for c in case["citations"]) or "无"),
        ]
    )
    messages = [
        {
            "role": "system",
            "content": (
                "你是中国法律检索专家。请阅读案例，输出用于检索现行法条的检索词。\n"
                "要求：\n"
                "1. 用一句话概括核心法律争点。\n"
                "2. 给出 8-12 个检索词/短语，包括法律概念、制度名称、同义表述、可能对应的现行法条关键词；不要输出法条编号。\n"
                '3. 只输出 JSON：{"key_issue":"...","search_terms":["...","..."]}'
            ),
        },
        {"role": "user", "content": prompt},
    ]
    return chat_json(messages, temperature=0.2, max_tokens=1500)


def _enrich(items, index, source):
    out = []
    for item in items:
        meta = index.get(item["key"], {})
        item = dict(item)
        item["law_name_raw"] = meta.get("law_name_raw", item.get("law_name_norm", ""))
        item["law_name_norm"] = meta.get("law_name_norm", item.get("law_name_norm", ""))
        item["article"] = meta.get("article", item.get("article", ""))
        item["content"] = meta.get("content", item.get("content", ""))
        item["source"] = source
        out.append(item)
    return out


def build_candidates(case, index, payload, expansion=None, top_k=18):
    exact = []
    unresolved = []
    for c in case["citations"]:
        key = f"{c['law_name_norm']}::{c['article']}"
        item = index.get(key)
        if item:
            exact.append(
                {
                    "key": key,
                    "law_name_raw": item.get("law_name_raw", ""),
                    "law_name_norm": item.get("law_name_norm", c["law_name_norm"]),
                    "article": item.get("article", c["article"]),
                    "content": item.get("content", ""),
                    "source": "exact",
                }
            )
        else:
            unresolved.append(c)

    allowed = [{"law": name, "ranges": None} for name in sorted(ls.CORE_LAWS)]
    base_query = "\n".join(
        [
            case["title"],
            case.get("subtitle", ""),
            case.get("keywords", ""),
            case.get("rule", ""),
            case.get("facts", "")[:1800],
            case.get("reasoning", "")[:1800],
            " ".join(c["law_name_norm"] for c in unresolved),
        ]
    )
    bm25_base = ls.search(base_query, allowed=allowed, top_k=min(top_k, 14), payload=payload)
    expanded = []
    per_term = []
    if expansion:
        terms = [str(t) for t in (expansion.get("search_terms") or [])]
        key_issue = expansion.get("key_issue") or ""
        expanded_query = " ".join([key_issue] + terms)
        expanded = ls.search(expanded_query, allowed=allowed, top_k=min(top_k, 14), payload=payload)
        for term in terms[:12]:
            per_term.extend(ls.search(term, allowed=allowed, top_k=2, payload=payload))

    merged = []
    seen = set()
    for item in exact + _enrich(per_term, index, "bm25_term") + _enrich(expanded, index, "bm25_expand") + _enrich(bm25_base, index, "bm25"):
        if item["key"] in seen:
            continue
        seen.add(item["key"])
        merged.append(item)
        if len(merged) >= 45:
            break
    for i, item in enumerate(merged, 1):
        item["id"] = i
    return merged, unresolved


def build_user_prompt(case, candidates, unresolved):
    lines = [
        "【案件】",
        f"标题：{case['title']}",
        f"副标题：{case.get('subtitle','')}",
        f"案由：{case.get('meta',{}).get('案由','')}",
        f"关键词：{case.get('keywords','')}",
        f"裁判规则/要旨：{case.get('rule','')[:1500]}",
        f"基本案情（节选）：{case.get('facts','')[:1800]}",
        f"裁判理由/指导意义（节选）：{case.get('reasoning','')[:1800]}",
        "原引用法条：" + ("；".join(f"《{c['law_name']}》{c['article']}" for c in case["citations"]) or "无"),
    ]
    if unresolved:
        lines.append(
            "未能直接匹配到现行法的引用：" + "；".join(f"《{c['law_name']}》{c['article']}" for c in unresolved)
        )
    lines.append("")
    lines.append("【候选法条】")
    for c in candidates:
        content = c["content"].replace("\n", " ")
        if len(content) > 320:
            content = content[:320] + "…"
        lines.append(f"[{c['id']}] 《{c['law_name_raw']}》{c['article']}：{content}")
    lines.append("")
    lines.append("请按系统要求输出 JSON。")
    return "\n".join(lines)


PROCEDURAL_LAWS = {"民事诉讼法", "刑事诉讼法", "行政诉讼法"}
PROCEDURAL_KEYWORDS = [
    "抗诉",
    "再审",
    "立案监督",
    "审判监督",
    "检察建议",
    "撤回上诉",
    "补充起诉",
    "追加起诉",
    "监督履职",
    "违法所得没收",
    "缺席审判",
    "公益诉讼",
]


def is_procedural_case(case):
    text = " ".join([case.get("title", ""), case.get("keywords", ""), case.get("rule", "")])
    return any(k in text for k in PROCEDURAL_KEYWORDS)


def _to_ref(cand, reason, source=None):
    return {
        "law_name_raw": cand["law_name_raw"],
        "law_name": clean_law_name(cand["law_name_raw"]),
        "law_name_norm": cand["law_name_norm"],
        "article": cand["article"],
        "content": cand["content"],
        "reason": reason,
        "source": source or cand["source"],
    }


def _parse_selection(result, candidates):
    selected = []
    seen = set()
    for item in result.get("selected", []):
        try:
            cid = int(item.get("id"))
        except (TypeError, ValueError):
            continue
        if cid < 1 or cid > len(candidates):
            continue
        cand = candidates[cid - 1]
        if cand["key"] in seen:
            continue
        seen.add(cand["key"])
        selected.append(_to_ref(cand, item.get("reason", "")))
        if len(selected) >= 3:
            break
    return selected


def _fallback(candidates):
    pool = [c for c in candidates if c["law_name_norm"] not in PROCEDURAL_LAWS] or candidates
    return [_to_ref(c, "模型未返回有效选择，自动选用最相关候选", "fallback") for c in pool[:2]]


def select_for_case(case, index, payload):
    try:
        expansion = expand_terms(case)
    except Exception as exc:
        expansion = {"error": repr(exc), "search_terms": [], "key_issue": ""}
    candidates, unresolved = build_candidates(case, index, payload, expansion=expansion)
    if not candidates:
        return {
            "case_id": case["case_id"],
            "source_file": case["source_file"],
            "selected": [],
            "error": "no_candidates",
            "expansion": expansion,
        }
    user = build_user_prompt(case, candidates, unresolved)
    result = chat_json(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
        temperature=0.1,
        max_tokens=3000,
    )
    selected = _parse_selection(result, candidates)
    fallback_used = False
    if not selected:
        selected = _fallback(candidates)
        fallback_used = bool(selected)

    procedural_only = bool(selected) and all(
        s["law_name_norm"] in PROCEDURAL_LAWS for s in selected
    )
    if procedural_only and not is_procedural_case(case):
        extra_system = SYSTEM_PROMPT + (
            "\n9. 你上一次的选择全部是程序法。本次必须至少选择 1 条与案情相关的实体法"
            "（如刑法、民法典、劳动合同法、著作权法等）；只有在候选确实没有实体法时才可只选程序法。"
        )
        try:
            result2 = chat_json(
                [{"role": "system", "content": extra_system}, {"role": "user", "content": user}],
                temperature=0.1,
                max_tokens=3000,
            )
            sel2 = _parse_selection(result2, candidates)
            if sel2 and any(s["law_name_norm"] not in PROCEDURAL_LAWS for s in sel2):
                selected = sel2
                result = result2
                procedural_only = False
        except Exception:
            pass

    if not selected:
        return {
            "case_id": case["case_id"],
            "source_file": case["source_file"],
            "selected": [],
            "error": "empty_selection",
            "mapping_note": result.get("mapping_note", ""),
            "expansion": expansion,
            "candidates": candidates,
        }
    return {
        "case_id": case["case_id"],
        "source_file": case["source_file"],
        "title": case["title"],
        "selected": selected,
        "mapping_note": result.get("mapping_note", ""),
        "unresolved": unresolved,
        "expansion": expansion,
        "fallback_used": fallback_used,
        "procedural_only": procedural_only,
        "needs_review": fallback_used
        or procedural_only
        or any(c["law_name_norm"] in ls.OLD_LAW_TO_CURRENT for c in case["citations"]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default=None, help="只处理匹配该字符串的案例")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()

    cases = json.load(open(CASES_PATH, encoding="utf-8"))
    if args.case:
        cases = [c for c in cases if args.case in c["source_file"] or args.case == c["case_id"]]
    else:
        cases = cases[args.start:]
        if args.limit:
            cases = cases[: args.limit]

    index = ls.load_index()
    payload = ls.get_bm25()
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    existing = {}
    if os.path.isfile(OUT_PATH):
        for item in json.load(open(OUT_PATH, encoding="utf-8")):
            existing[item["case_id"] + "|" + item["source_file"]] = item

    failures = []
    for i, case in enumerate(cases, 1):
        key = case["case_id"] + "|" + case["source_file"]
        try:
            rec = select_for_case(case, index, payload)
        except Exception as exc:
            rec = {"case_id": case["case_id"], "source_file": case["source_file"], "selected": [], "error": repr(exc)}
        existing[key] = rec
        status = "OK" if rec.get("selected") else "FAIL"
        if status == "FAIL":
            failures.append(rec)
        names = "；".join(f"{s['law_name_norm']}{s['article']}" for s in rec.get("selected", []))
        print(f"[{i}/{len(cases)}] {status} {case['title'][:28]} -> {names}")
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            json.dump(list(existing.values()), f, ensure_ascii=False, indent=2)
        with open(FAIL_PATH, "w", encoding="utf-8") as f:
            json.dump(failures, f, ensure_ascii=False, indent=2)

    print(f"完成 {len(cases)} 条，失败 {len(failures)} 条，输出 {OUT_PATH}")


if __name__ == "__main__":
    main()
