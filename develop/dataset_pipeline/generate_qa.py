import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from deepseek_client import chat_json

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CASES_PATH = os.path.join(PROJECT_ROOT, "develop", "resources", "cases_structured.json")
REFS_PATH = os.path.join(PROJECT_ROOT, "develop", "resources", "resolved_refs.json")
OUT_PATH = os.path.join(PROJECT_ROOT, "develop", "resources", "generated_qa.json")
FAIL_PATH = os.path.join(PROJECT_ROOT, "develop", "resources", "generation_failures.json")

SYSTEM_PROMPT = """你是 ChatLaw 法律咨询助手。请根据给定案例和现行法条，生成一条“用户咨询 → 助手回答”的训练样本。

要求：
1. question：第一人称、口语化、具体，包含关键事实；不出现法条编号和法律术语堆砌；不出现当事人真实姓名；不超过 180 字。
2. answer：以“结论/建议”开头，然后简明说明理由，最后以“依据：《法律名》第X条。”结尾；不超过 420 字；语气专业、克制、可执行；不得出现“本院认为/判决如下/原告/被告/上诉人/再审申请人”等判词式表述；不得编造事实或法条。
3. 只能使用【参考法条】中的条文作为依据；引用条号必须与参考法条一致（若参考法条为刑法第253条且内容含“第二百五十三条之一”，可引用“第二百五十三条之一”）。
4. 对姓名、身份证号、住址、电话等个人信息脱敏：用“你/对方/某公司/某单位”等代替。
5. 如果案例是刑事、行政或公益诉讼，回答应说明法律后果、用户权利或应对建议，而不是判决结果。
6. 不要复述大段案情；回答要像律师给普通人的咨询建议。
7. 只输出 JSON：{"question":"...","answer":"...","used_refs":[1,2]}"""


def clean_law_name(raw):
    return (raw or "").split("_")[0]


def load_data():
    cases = json.load(open(CASES_PATH, encoding="utf-8"))
    refs = json.load(open(REFS_PATH, encoding="utf-8"))
    ref_map = {r["case_id"] + "|" + r["source_file"]: r for r in refs}
    return cases, ref_map


def build_user_prompt(case, refs, mapping_note=""):
    lines = [
        f"【案件类型】{case.get('meta',{}).get('案件类型','')}",
        f"【案由】{case.get('meta',{}).get('案由','')}",
        f"【标题】{case['title']}",
        f"【副标题】{case.get('subtitle','')}",
        f"【关键词】{case.get('keywords','')}",
        f"【裁判规则/要旨】{case.get('rule','')[:1500]}",
        f"【基本案情】{case.get('facts','')[:2200]}",
        f"【裁判理由/指导意义】{case.get('reasoning','')[:2200]}",
        "",
        "【参考法条】",
    ]
    for i, ref in enumerate(refs, 1):
        content = ref["content"].replace("\n", " ")
        if len(content) > 500:
            content = content[:500] + "…"
        lines.append(f"[{i}] 《{ref['law_name_raw']}》{ref['article']}：{content}")
    if mapping_note:
        lines.append("")
        lines.append(f"【旧法映射说明】{mapping_note[:1000]}")
    lines.append("")
    lines.append("请生成 JSON。")
    return "\n".join(lines)


def parse_used_refs(result, refs):
    used = []
    for item in result.get("used_refs", []) or []:
        try:
            idx = int(item)
        except (TypeError, ValueError):
            continue
        if 1 <= idx <= len(refs) and refs[idx - 1] not in used:
            used.append(refs[idx - 1])
    if not used:
        used = refs[:2]
    return used[:3]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()

    cases, ref_map = load_data()
    if args.case:
        cases = [c for c in cases if args.case in c["source_file"] or args.case == c["case_id"]]
    else:
        cases = cases[args.start:]
        if args.limit:
            cases = cases[: args.limit]

    existing = {}
    if os.path.isfile(OUT_PATH):
        for item in json.load(open(OUT_PATH, encoding="utf-8")):
            existing[item["case_id"] + "|" + item["source_file"]] = item

    failures = []
    for i, case in enumerate(cases, 1):
        key = case["case_id"] + "|" + case["source_file"]
        ref_rec = ref_map.get(key)
        if not ref_rec or not ref_rec.get("selected"):
            failures.append({"case_id": case["case_id"], "source_file": case["source_file"], "error": "no_refs"})
            print(f"[{i}/{len(cases)}] FAIL {case['title'][:30]} no_refs")
            continue
        refs = ref_rec["selected"]
        user = build_user_prompt(case, refs, ref_rec.get("mapping_note", ""))
        try:
            result = chat_json(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
                temperature=0.3,
                max_tokens=2500,
            )
            question = str(result.get("question", "")).strip()
            answer = str(result.get("answer", "")).strip()
            if not question or not answer:
                raise ValueError("empty question/answer")
            used = parse_used_refs(result, refs)
            reference = [
                {
                    "law_name_raw": r["law_name_raw"],
                    "law_name": r["law_name"],
                    "law_name_norm": r["law_name_norm"],
                    "article": r["article"],
                    "content": r["content"],
                }
                for r in used
            ]
            rec = {
                "case_id": case["case_id"],
                "source_file": case["source_file"],
                "title": case["title"],
                "question": question,
                "answer": answer,
                "reference": reference,
                "used_reasons": [r.get("reason", "") for r in used],
                "mapping_note": ref_rec.get("mapping_note", ""),
                "meta": {
                    "case_id": case["case_id"],
                    "source_file": case["source_file"],
                    "category": case.get("meta", {}).get("案由", ""),
                    "review_status": "pending",
                },
                "raw_result": result,
            }
            existing[key] = rec
            status = "OK"
            print(f"[{i}/{len(cases)}] OK {case['title'][:30]} q={len(question)} a={len(answer)} refs={len(reference)}")
        except Exception as exc:
            rec = {"case_id": case["case_id"], "source_file": case["source_file"], "error": repr(exc)}
            failures.append(rec)
            print(f"[{i}/{len(cases)}] FAIL {case['title'][:30]} {exc}")
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            json.dump(list(existing.values()), f, ensure_ascii=False, indent=2)
        with open(FAIL_PATH, "w", encoding="utf-8") as f:
            json.dump(failures, f, ensure_ascii=False, indent=2)

    print(f"完成 {len(cases)} 条，失败 {len(failures)} 条")


if __name__ == "__main__":
    main()
