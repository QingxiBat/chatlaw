import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from deepseek_client import chat_json

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CASES_PATH = os.path.join(PROJECT_ROOT, "develop", "resources", "cases_structured.json")
REFS_PATH = os.path.join(PROJECT_ROOT, "develop", "resources", "resolved_refs.json")
OUT_PATH = os.path.join(PROJECT_ROOT, "develop", "resources", "generated_qa_v2.json")
FAIL_PATH = os.path.join(PROJECT_ROOT, "develop", "resources", "generation_v2_failures.json")

SYSTEM_PROMPT = """你是 ChatLaw 法律咨询助手。请根据给定案例、最终生效裁判和现行法条，生成 3 条不同角度的“用户咨询 → 助手回答”训练样本。

必须遵守：
1. 以【裁判结果】中的最终生效结果为准。如果案件经历一审、二审、再审、抗诉或调解，必须按最终生效裁判/调解结果回答，不得只依据一审或中间结果。
2. 如果案件以调解结案，回答应说明“双方最终调解……”及调解结果，不要写成“法院判决……”。
3. 如果最终结果与一审不同，理由中应简要说明“一审……，最终……”。
4. 事实或证据不足以判断时，使用条件式表述（如“能否认定，需结合……”），避免“一定”“通常不会”“必然”等绝对结论。
5. 只能使用【参考法条】中的条文作为依据；引用条号必须与参考法条一致（若参考法条为刑法第253条且内容含“第二百五十三条之一”，可引用“第二百五十三条之一”）。
6. question：第一人称、口语化、具体，包含关键事实；不出现法条编号和当事人真实姓名；不超过 180 字。
7. answer：以结论或建议开头，然后说明理由，最后以“依据：《法律名》第X条。”结尾；不超过 420 字；不得出现“本院认为/判决如下/原告/被告/上诉人/再审申请人”等判词式表述；对姓名、身份证号、住址、电话脱敏。
8. 3 条样本的角度分别为：
   - core：核心法律问题（能否主张/是否违法/如何处理）
   - evidence：证据、程序与应对（需要准备什么、下一步怎么做）
   - risk：风险与不确定性（胜诉/被追究的可能性、调解是否可行、最坏结果）
9. 只输出 JSON：{"samples":[{"variant":"core","question":"...","answer":"...","used_refs":[1,2]},{"variant":"evidence",...},{"variant":"risk",...}]}"""


def clean_law_name(raw):
    return (raw or "").split("_")[0]


def load_data():
    cases = json.load(open(CASES_PATH, encoding="utf-8"))
    refs = json.load(open(REFS_PATH, encoding="utf-8"))
    ref_map = {r["case_id"] + "|" + r["source_file"]: r for r in refs}
    return cases, ref_map


def build_user_prompt(case, refs, mapping_note):
    lines = [
        f"【案件类型】{case.get('meta',{}).get('案件类型','')}",
        f"【案由】{case.get('meta',{}).get('案由','')}",
        f"【标题】{case['title']}",
        f"【副标题】{case.get('subtitle','')}",
        f"【关键词】{case.get('keywords','')}",
        f"【裁判规则/要旨】{case.get('rule','')[:1800]}",
        f"【裁判结果（最终生效结果，务必以此为准）】{case.get('result','')[:2200]}",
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


def parse_used_refs(item, refs):
    used = []
    for idx in item.get("used_refs", []) or []:
        try:
            i = int(idx)
        except (TypeError, ValueError):
            continue
        if 1 <= i <= len(refs) and refs[i - 1] not in used:
            used.append(refs[i - 1])
    if not used:
        used = refs[:2]
    return used[:3]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--out", default=OUT_PATH)
    parser.add_argument("--fail-out", default=FAIL_PATH)
    args = parser.parse_args()
    out_path = args.out
    fail_path = args.fail_out

    cases, ref_map = load_data()
    if args.case:
        cases = [c for c in cases if args.case in c["source_file"] or args.case == c["case_id"]]
    else:
        cases = cases[args.start:]
        if args.limit:
            cases = cases[: args.limit]

    existing = {}
    if os.path.isfile(out_path):
        for item in json.load(open(out_path, encoding="utf-8")):
            existing[item["case_id"] + "|" + item["source_file"] + "|" + item["meta"].get("variant", "")] = item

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
                max_tokens=3500,
            )
            samples = result.get("samples") or []
            if len(samples) < 3:
                raise ValueError(f"expected 3 samples, got {len(samples)}")
            got = 0
            for item in samples:
                variant = str(item.get("variant", "")).strip() or "core"
                question = str(item.get("question", "")).strip()
                answer = str(item.get("answer", "")).strip()
                if not question or not answer:
                    continue
                used = parse_used_refs(item, refs)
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
                    "mapping_note": ref_rec.get("mapping_note", ""),
                    "meta": {
                        "case_id": case["case_id"],
                        "source_file": case["source_file"],
                        "title": case["title"],
                        "category": case.get("meta", {}).get("案由", ""),
                        "sample_type": "case",
                        "variant": variant,
                        "review_status": "pending",
                    },
                    "source_result": case.get("result", ""),
                    "source_rule": case.get("rule", ""),
                }
                existing[case["case_id"] + "|" + case["source_file"] + "|" + variant] = rec
                got += 1
            status = "OK" if got == 3 else f"PARTIAL({got})"
            print(f"[{i}/{len(cases)}] {status} {case['title'][:30]}")
        except Exception as exc:
            failures.append({"case_id": case["case_id"], "source_file": case["source_file"], "error": repr(exc)})
            print(f"[{i}/{len(cases)}] FAIL {case['title'][:30]} {exc}")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(list(existing.values()), f, ensure_ascii=False, indent=2)
        with open(fail_path, "w", encoding="utf-8") as f:
            json.dump(failures, f, ensure_ascii=False, indent=2)

    print(f"完成 {len(cases)} 条，失败 {len(failures)} 条，累计 {len(existing)} 条样本")


if __name__ == "__main__":
    main()
