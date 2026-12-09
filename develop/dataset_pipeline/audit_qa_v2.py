import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from deepseek_client import chat_json
from validate_dataset import BANNED, citation_matches, extract_citations

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
QA_PATH = os.path.join(PROJECT_ROOT, "develop", "resources", "generated_qa_v2.json")
CASES_PATH = os.path.join(PROJECT_ROOT, "develop", "resources", "cases_structured.json")
OUT_PATH = os.path.join(PROJECT_ROOT, "develop", "resources", "audited_qa_v2.json")
REPORT_PATH = os.path.join(PROJECT_ROOT, "develop", "resources", "audit_v2_report.json")

SYSTEM_PROMPT = """你是法律审校专家。请根据案件的最终生效裁判/调解结果、裁判规则、参考法条，审查助手回答是否准确。

重点检查：
1. 结论是否与【最终生效裁判/调解结果】一致，而不是只依据一审或中间结果。
2. 是否把调解写成判决，是否遗漏再审、改判、撤销原判等重要程序变化。
3. 是否过度绝对：事实或证据不足时却断言“一定”“通常不会”“必然”。
4. 回答中的法条引用是否都在【参考法条】范围内。
5. 是否存在“本院认为/判决如下/原告/被告/上诉人”等判词式表述。

输出 JSON：
{"consistent": true/false, "severity": "ok|minor|major", "issues": ["简短问题"], "revised_answer": "如需修改，给出完整修改后答案；无需修改则为空字符串"}"""


def build_prompt(sample, case):
    refs = sample.get("reference", [])
    lines = [
        f"【案件标题】{sample.get('title','')}",
        f"【最终生效裁判/调解结果】{(sample.get('source_result') or case.get('result',''))[:2200]}",
        f"【裁判规则/要旨】{(sample.get('source_rule') or case.get('rule',''))[:1800]}",
        f"【裁判理由/指导意义】{case.get('reasoning','')[:2200]}",
        "【参考法条】",
    ]
    for i, ref in enumerate(refs, 1):
        lines.append(f"[{i}] 《{ref['law_name']}》{ref['article']}：{ref['content'][:500]}")
    lines.append("")
    lines.append(f"【用户问题】{sample['question']}")
    lines.append(f"【助手回答】{sample['answer']}")
    lines.append("")
    lines.append("请输出 JSON。")
    return "\n".join(lines)


def validate_revision(answer, refs):
    if not answer or "依据：" not in answer:
        return False, "missing_yiju"
    for law, art in extract_citations(answer):
        if not any(citation_matches(law, art, ref, {}) for ref in refs):
            return False, f"citation_not_in_refs:{law}{art}"
    for phrase in BANNED:
        if phrase in answer:
            return False, f"banned:{phrase}"
    if len(answer) > 460 or len(answer) < 100:
        return False, "answer_length"
    return True, "ok"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--out", default=OUT_PATH)
    parser.add_argument("--report", default=REPORT_PATH)
    args = parser.parse_args()
    out_path = args.out
    report_path = args.report

    samples = json.load(open(QA_PATH, encoding="utf-8"))
    cases = json.load(open(CASES_PATH, encoding="utf-8"))
    case_map = {c["case_id"] + "|" + c["source_file"]: c for c in cases}
    if args.case:
        samples = [s for s in samples if args.case in s["source_file"] or args.case == s["case_id"]]
    else:
        samples = samples[args.start:]
        if args.limit:
            samples = samples[: args.limit]

    existing = {}
    if os.path.isfile(out_path):
        for item in json.load(open(out_path, encoding="utf-8")):
            existing[item["case_id"] + "|" + item["source_file"] + "|" + item["meta"].get("variant", "")] = item

    reports = []
    for idx, sample in enumerate(samples, 1):
        key = sample["case_id"] + "|" + sample["source_file"]
        case = case_map.get(key, {})
        prompt = build_prompt(sample, case)
        try:
            result = chat_json(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=1800,
            )
            consistent = bool(result.get("consistent", False))
            severity = str(result.get("severity", "minor"))
            revised = str(result.get("revised_answer", "")).strip()
            issues = result.get("issues", []) or []
            final_answer = sample["answer"]
            status = "audited_ok"
            if revised and (not consistent or severity == "major"):
                ok, reason = validate_revision(revised, sample.get("reference", []))
                if ok:
                    final_answer = revised
                    status = "audited_fixed"
                else:
                    status = "manual_review"
                    issues = list(issues) + [reason]
            elif not consistent:
                status = "manual_review"
            out = dict(sample)
            out["answer"] = final_answer
            out["audit"] = {
                "consistent": consistent,
                "severity": severity,
                "issues": issues,
                "status": status,
                "original_answer": sample["answer"] if final_answer != sample["answer"] else "",
            }
            out["meta"] = dict(out.get("meta", {}))
            out["meta"]["review_status"] = status
            existing[sample["case_id"] + "|" + sample["source_file"] + "|" + sample["meta"].get("variant", "")] = out
            reports.append({"case_id": sample["case_id"], "variant": sample["meta"].get("variant"), "status": status, "severity": severity, "issues": issues})
            print(f"[{idx}/{len(samples)}] {status} {sample['case_id']} {sample['meta'].get('variant')} {severity}")
        except Exception as exc:
            reports.append({"case_id": sample["case_id"], "variant": sample["meta"].get("variant"), "status": "error", "error": repr(exc)})
            print(f"[{idx}/{len(samples)}] ERROR {sample['case_id']} {exc}")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(list(existing.values()), f, ensure_ascii=False, indent=2)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(reports, f, ensure_ascii=False, indent=2)

    print("done", len(reports))


if __name__ == "__main__":
    main()
