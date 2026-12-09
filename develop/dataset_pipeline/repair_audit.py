import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from audit_qa_v2 import SYSTEM_PROMPT, build_prompt, validate_revision
from deepseek_client import chat_json

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(PROJECT_ROOT, "develop", "resources")
QA = os.path.join(RES, "generated_qa_v2.json")
AUDITED = os.path.join(RES, "audited_qa_v2.json")
REPORT = os.path.join(RES, "audit_v2_report.json")
CASES = os.path.join(RES, "cases_structured.json")
OUT = os.path.join(RES, "audited_qa_v2_repaired.json")

REPAIR_PROMPT = """你是法律审校专家。下面这条助手回答存在以下问题：
{issues}

请根据【最终生效裁判/调解结果】【裁判规则/要旨】【参考法条】重写回答，要求：
1. 只使用参考法条中的条文，引用必须在参考法条范围内；
2. 不得编造具体金额、刑期、裁判结果或调解结果；材料没有写的，不要写具体数字；
3. 不得把本案当事人的生效结果直接套用到用户身上，应使用“能否认定需结合证据”“通常需要结合……”等条件式表述；
4. 以结论或建议开头，然后说明理由；如果有引用，结尾写“依据：《法律名》第X条。”；如果没有引用，必须包含“未检索到直接对应法条”，且不要写“依据：”；
5. 不得出现“本院认为/判决如下/原告/被告/上诉人/再审申请人”等判词式表述；
6. 不超过 420 字。
只输出 JSON：{{"answer":"..."}}"""


def main():
    samples = json.load(open(QA, encoding="utf-8"))
    audited = {x["case_id"] + "|" + x["source_file"] + "|" + x["meta"].get("variant", ""): x for x in json.load(open(OUT, encoding="utf-8"))}
    reports = json.load(open(REPORT, encoding="utf-8"))
    cases = json.load(open(CASES, encoding="utf-8"))
    case_map = {c["case_id"] + "|" + c["source_file"]: c for c in cases}
    sample_map = {s["case_id"] + "|" + s["source_file"] + "|" + s["meta"].get("variant", ""): s for s in samples}
    targets = []
    seen = set()
    for r in reports:
        if r.get("status") not in ("error", "manual_review"):
            continue
        sample = next((s for s in samples if s["case_id"] == r["case_id"] and s["meta"].get("variant") == r.get("variant")), None)
        if not sample:
            continue
        skey = sample["case_id"] + "|" + sample["source_file"] + "|" + sample["meta"].get("variant", "")
        if skey in seen:
            continue
        status = audited.get(skey, {}).get("meta", {}).get("review_status")
        if status in ("repaired_audit", "repaired_manual"):
            continue
        seen.add(skey)
        targets.append((sample, r, case_map.get(sample["case_id"] + "|" + sample["source_file"], {})))

    print("targets", len(targets))

    def task(item):
        sample, report, case = item
        refs = sample.get("reference", [])
        try:
            if report.get("status") == "error":
                prompt = build_prompt(sample, case)
                result = chat_json(
                    [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
                    temperature=0.1,
                    max_tokens=1800,
                )
                answer = str(result.get("revised_answer", "")).strip() if not result.get("consistent") else sample["answer"]
                if not answer:
                    answer = sample["answer"]
                ok, reason = validate_revision(answer, refs)
                if ok:
                    return sample, answer, "repaired_audit", report.get("issues", [])
            issues = "; ".join(report.get("issues", []) or [])
            prompt = build_prompt(sample, case) + "\n\n【审校发现的问题】" + issues
            result = chat_json(
                [{"role": "system", "content": REPAIR_PROMPT.format(issues=issues)}, {"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=1800,
            )
            answer = str(result.get("answer", "")).strip()
            ok, reason = validate_revision(answer, refs)
            if ok:
                return sample, answer, "repaired_manual", report.get("issues", [])
            return sample, sample["answer"], "manual_review", list(report.get("issues", [])) + [reason]
        except Exception as exc:
            return sample, sample["answer"], "error", [repr(exc)]

    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(task, item) for item in targets]
        for fut in as_completed(futures):
            sample, answer, status, issues = fut.result()
            out = dict(sample)
            out["answer"] = answer
            out["meta"] = dict(out.get("meta", {}))
            out["meta"]["review_status"] = status
            out["audit"] = {"status": status, "issues": issues, "original_answer": sample["answer"] if answer != sample["answer"] else ""}
            key = out["case_id"] + "|" + out["source_file"] + "|" + out["meta"].get("variant", "")
            audited[key] = out
            results.append({"case_id": out["case_id"], "variant": out["meta"].get("variant"), "status": status, "issues": issues})
            print(status, out["case_id"], out["meta"].get("variant"))

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(list(audited.values()), f, ensure_ascii=False, indent=2)
    print("total", len(audited))
    for r in results:
        if r["status"] != "repaired_audit" and r["status"] != "repaired_manual":
            print("STILL", r)


if __name__ == "__main__":
    main()
