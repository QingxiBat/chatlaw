import glob
import json
import os
from collections import defaultdict

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(PROJECT_ROOT, "develop", "resources")
CASES = os.path.join(RES, "cases_structured.json")
OUT = os.path.join(RES, "generated_qa_v2.json")


def main():
    cases = json.load(open(CASES, encoding="utf-8"))
    expected = {c["case_id"] + "|" + c["source_file"]: c for c in cases}
    merged = {}
    duplicates = 0
    for path in sorted(glob.glob(os.path.join(RES, "generated_qa_v2_flash_p*.json"))):
        for item in json.load(open(path, encoding="utf-8")):
            key = item["case_id"] + "|" + item["source_file"] + "|" + item["meta"].get("variant", "")
            if key in merged:
                duplicates += 1
            merged[key] = item
    by_case = defaultdict(set)
    for item in merged.values():
        by_case[item["case_id"] + "|" + item["source_file"]].add(item["meta"].get("variant"))
    missing_cases = []
    missing_variants = []
    for key, case in expected.items():
        variants = by_case.get(key, set())
        if not variants:
            missing_cases.append({"case_id": case["case_id"], "source_file": case["source_file"], "title": case["title"]})
        elif variants != {"core", "evidence", "risk"}:
            missing_variants.append({"case_id": case["case_id"], "source_file": case["source_file"], "have": sorted(variants)})
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(list(merged.values()), f, ensure_ascii=False, indent=2)
    print("samples", len(merged), "duplicates", duplicates)
    print("missing_cases", len(missing_cases))
    for x in missing_cases:
        print("  MISSING", x["case_id"], x["title"][:30])
    print("missing_variants", len(missing_variants))
    for x in missing_variants:
        print("  PARTIAL", x["case_id"], x["have"])
    if missing_cases or missing_variants:
        with open(os.path.join(RES, "v2_missing.json"), "w", encoding="utf-8") as f:
            json.dump({"missing_cases": missing_cases, "missing_variants": missing_variants}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
