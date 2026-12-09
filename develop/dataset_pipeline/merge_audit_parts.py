import glob
import json
import os
from collections import Counter

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(PROJECT_ROOT, "develop", "resources")
OUT = os.path.join(RES, "audited_qa_v2.json")
REPORT = os.path.join(RES, "audit_v2_report.json")


def main():
    merged = {}
    reports = []
    for path in sorted(glob.glob(os.path.join(RES, "audited_qa_v2_audit_p*.json"))):
        for item in json.load(open(path, encoding="utf-8")):
            key = item["case_id"] + "|" + item["source_file"] + "|" + item["meta"].get("variant", "")
            merged[key] = item
    for path in sorted(glob.glob(os.path.join(RES, "audit_v2_report_p*.json"))):
        reports.extend(json.load(open(path, encoding="utf-8")))
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(list(merged.values()), f, ensure_ascii=False, indent=2)
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump(reports, f, ensure_ascii=False, indent=2)
    status = Counter(r.get("status") for r in reports)
    severity = Counter(r.get("severity") for r in reports)
    print("samples", len(merged))
    print("status", dict(status))
    print("severity", dict(severity))
    for r in reports:
        if r.get("status") in ("manual_review", "error"):
            print("REVIEW", r.get("case_id"), r.get("variant"), r.get("status"), r.get("issues") or r.get("error"))


if __name__ == "__main__":
    main()
