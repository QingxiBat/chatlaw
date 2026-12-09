import json
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REF_PATH = os.path.join(PROJECT_ROOT, "develop", "resources", "resolved_refs.json")
OUT_PATH = os.path.join(PROJECT_ROOT, "develop", "resources", "review_oldlaw.txt")


def main():
    records = json.load(open(REF_PATH, encoding="utf-8"))
    lines = []
    for x in records:
        if not x.get("needs_review"):
            continue
        lines.append("=" * 80)
        lines.append(x.get("title", "") or x.get("source_file", ""))
        lines.append("mapping: " + (x.get("mapping_note", "") or "")[:220])
        lines.append("selected:")
        for s in x.get("selected", []):
            lines.append(
                "  - {law} {art} | {reason} | {content}".format(
                    law=s["law_name_norm"],
                    art=s["article"],
                    reason=(s.get("reason", "") or "")[:60],
                    content=(s.get("content", "") or "")[:90],
                )
            )
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("wrote", len(lines), "lines", OUT_PATH)


if __name__ == "__main__":
    main()
