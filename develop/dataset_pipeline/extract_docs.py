import json
import os
import re
import shutil
import subprocess
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SOURCE_DIR = os.path.join(PROJECT_ROOT, "训练数据")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "develop", "resources", "case_raw")

SOFFICE_CANDIDATES = [
    shutil.which("soffice"),
    r"C:\Program Files\LibreOffice\program\soffice.exe",
    r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
    "/usr/bin/soffice",
    "/usr/local/bin/soffice",
]


def find_soffice():
    for path in SOFFICE_CANDIDATES:
        if path and os.path.isfile(path):
            return path
    raise SystemExit("未找到 LibreOffice soffice，可安装后重试，或改用 Word COM 方案")


def safe_stem(filename):
    return re.sub(r"[\\/:*?\"<>|]", "_", os.path.splitext(filename)[0])


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    soffice = find_soffice()
    files = sorted(f for f in os.listdir(SOURCE_DIR) if f.lower().endswith(".doc"))
    if not files:
        raise SystemExit(f"未找到 .doc 文件: {SOURCE_DIR}")

    for f in os.listdir(OUTPUT_DIR):
        if f.lower().endswith(".txt"):
            os.remove(os.path.join(OUTPUT_DIR, f))

    batch_size = 20
    failures = []
    for start in range(0, len(files), batch_size):
        batch = files[start:start + batch_size]
        cmd = [
            soffice,
            "--headless",
            "--norestore",
            "--convert-to",
            "txt:Text (encoded):UTF8",
            "--outdir",
            OUTPUT_DIR,
        ] + [os.path.join(SOURCE_DIR, name) for name in batch]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        print(f"[batch {start + 1}-{start + len(batch)}] rc={proc.returncode}")
        if proc.returncode != 0:
            failures.append({"batch": batch, "stderr": proc.stderr[-2000:]})

    index = []
    for name in files:
        stem = safe_stem(name)
        txt = os.path.join(OUTPUT_DIR, stem + ".txt")
        if not os.path.isfile(txt):
            failures.append({"source_file": name, "error": "no_output"})
            continue
        with open(txt, "r", encoding="utf-8") as f:
            text = f.read()
        m = re.search(r"\(([^()]+)\)\s*$", stem)
        index.append(
            {
                "case_id": m.group(1) if m else stem,
                "source_file": name,
                "text_file": os.path.basename(txt),
                "chars": len(text),
            }
        )

    with open(os.path.join(OUTPUT_DIR, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUTPUT_DIR, "failures.json"), "w", encoding="utf-8") as f:
        json.dump(failures, f, ensure_ascii=False, indent=2)

    print(f"完成: {len(index)}/{len(files)} 成功, {len(failures)} 失败")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
