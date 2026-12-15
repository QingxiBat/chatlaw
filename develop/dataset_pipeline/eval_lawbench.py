import argparse
import csv
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)
RESOURCES = os.path.join(PROJECT_ROOT, "chatlaw", "resources")
LAWBENCH_DIR = os.path.join(PROJECT_ROOT, "develop", "resources", "LawBench")
OUT_ROOT = os.path.join(PROJECT_ROOT, "develop", "resources", "eval_20261215", "lawbench")

TASKS = [
    "1-1", "1-2",
    "2-1", "2-2", "2-3", "2-4", "2-5", "2-6", "2-7", "2-8", "2-9", "2-10",
    "3-1", "3-2", "3-3", "3-4", "3-5", "3-6", "3-7", "3-8",
]
CATEGORIES = {
    "category_1": ["1-1", "1-2"],
    "category_2": ["2-1", "2-2", "2-3", "2-4", "2-5", "2-6", "2-7", "2-8", "2-9", "2-10"],
    "category_3": ["3-1", "3-2", "3-3", "3-4", "3-5", "3-6", "3-7", "3-8"],
}
MAX_NEW_TOKENS = {
    "1-1": 256, "1-2": 48,
    "2-1": 128, "2-2": 32, "2-3": 48, "2-4": 24, "2-5": 48, "2-6": 128,
    "2-7": 128, "2-8": 32, "2-9": 48, "2-10": 48,
    "3-1": 64, "3-2": 192, "3-3": 48, "3-4": 32, "3-5": 32, "3-6": 32,
    "3-7": 32, "3-8": 256,
}
PRESETS = {
    "openi": {
        "base": os.path.join(RESOURCES, "llm_base_backup"),
        "adapter": None,
    },
    "v2": {
        "base": os.path.join(RESOURCES, "llm"),
        "adapter": None,
    },
    "v2-lora": {
        "base": os.path.join(RESOURCES, "llm_base_backup"),
        "adapter": os.path.join(PROJECT_ROOT, "models", "chatlaw-lora-v2"),
    },
}


def ensure_ascii(text):
    return str(text or "")


def build_prompts(samples):
    prompts = []
    for example in samples:
        instruction = ensure_ascii(example.get("instruction", ""))
        question = ensure_ascii(example.get("question", ""))
        prompts.append(instruction + "\n" + question)
    return prompts


def generate_batch(tokenizer, model, prompts, max_new_tokens):
    messages = [[{"role": "user", "content": p}] for p in prompts]
    texts = [
        tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        for m in messages
    ]
    encoded = tokenizer(texts, return_tensors="pt", padding=True, truncation=False)
    encoded = {k: v.to(model.device) for k, v in encoded.items()}
    width = encoded["input_ids"].shape[1]
    with torch.inference_mode():
        output = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    generated = output[:, width:]
    return [
        tokenizer.decode(row, skip_special_tokens=True).strip()
        for row in generated
    ]


def generate_batch_safe(tokenizer, model, prompts, max_new_tokens):
    try:
        return generate_batch(tokenizer, model, prompts, max_new_tokens)
    except torch.cuda.OutOfMemoryError:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if len(prompts) == 1:
            raise
        mid = len(prompts) // 2
        return generate_batch_safe(
            tokenizer, model, prompts[:mid], max_new_tokens
        ) + generate_batch_safe(
            tokenizer, model, prompts[mid:], max_new_tokens
        )


def select_indices(task, limit, seed, max_prompt_chars):
    zero_dir = os.path.join(LAWBENCH_DIR, "data", "zero_shot")
    data = json.load(open(os.path.join(zero_dir, f"{task}.json"), encoding="utf-8"))
    if max_prompt_chars:
        eligible = [
            i
            for i, x in enumerate(data)
            if len(x.get("instruction", "")) + 1 + len(x.get("question", "")) <= max_prompt_chars
        ]
    else:
        eligible = list(range(len(data)))
    if not limit or limit >= len(eligible):
        return eligible
    rng = random.Random(f"{seed}:{task}")
    return sorted(rng.sample(eligible, limit))


def generate_mode(tokenizer, model, mode, tasks, limit, seed, batch_size, max_prompt_chars, out_dir):
    mode_dir = os.path.join(LAWBENCH_DIR, "data", mode)
    predictions_dir = os.path.join(out_dir, "predictions", mode, model_name)
    os.makedirs(predictions_dir, exist_ok=True)
    meta = {
        "mode": mode,
        "model": model_name,
        "limit_per_task": limit,
        "seed": seed,
        "max_prompt_chars": max_prompt_chars,
        "batch_size": batch_size,
        "tasks": {},
    }
    started = time.perf_counter()
    for task in tasks:
        data = json.load(open(os.path.join(mode_dir, f"{task}.json"), encoding="utf-8"))
        idxs = select_indices(task, limit, seed, max_prompt_chars)
        samples = [data[i] for i in idxs]
        prompts = build_prompts(samples)
        max_new = MAX_NEW_TOKENS[task]
        answers = []
        task_start = time.perf_counter()
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start: start + batch_size]
            batch_answers = generate_batch_safe(tokenizer, model, batch_prompts, max_new)
            answers.extend(batch_answers)
            print(f"[{mode}] {task} {min(start + batch_size, len(prompts))}/{len(prompts)}", flush=True)
        task_seconds = time.perf_counter() - task_start
        pred_dict = {}
        for j, (sample, prompt, answer) in enumerate(zip(samples, prompts, answers)):
            pred_dict[str(j)] = {
                "origin_prompt": [{"role": "HUMAN", "prompt": prompt}],
                "prediction": answer,
                "refr": sample.get("answer", ""),
            }
        with open(os.path.join(predictions_dir, f"{task}.json"), "w", encoding="utf-8") as f:
            json.dump(pred_dict, f, ensure_ascii=False, indent=2)
        meta["tasks"][task] = {
            "n": len(samples),
            "max_new_tokens": max_new,
            "seconds": round(task_seconds, 2),
            "indices": idxs,
            "avg_answer_chars": round(
                sum(len(a) for a in answers) / max(1, len(answers)), 1
            ),
        }
        print(
            f"[{mode}] {task} done n={len(samples)} max_new={max_new} {task_seconds:.1f}s",
            flush=True,
        )
    meta["total_seconds"] = round(time.perf_counter() - started, 2)
    with open(os.path.join(out_dir, f"meta_{mode}.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def make_python3_shim():
    shim_dir = os.path.join(tempfile.gettempdir(), "lawbench_py3_shim")
    os.makedirs(shim_dir, exist_ok=True)
    shim = os.path.join(shim_dir, "python3.bat")
    exe = sys.executable
    content = f'@echo off\r\n"{exe}" %*\r\n'
    with open(shim, "w", encoding="ascii", newline="") as f:
        f.write(content)
    return shim_dir


def ensure_lawbench_windows_compat():
    parallel_py = os.path.join(
        LAWBENCH_DIR, "evaluation", "utils", "parallel_to_m2.py"
    )
    if not os.path.isfile(parallel_py):
        return
    with open(parallel_py, encoding="utf-8") as f:
        text = f.read()
    patched = text.replace("@timeout_decorator.timeout(10)\n", "")
    if patched != text:
        with open(parallel_py, "w", encoding="utf-8", newline="") as f:
            f.write(patched)
        print("[Patch] 已移除 parallel_to_m2.py 的 SIGALRM 超时装饰器（Windows 兼容）", flush=True)


def run_official_eval(pred_root, out_csv):
    ensure_lawbench_windows_compat()
    evaluation_dir = os.path.join(LAWBENCH_DIR, "evaluation")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    shim_dir = make_python3_shim()
    env = os.environ.copy()
    env["PATH"] = shim_dir + os.pathsep + env.get("PATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    cmd = [
        sys.executable,
        "main.py",
        "-i",
        os.path.abspath(pred_root),
        "-o",
        os.path.abspath(out_csv),
    ]
    print("[Eval]", " ".join(cmd), flush=True)
    result = subprocess.run(
        cmd,
        cwd=evaluation_dir,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    print(result.stdout[-4000:], flush=True)
    if result.stderr:
        print(result.stderr[-4000:], file=sys.stderr, flush=True)
    if result.returncode != 0:
        raise RuntimeError(f"LawBench official evaluation failed: {result.returncode}")


def read_results_csv(path):
    scores = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            scores[row["task"]] = {
                "score": float(row["score"]),
                "abstention_rate": float(row.get("abstention_rate", 0) or 0),
            }
    return scores


def summarize_results(out_dir):
    summary = {"model": model_name, "modes": {}, "categories": {}, "combined": {}}
    task_scores_by_mode = {}
    for mode in ("zero_shot", "one_shot"):
        csv_path = os.path.join(out_dir, "results", f"{mode}_results.csv")
        if not os.path.isfile(csv_path):
            continue
        scores = read_results_csv(csv_path)
        task_scores_by_mode[mode] = scores
        cat_scores = {}
        for cat, task_list in CATEGORIES.items():
            available = [scores[t]["score"] for t in task_list if t in scores]
            cat_scores[cat] = round(statistics.mean(available), 4) if available else None
        overall_macro = round(
            statistics.mean([v for v in cat_scores.values() if v is not None]), 4
        )
        task_avg = round(
            statistics.mean(v["score"] for v in scores.values()), 4
        )
        summary["modes"][mode] = {
            "tasks": scores,
            "categories": cat_scores,
            "category_macro_average": overall_macro,
            "task_macro_average": task_avg,
        }
        for cat, value in cat_scores.items():
            summary["categories"].setdefault(cat, {})[mode] = value
    if "zero_shot" in task_scores_by_mode and "one_shot" in task_scores_by_mode:
        for cat in CATEGORIES:
            vals = [
                summary["modes"][m]["categories"][cat]
                for m in ("zero_shot", "one_shot")
                if summary["modes"][m]["categories"].get(cat) is not None
            ]
            summary["combined"][cat] = round(statistics.mean(vals), 4) if vals else None
        cat_avg = rounded_mean([v for v in summary["combined"].values() if v is not None])
        task_scores = {}
        for mode in ("zero_shot", "one_shot"):
            for task, item in task_scores_by_mode[mode].items():
                task_scores.setdefault(task, []).append(item["score"])
        summary["combined"]["category_macro_average"] = cat_avg
        summary["combined"]["task_macro_average"] = rounded_mean(
            [statistics.mean(v) for v in task_scores.values()]
        )
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def rounded_mean(values):
    return round(statistics.mean(values), 4) if values else None


def main():
    global model_name
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=sorted(PRESETS), default="v2")
    parser.add_argument("--base", default=None)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--no-adapter", action="store_true")
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--out-root", default=OUT_ROOT)
    parser.add_argument("--limit-per-task", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-prompt-chars", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--mode", choices=["zero_shot", "one_shot", "both"], default="both")
    parser.add_argument("--skip-generate", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    preset = PRESETS[args.preset]
    base_dir = args.base or preset["base"]
    adapter_dir = None if args.no_adapter else (args.adapter or preset["adapter"])
    model_name = args.model_name or (
        f"{os.path.basename(adapter_dir)}-on-{os.path.basename(base_dir)}"
        if adapter_dir
        else os.path.basename(base_dir)
    )
    tasks = args.tasks or TASKS
    if not os.path.exists(LAWBENCH_DIR):
        raise SystemExit(
            "LawBench 未下载。请先克隆 https://github.com/open-compass/LawBench.git 到 "
            f"{LAWBENCH_DIR}"
        )
    out_dir = os.path.join(args.out_root, model_name)
    os.makedirs(out_dir, exist_ok=True)
    modes = ["zero_shot", "one_shot"] if args.mode == "both" else [args.mode]

    if not args.skip_generate:
        print(f"[Model] name={model_name} base={base_dir} adapter={adapter_dir}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(
            os.path.join(RESOURCES, "tokenizer"), local_files_only=True
        )
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        model = AutoModelForCausalLM.from_pretrained(
            base_dir,
            dtype=torch.bfloat16,
            device_map="auto",
            local_files_only=True,
        )
        model.eval()
        if adapter_dir:
            model = PeftModel.from_pretrained(model, adapter_dir)
            model.eval()
        model.generation_config.do_sample = False
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None
        gpu_after_load = None
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            gpu_after_load = round(torch.cuda.memory_allocated() / 1024 ** 3, 2)
            print(f"[GPU] after_load={gpu_after_load}GB", flush=True)
        for mode in modes:
            generate_mode(
                tokenizer, model, mode, tasks, args.limit_per_task, args.seed,
                args.batch_size, args.max_prompt_chars, out_dir
            )
        if torch.cuda.is_available():
            peak = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)
            reserved = round(torch.cuda.max_memory_reserved() / 1024 ** 3, 2)
            print(f"[GPU] peak_allocated={peak}GB peak_reserved={reserved}GB", flush=True)
            for mode in modes:
                meta_path = os.path.join(out_dir, f"meta_{mode}.json")
                meta = json.load(open(meta_path, encoding="utf-8"))
                meta["gpu_after_load_gb"] = gpu_after_load
                meta["gpu_peak_allocated_gb"] = peak
                meta["gpu_peak_reserved_gb"] = reserved
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump(meta, f, ensure_ascii=False, indent=2)
        del model
        torch.cuda.empty_cache()

    if not args.skip_eval:
        for mode in modes:
            pred_root = os.path.join(out_dir, "predictions", mode)
            out_csv = os.path.join(out_dir, "results", f"{mode}_results.csv")
            run_official_eval(pred_root, out_csv)
    summarize_results(out_dir)


if __name__ == "__main__":
    main()
