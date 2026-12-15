import base64
import html
import io
import json
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EVAL_DIR = os.path.join(PROJECT_ROOT, "develop", "resources", "eval_20261215")
LB_DIR = os.path.join(EVAL_DIR, "lawbench")
OUT_HTML = os.path.join(PROJECT_ROOT, "docs", "eval_v2_vs_openi.html")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

COLORS = {
    "openi": "#4C72B0",
    "v2": "#DD8452",
    "paper_qwen": "#8C8C8C",
    "paper_qwen_rag": "#B0B0B0",
    "paper_openi": "#8172B3",
    "paper_openi_rag": "#CCB974",
}

TASK_NAMES = {
    "1-1": "法条背诵",
    "1-2": "知识问答",
    "2-1": "文书校对",
    "2-2": "争议焦点识别",
    "2-3": "婚姻纠纷鉴定",
    "2-4": "咨询主题识别",
    "2-5": "阅读理解",
    "2-6": "命名实体识别",
    "2-7": "舆情摘要",
    "2-8": "论辩挖掘",
    "2-9": "事件检测",
    "2-10": "触发词提取",
    "3-1": "法条预测（事实）",
    "3-2": "法条预测（场景）",
    "3-3": "罪名预测",
    "3-4": "刑期预测（无法条）",
    "3-5": "刑期预测（含法条）",
    "3-6": "案例分析",
    "3-7": "犯罪金额计算",
    "3-8": "法律咨询",
}

PAPER_VALIDATION = {
    "官方 Qwen3-4B-Instruct": {"F1": 0.344, "ROUGE-L": 0.249, "引用准确率": 0.090},
    "官方 Qwen3-4B-Instruct + RAG": {"F1": 0.461, "ROUGE-L": 0.339, "引用准确率": 0.354},
    "OpenI 法律 Instruct": {"F1": 0.520, "ROUGE-L": 0.369, "引用准确率": 0.225},
    "OpenI 法律 Instruct + RAG": {"F1": 0.574, "ROUGE-L": 0.446, "引用准确率": 0.374},
}

PAPER_LAWBENCH = {
    "官方 Qwen3-4B-Instruct（无RAG）": {"一类": 0.389, "二类": 0.451, "三类": 0.573, "综合": 0.471},
    "官方 Qwen3-4B-Instruct + RAG": {"一类": 0.734, "二类": 0.549, "三类": 0.587, "综合": 0.623},
    "论文 OpenI 微调模型（无RAG）": {"一类": 0.326, "二类": 0.422, "三类": 0.478, "综合": 0.408},
    "论文 OpenI 微调模型 + RAG": {"一类": 0.578, "二类": 0.386, "三类": 0.505, "综合": 0.489},
}


def load_results():
    rag = {
        "openi": json.load(open(os.path.join(EVAL_DIR, "rag_eval_openi_full94.json"), encoding="utf-8")),
        "v2": json.load(open(os.path.join(EVAL_DIR, "rag_eval_v2_full94.json"), encoding="utf-8")),
    }
    lb = {
        "openi": json.load(open(os.path.join(LB_DIR, "openi-legal-instruct", "summary.json"), encoding="utf-8")),
        "v2": json.load(open(os.path.join(LB_DIR, "chatlaw-v2", "summary.json"), encoding="utf-8")),
    }
    return rag, lb


def fig_to_base64(fig):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def add_bar_labels(ax, bars, fmt="{:.1f}%", fontsize=8):
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            fmt.format(height),
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
        )


def chart_rag_overall(rag):
    s_openi = rag["openi"]["summary"]["overall"]
    s_v2 = rag["v2"]["summary"]["overall"]
    labels = ["无守卫通过率", "引用守卫后通过率", "原始引用落地率"]
    openi_vals = [s_openi["raw_pass_rate"] * 100, s_openi["guarded_pass_rate"] * 100, s_openi["raw_citation_rate"] * 100]
    v2_vals = [s_v2["raw_pass_rate"] * 100, s_v2["guarded_pass_rate"] * 100, s_v2["raw_citation_rate"] * 100]
    x = range(len(labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(9, 4.6))
    b1 = ax.bar([i - width / 2 for i in x], openi_vals, width, label="OpenI 法律 Instruct（训练前基座）", color=COLORS["openi"])
    b2 = ax.bar([i + width / 2 for i in x], v2_vals, width, label="v2", color=COLORS["v2"])
    add_bar_labels(ax, b1)
    add_bar_labels(ax, b2)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 115)
    ax.set_ylabel("百分比 (%)")
    ax.set_title("项目 RAG 流程：全量 94 条测试集（贪心，max_new_tokens=512）")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    return fig_to_base64(fig)


def chart_rag_by_type(rag):
    types = ["case", "non_legal", "no_law"]
    names = ["案例类\n(86条)", "非法律问题\n(5条)", "未检索到法条\n(3条)"]
    s = {
        "openi": rag["openi"]["summary"],
        "v2": rag["v2"]["summary"],
    }
    series = [
        ("OpenI 无守卫", COLORS["openi"], 0.28, "raw_pass_rate", "openi"),
        ("OpenI + 守卫", "#8FB2D9", 0.28, "guarded_pass_rate", "openi"),
        ("v2 无守卫", COLORS["v2"], 0.28, "raw_pass_rate", "v2"),
        ("v2 + 守卫", "#F2B48C", 0.28, "guarded_pass_rate", "v2"),
    ]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x_base = range(len(types))
    width = 0.2
    for idx, (label, color, _, key, model) in enumerate(series):
        vals = [s[model][t][key] * 100 for t in types]
        offset = (idx - 1.5) * width
        bars = ax.bar([i + offset for i in x_base], vals, width, label=label, color=color)
        add_bar_labels(ax, bars, fontsize=7)
    ax.set_xticks(list(x_base))
    ax.set_xticklabels(names)
    ax.set_ylim(0, 115)
    ax.set_ylabel("通过率 (%)")
    ax.set_title("项目 RAG 流程：分样本类型通过率")
    ax.legend(frameon=False, ncol=2, loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    return fig_to_base64(fig)


def chart_rag_efficiency(rag):
    s_openi = rag["openi"]["summary"]["overall"]
    s_v2 = rag["v2"]["summary"]["overall"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    data = [
        ("平均生成耗时 (秒)", [s_openi["avg_generation_seconds"], s_v2["avg_generation_seconds"]], "{:.2f}s"),
        ("平均输出 tokens", [s_openi["avg_output_tokens"], s_v2["avg_output_tokens"]], "{:.1f}"),
    ]
    for ax, (title, vals, fmt) in zip(axes, data):
        bars = ax.bar(["OpenI", "v2"], vals, color=[COLORS["openi"], COLORS["v2"]], width=0.55)
        add_bar_labels(ax, bars, fmt=fmt, fontsize=10)
        ax.set_title(title)
        ax.set_ylim(0, max(vals) * 1.22)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("项目 RAG 流程：生成效率对比", y=1.02)
    return fig_to_base64(fig)


def chart_lawbench_local(lb):
    cats = ["category_1", "category_2", "category_3"]
    names = ["一类：法律知识记忆", "二类：法律知识理解", "三类：法律知识应用", "综合（三类等权）"]
    openi_vals = [lb["openi"]["combined"][c] for c in cats] + [lb["openi"]["combined"]["category_macro_average"]]
    v2_vals = [lb["v2"]["combined"][c] for c in cats] + [lb["v2"]["combined"]["category_macro_average"]]
    x = range(len(names))
    width = 0.34
    fig, ax = plt.subplots(figsize=(9, 4.6))
    b1 = ax.bar([i - width / 2 for i in x], openi_vals, width, label="OpenI 法律 Instruct", color=COLORS["openi"])
    b2 = ax.bar([i + width / 2 for i in x], v2_vals, width, label="v2", color=COLORS["v2"])
    add_bar_labels(ax, b1, fmt="{:.3f}", fontsize=9)
    add_bar_labels(ax, b2, fmt="{:.3f}", fontsize=9)
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("得分")
    ax.set_title("LawBench 本轮同子集对比（20任务×50条，seed=42，zero/one-shot 平均）")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    return fig_to_base64(fig)


def chart_lawbench_task_delta(lb):
    tasks = list(TASK_NAMES.keys())
    deltas = []
    for task in tasks:
        openi = statistics.mean(
            lb["openi"]["modes"][mode]["tasks"][task]["score"] for mode in ("zero_shot", "one_shot")
        )
        v2 = statistics.mean(
            lb["v2"]["modes"][mode]["tasks"][task]["score"] for mode in ("zero_shot", "one_shot")
        )
        deltas.append((task, v2 - openi))
    deltas.sort(key=lambda item: item[1])
    labels = [f"{task} {TASK_NAMES[task]}" for task, _ in deltas]
    vals = [delta for _, delta in deltas]
    colors = ["#C44E52" if v < 0 else "#55A868" for v in vals]
    fig, ax = plt.subplots(figsize=(9, 7))
    bars = ax.barh(labels, vals, color=colors)
    ax.axvline(0, color="#333333", linewidth=0.8)
    for bar, val in zip(bars, vals):
        x = val + (0.003 if val >= 0 else -0.003)
        ha = "left" if val >= 0 else "right"
        ax.annotate(f"{val:+.3f}", xy=(x, bar.get_y() + bar.get_height() / 2), va="center", ha=ha, fontsize=8)
    ax.set_xlabel("v2 − OpenI 得分差（正= v2 更好）")
    ax.set_title("LawBench 20 个任务：v2 相对 OpenI 的分差")
    ax.set_xlim(min(vals) * 1.35, max(vals) * 1.35)
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    return fig_to_base64(fig)


def chart_lawbench_paper():
    names = ["一类：法律知识记忆", "二类：法律知识理解", "三类：法律知识应用", "综合（三类等权）"]
    keys = ["一类", "二类", "三类", "综合"]
    configs = list(PAPER_LAWBENCH.keys())
    colors = [COLORS["paper_qwen"], COLORS["paper_qwen_rag"], COLORS["paper_openi"], COLORS["paper_openi_rag"]]
    x = range(len(keys))
    width = 0.2
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for idx, (name, color) in enumerate(zip(configs, colors)):
        vals = [PAPER_LAWBENCH[name][k] for k in keys]
        offset = (idx - 1.5) * width
        bars = ax.bar([i + offset for i in x], vals, width, label=name, color=color)
        add_bar_labels(ax, bars, fmt="{:.3f}", fontsize=6.5)
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("得分")
    ax.set_title("论文 LawBench 基线（官方全量设置；口径与本轮不同，仅作趋势参考）")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    return fig_to_base64(fig)


def chart_paper_validation():
    metrics = ["F1", "ROUGE-L", "引用准确率"]
    configs = list(PAPER_VALIDATION.keys())
    colors = [COLORS["paper_qwen"], COLORS["paper_qwen_rag"], COLORS["paper_openi"], COLORS["paper_openi_rag"]]
    x = range(len(metrics))
    width = 0.2
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for idx, (name, color) in enumerate(zip(configs, colors)):
        vals = [PAPER_VALIDATION[name][m] for m in metrics]
        offset = (idx - 1.5) * width
        bars = ax.bar([i + offset for i in x], vals, width, label=name, color=color)
        add_bar_labels(ax, bars, fmt="{:.3f}", fontsize=7)
    ax.set_xticks(list(x))
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 0.7)
    ax.set_ylabel("得分")
    ax.set_title("论文表 4-1：项目验证集指标（官方 Qwen3-4B-Instruct 数据来自论文）")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    return fig_to_base64(fig)


def pct(value):
    return f"{value * 100:.1f}%"


def build_html(rag, lb):
    cards = [
        ("RAG 无守卫通过率", f"{pct(rag['v2']['summary']['overall']['raw_pass_rate'])}", f"OpenI: {pct(rag['openi']['summary']['overall']['raw_pass_rate'])}", COLORS["v2"]),
        ("RAG 守卫后通过率", f"{pct(rag['v2']['summary']['overall']['guarded_pass_rate'])}", f"OpenI: {pct(rag['openi']['summary']['overall']['guarded_pass_rate'])}", COLORS["v2"]),
        ("原始引用落地率", f"{pct(rag['v2']['summary']['overall']['raw_citation_rate'])}", f"OpenI: {pct(rag['openi']['summary']['overall']['raw_citation_rate'])}", COLORS["v2"]),
        ("LawBench 综合得分", f"{lb['v2']['combined']['category_macro_average']:.3f}", f"OpenI: {lb['openi']['combined']['category_macro_average']:.3f}", "#55A868"),
        ("平均生成耗时", f"{rag['v2']['summary']['overall']['avg_generation_seconds']:.2f}s", f"OpenI: {rag['openi']['summary']['overall']['avg_generation_seconds']:.2f}s", COLORS["v2"]),
    ]
    cards_html = "".join(
        f'<div class="card" style="border-top-color:{color}"><div class="card-label">{html.escape(label)}</div>'
        f'<div class="card-value">{html.escape(value)}</div><div class="card-sub">{html.escape(sub)}</div></div>'
        for label, value, sub, color in cards
    )

    charts = {
        "rag_overall": chart_rag_overall(rag),
        "rag_by_type": chart_rag_by_type(rag),
        "rag_eff": chart_rag_efficiency(rag),
        "lb_local": chart_lawbench_local(lb),
        "lb_delta": chart_lawbench_task_delta(lb),
        "lb_paper": chart_lawbench_paper(),
        "paper_val": chart_paper_validation(),
    }

    def img_block(key, caption):
        return (
            f'<figure><img src="data:image/png;base64,{charts[key]}" alt="{html.escape(caption)}" />'
            f'<figcaption>{html.escape(caption)}</figcaption></figure>'
        )

    rag_rows = []
    for key, label in [("openi", "OpenI 法律 Instruct（训练前基座）"), ("v2", "v2（合并权重）")]:
        s = rag[key]["summary"]["overall"]
        s30 = rag[key]["summary"]["subset_30"]
        rag_rows.append(
            f"<tr><td>{label}</td><td>{s['raw_pass']}/{s['n']}（{pct(s['raw_pass_rate'])}）</td>"
            f"<td>{s['guarded_pass']}/{s['n']}（{pct(s['guarded_pass_rate'])}）</td>"
            f"<td>{s['raw_citation_grounded']}/{s['n']}（{pct(s['raw_citation_rate'])}）</td>"
            f"<td>{s30['raw_pass']}/{s30['n']}</td><td>{s30['guarded_pass']}/{s30['n']}</td>"
            f"<td>{s['avg_generation_seconds']:.2f}s</td><td>{s['avg_output_tokens']:.1f}</td></tr>"
        )

    lb_rows = []
    for key, label in [("openi", "OpenI 法律 Instruct"), ("v2", "v2")]:
        c = lb[key]["combined"]
        z = lb[key]["modes"]["zero_shot"]["categories"]
        o = lb[key]["modes"]["one_shot"]["categories"]
        lb_rows.append(
            f"<tr><td>{label}</td><td>{c['category_1']:.3f}</td><td>{c['category_2']:.3f}</td>"
            f"<td>{c['category_3']:.3f}</td><td><strong>{c['category_macro_average']:.3f}</strong></td>"
            f"<td>{z['category_1']:.3f} / {z['category_2']:.3f} / {z['category_3']:.3f}</td>"
            f"<td>{o['category_1']:.3f} / {o['category_2']:.3f} / {o['category_3']:.3f}</td></tr>"
        )

    paper_val_rows = []
    for name, vals in PAPER_VALIDATION.items():
        paper_val_rows.append(
            f"<tr><td>{name}</td><td>{vals['F1']:.3f}</td><td>{vals['ROUGE-L']:.3f}</td><td>{vals['引用准确率']:.3f}</td></tr>"
        )

    paper_lb_rows = []
    for name, vals in PAPER_LAWBENCH.items():
        paper_lb_rows.append(
            f"<tr><td>{name}</td><td>{vals['一类']:.3f}</td><td>{vals['二类']:.3f}</td>"
            f"<td>{vals['三类']:.3f}</td><td>{vals['综合']:.3f}</td></tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ChatLaw v2 vs OpenI 法律 Instruct 能力对比报告</title>
<style>
  :root {{ --ink:#1f2937; --muted:#6b7280; --line:#e5e7eb; --bg:#f6f8fb; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif;
    color:var(--ink); background:var(--bg); line-height:1.65; }}
  main {{ max-width: 1120px; margin: 0 auto; padding: 32px 22px 60px; }}
  header {{ background: linear-gradient(135deg, #1f3a5f, #2f6f9f); color:#fff; border-radius:16px;
    padding: 28px 32px; margin-bottom: 22px; box-shadow:0 8px 24px rgba(31,58,95,.18); }}
  header h1 {{ margin:0 0 8px; font-size: 27px; letter-spacing:.3px; }}
  header p {{ margin:0; opacity:.9; font-size:14px; }}
  h2 {{ margin: 34px 0 12px; font-size:21px; border-left:5px solid #2f6f9f; padding-left:10px; }}
  h3 {{ margin: 22px 0 8px; font-size:16px; color:#374151; }}
  .cards {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap:12px; margin: 18px 0 8px; }}
  .card {{ background:#fff; border-radius:12px; padding:14px 16px; border:1px solid var(--line);
    border-top:4px solid #2f6f9f; box-shadow:0 2px 8px rgba(0,0,0,.04); }}
  .card-label {{ font-size:12.5px; color:var(--muted); }}
  .card-value {{ font-size:25px; font-weight:700; margin:2px 0; }}
  .card-sub {{ font-size:12.5px; color:var(--muted); }}
  section {{ background:#fff; border:1px solid var(--line); border-radius:14px; padding:20px 24px;
    margin: 16px 0; box-shadow:0 2px 10px rgba(0,0,0,.03); }}
  figure {{ margin: 18px 0 8px; text-align:center; }}
  figure img {{ max-width:100%; height:auto; border:1px solid #eef0f4; border-radius:10px; background:#fff; }}
  figcaption {{ font-size:12.5px; color:var(--muted); margin-top:6px; }}
  table {{ width:100%; border-collapse:collapse; margin:12px 0; font-size:13.5px; }}
  th, td {{ border:1px solid var(--line); padding:8px 10px; text-align:center; }}
  th {{ background:#f1f5f9; font-weight:600; }}
  td:first-child {{ text-align:left; }}
  .note {{ background:#fff8e6; border:1px solid #f3dc9a; border-radius:10px; padding:12px 14px;
    font-size:13.5px; color:#5c4a18; margin:14px 0; }}
  .good {{ background:#eef8f0; border:1px solid #b9dfc1; color:#255d32; border-radius:10px;
    padding:12px 14px; margin:14px 0; }}
  .flow {{ background:#f8fafc; border:1px dashed #cbd5e1; border-radius:10px; padding:14px 16px;
    font-family: Consolas, "Courier New", monospace; font-size:13px; white-space:pre-wrap; }}
  ul {{ margin: 8px 0; padding-left: 22px; }}
  li {{ margin: 4px 0; }}
  .pill {{ display:inline-block; padding:2px 9px; border-radius:999px; font-size:12px;
    background:#e8f1fb; color:#1f4e79; margin-right:4px; }}
  footer {{ color:var(--muted); font-size:12.5px; text-align:center; margin-top:28px; }}
  @media print {{ body {{ background:#fff; }} section, header {{ box-shadow:none; }} }}
</style>
</head>
<body>
<main>
<header>
  <h1>ChatLaw v2 vs OpenI 法律 Instruct 能力对比报告</h1>
  <p>2026-12-15 · 仅评测（未训练）· RTX 5070 Ti Laptop 12GB · 项目 RAG 流程 + LawBench（官方 Qwen3-4B-Instruct 数据取自论文）</p>
</header>

<div class="cards">{cards_html}</div>

<div class="good">
  <strong>结论：</strong>当前项目最适合使用 <strong>v2</strong>（<code>chatlaw/resources/llm</code> 合并权重 /
  <code>models/chatlaw-lora-v2</code> adapter）。项目 RAG 咨询能力对训练前 OpenI Instruct 形成压倒性优势，
  通用法律能力 LawBench 在同子集下基本持平（略升一类/二类、略降三类），且生成更短更快。
  官方 Qwen3-4B-Instruct 在论文中的 LawBench 泛化更强，但项目验证集/引用风格明显弱于法律微调谱系。
</div>

<section>
  <h2>1. 模型血缘</h2>
  <div class="flow">Qwen/Qwen3-4B-Instruct（论文“预训练模型”，官方未微调）
        │  论文 3-1 法律问答 LoRA（r=8 / alpha=32 / dropout=0.01 / 3 epochs）
        ▼
OpenI enter/QwenModel（论文“微调模型” = 训练前法律 Instruct，本地 llm_base_backup）
        │  本轮 v2 LoRA（r=8 / alpha=32 / dropout=0.1 / 2 epochs / 90 steps）
        ▼
v2 = 训练前法律 Instruct + LoRA v2（已合并到 chatlaw/resources/llm）</div>
  <p class="note">注意：官方 <code>Qwen/Qwen3-4B-Instruct</code> 不在本地，未实际运行三方对比；报告中官方模型的数据来自论文表 4-1 与 4-2。</p>
</section>

<section>
  <h2>2. 项目 RAG 流程对比（本轮实测）</h2>
  <p>设置：问题 → 精确索引 + FAISS 检索 → <code>build_prompt</code> → 贪心生成（max_new_tokens=512）→ 引用落地/兜底/格式检查；
  测试集为 <code>finetuning_dataset_v2/test.json</code> 全量 94 条（case 86、non_legal 5、no_law 3）。该指标为项目自定义通过率，非论文表 4-1 的 F1/ROUGE-L/citation accuracy。</p>
  {img_block("rag_overall", "图 1：全量 94 条测试集上的无守卫通过率、引用守卫后通过率、原始引用落地率")}
  {img_block("rag_by_type", "图 2：分样本类型通过率（无守卫 vs 引用守卫后）")}
  <table>
    <thead><tr>
      <th>模型</th><th>全量 94 无守卫</th><th>全量 94 守卫后</th><th>原始引用落地</th>
      <th>30 子集无守卫</th><th>30 子集守卫后</th><th>平均生成耗时</th><th>平均输出 tokens</th>
    </tr></thead>
    <tbody>{''.join(rag_rows)}</tbody>
  </table>
  {img_block("rag_eff", "图 3：平均生成耗时与平均输出 token 数（v2 约为 OpenI 的 1/3）")}
  <ul>
    <li>OpenI 无守卫通过 22/94，引用守卫修复了 37 条编造引用（均属 case 类），提升到 59/94。</li>
    <li>v2 无守卫通过 92/94，94 条引用全部落在检索结果内；守卫前后通过数不变。</li>
    <li>v2 失败 2 条：指导性案例 240 evidence 出现重复退化；<code>neg2-nolaw-03</code> 使用“未检索到直接对应网约车运输证的法条”，未命中严格固定兜底短语。</li>
    <li>旧 30 条子集：OpenI 11/30 → 18/30；v2 29/30（守卫前后相同）。旧 219 样本在本轮合并权重/512 设置下直接输出兜底。</li>
  </ul>
</section>

<section>
  <h2>3. LawBench 对比</h2>
  <p>本轮使用官方仓库 <code>open-compass/LawBench</code>（commit <code>e30981b</code>），20 个任务；每任务固定 <code>seed=42</code> 抽 50 条
  （1000 条/模式；过滤 prompt 超过 2000 字符的极端长样本）；zero-shot / one-shot；贪心解码；使用官方 <code>evaluation/main.py</code> 评分。
  同子集下两模型使用完全相同的样本索引，适合做相对比较；绝对分因采样/过滤/解码设置不同，不能直接与论文全量结果横比。</p>
  {img_block("lb_local", "图 4：LawBench 同子集对比（三类任务平均 + 综合分）")}
  <table>
    <thead><tr><th>模型</th><th>一类：记忆</th><th>二类：理解</th><th>三类：应用</th><th>综合</th>
      <th>zero-shot（一/二/三类）</th><th>one-shot（一/二/三类）</th></tr></thead>
    <tbody>{''.join(lb_rows)}</tbody>
  </table>
  {img_block("lb_delta", "图 5：LawBench 20 个任务上 v2 相对 OpenI 的分差（正= v2 更好）")}
  <p>同子集下 v2 综合 0.486 vs OpenI 0.485（+0.002）：一类、二类略升，三类略降；
  三类中 3-8 法律咨询 ROUGE-L 下降最明显（约 0.20→0.13），3-1 法条预测也下降；2-6 命名实体识别提升最大（约 +0.095）。</p>
  <div class="note">Windows 兼容修复：官方 <code>parallel_to_m2.py</code> 的 <code>SIGALRM</code> 超时装饰器在 Windows 不存在，会导致任务 2-1
  全部被替换为“无”而误判为 1.0；评测脚本已自动移除该装饰器后再调用官方评分。</div>
</section>

<section>
  <h2>4. 论文 LawBench 基线（官方 Qwen3-4B-Instruct 数据来自论文）</h2>
  <p>论文在完整 LawBench 上比较了官方 Qwen3-4B-Instruct 与 OpenI 法律微调模型，并测试了 +RAG。下表由论文正文每类任务的 zero-shot / one-shot 得分求平均得到，综合分为三类等权平均。</p>
  {img_block("lb_paper", "图 6：论文 LawBench 基线对比（不同口径，仅作趋势参考）")}
  <table>
    <thead><tr><th>配置（论文口径）</th><th>一类：记忆</th><th>二类：理解</th><th>三类：应用</th><th>综合</th></tr></thead>
    <tbody>{''.join(paper_lb_rows)}</tbody>
  </table>
  <p>论文趋势：官方 Qwen3-4B-Instruct 的 LawBench 泛化更强（无 RAG 0.471 vs OpenI 0.408；+RAG 0.623 vs 0.489），
  但法律微调模型在项目验证集上更贴合引用/回答风格。本轮在 OpenI 基础上继续微调的 v2，LawBench 同子集表现基本持平。</p>
</section>

<section>
  <h2>5. 论文表 4-1：项目验证集指标（官方 Qwen3-4B-Instruct / OpenI 数据来自论文）</h2>
  {img_block("paper_val", "图 7：论文表 4-1 项目验证集 F1 / ROUGE-L / 引用准确率")}
  <table>
    <thead><tr><th>配置（论文口径）</th><th>F1</th><th>ROUGE-L</th><th>引用准确率</th></tr></thead>
    <tbody>{''.join(paper_val_rows)}</tbody>
  </table>
  <p>论文表 4-1 中，法律微调模型相比官方 Qwen3-4B-Instruct 明显提升项目验证集风格与引用准确率；
  该验证集原始数据不在仓库中，v2 未在该集合上跑 F1/ROUGE/citation accuracy，改以本轮项目 RAG 流程评测作为替代证据。</p>
</section>

<section>
  <h2>6. 判断与注意事项</h2>
  <ul>
    <li><strong>综合选择 v2</strong>：项目 RAG 咨询流程 97.9% vs OpenI 23.4%（守卫后 97.9% vs 62.8%），引用落地率 100% vs 40.4%，平均耗时 5.78s vs 17.51s。</li>
    <li><strong>通用法律能力</strong>：LawBench 同子集 v2 0.486 vs OpenI 0.485，基本持平；应用类（尤其 3-8 咨询）略降，建议在对外材料中分开报告“项目 RAG 咨询能力”和“通用法律能力（LawBench）”。</li>
    <li><strong>官方 Qwen3-4B-Instruct</strong>：论文显示其 LawBench 泛化高于 OpenI 法律 Instruct，但项目 RAG/引用风格与回答格式弱于法律微调谱系；如要三方严格对比需下载官方权重并按全量 500 条/任务复跑。</li>
    <li><strong>残余风险</strong>：v2 仍有个别重复退化样本与兜底措辞不一致，服务端继续保留 <code>answer_guard.py</code>、温度 0.2 与最大生成长度控制。</li>
  </ul>
  <p class="note">数据来源：本轮本地评测原始结果在 <code>develop/resources/eval_20261215/</code>（默认不入库）：
  <code>rag_eval_openi_full94.json</code>、<code>rag_eval_v2_full94.json</code>、
  <code>lawbench/openi-legal-instruct/summary.json</code>、<code>lawbench/chatlaw-v2/summary.json</code>；
  论文数据来自《基于 Qwen3 大模型的法律咨询系统的设计与实现》表 4-1 与第 4.2 节。</p>
</section>

<footer>ChatLaw · 可视化评测报告 · 生成于 2026-12-15</footer>
</main>
</body>
</html>
"""


def main():
    rag, lb = load_results()
    html_text = build_html(rag, lb)
    os.makedirs(os.path.dirname(OUT_HTML), exist_ok=True)
    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html_text)
    print("saved", OUT_HTML)


if __name__ == "__main__":
    main()
