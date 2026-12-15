# ChatLaw LoRA v2

## 模型血缘

```text
Qwen/Qwen3-4B-Instruct（论文“预训练模型”）
        │ 上一轮法律问答数据 LoRA（论文 3-1，r=8 / alpha=32 / dropout=0.01 / 3 epochs）
        ▼
OpenI enter/QwenModel（论文“微调模型” = 训练前法律 Instruct）
        │ 本轮 v2 LoRA（r=8 / alpha=32 / dropout=0.1 / 2 epochs / 90 steps）
        ▼
v2 = 训练前法律 Instruct + LoRA v2（已合并至 chatlaw/resources/llm）
```

- 本 adapter 的基座：OpenI `enter/QwenModel`（训练前法律 Instruct），**不是**官方未微调的
  `Qwen/Qwen3-4B-Instruct`；其中 `base_model_name_or_path` 的
  `openi:enter/QwenModel (Qwen3-4B-Instruct + legal LoRA)` 仅作血缘记录，加载时需显式指定本地基座目录。
- 本地 `chatlaw/resources/llm_base_backup` 是上述训练前法律 Instruct 权重；
  `chatlaw/resources/llm` 是 v2 合并权重。
- 官方 `Qwen/Qwen3-4B-Instruct` 不在本地；如要做论文表 4-1 / 4-2 的三方对比需另外下载。

## 基本信息

- 基座模型：OpenI `enter/QwenModel`（Qwen3-4B-Instruct + 上一轮法律 LoRA）
- 微调方式：LoRA，r=8，alpha=32，dropout=0.1
- 目标模块：`q_proj`、`k_proj`、`v_proj`、`o_proj`、`gate_proj`、`up_proj`、`down_proj`
- 可训练参数：16,515,072 / 4,038,983,168（0.41%）
- adapter 大小：约 66 MB
- SHA256（adapter_model.safetensors）：
  `E0416163F6487AA8DC629C3BC9539CC04800CD81C49A1CA3A329C63C947411AB`

## 训练数据

- 训练脚本：`develop/finetune/train_qwen3_finetune.py`
- 精确训练/测试切分：`develop/resources/finetuning_dataset_v2/`（train 360 / test 94）
  - 默认不入库（`develop/resources/` 在 `.gitignore` 中），因案例数据授权需自行确认
  - 如需复现训练，请按 `develop/dataset_pipeline/` 的流程从原始案例重新生成
- 数据构成：105 案例 × 3 角度清洗样本 + 100 条真实 RAG 上下文样本 + 40 条负样本
  （按 19:1 分组切分、按案件分组避免变体泄漏；总共 454 条，train 360 / test 94）
  - train 360：case 328（clean 248 + rag 80）、no_law 17、non_legal 15
  - test 94：case 86（clean 66 + rag 20）、no_law 3、non_legal 5
- 训练配置：2 epochs，90 steps，bf16，GPU（RTX 5070 Ti Laptop）
- 训练日志：`develop/finetune/train_20261209_131013.log`（本地，默认不入库）
- 当前数据集快照：`develop/resources/finetuning_dataset/`（452 条；本地生成，默认不入库；
  2 条 RAG 样本因 prompt token 超限被剔除）

## 评测

### 本项目 RAG 流程（2026-12-15，held-out test 94）

- 流程：问题 → 精确索引 + FAISS 检索 → `build_prompt` → 生成 → 检查引用是否落在检索结果内/兜底/格式；贪心解码，`max_new_tokens=512`。
- 测试集：`develop/resources/finetuning_dataset_v2/test.json` 全量 94 条。
- 通过率（注：这是项目自定义流程指标，不是论文表 4-1 的 F1/ROUGE-L/citation accuracy）：

| 模型 | 无守卫通过 | 引用守卫后通过 | 原始引用落地率 | 平均生成耗时 | 平均输出 tokens |
| --- | --- | --- | --- | --- | --- |
| OpenI 法律 Instruct（`llm_base_backup`） | 22/94（23.4%） | 59/94（62.8%） | 38/94（40.4%） | 17.51 s | 443.2 |
| v2（`llm` 合并模型） | 92/94（97.9%） | 92/94（97.9%） | 94/94（100%） | 5.78 s | 143.9 |

- 原 30 条子集（22 条 case core + 8 条负样本）：OpenI 无守卫 11/30、守卫后 18/30；v2 29/30（守卫前后相同）。
- v2 全量 94 条失败 2 条：指导性案例 240 evidence 出现重复退化；`neg2-nolaw-03` 无引用但措辞为“未检索到直接对应网约车运输证的法条”，未命中严格兜底短语。
- 引用守卫对 OpenI 修复了 37 条编造引用（均属 case 类）；v2 的 94 条引用全部落在检索结果内，守卫未改变其通过数，但仍作为服务端兜底保留。
- 旧 219 样本在本轮合并权重/贪心/512 设置下直接输出兜底，不再复现“引用未检索法条”；旧报告 30/30 与当前 29/30 的差异来自运行版本与生成设置，非评测口径变化。
- 显存：两模型 GPU 峰值 allocated 约 8.39 GiB / 11.91 GiB（RTX 5070 Ti Laptop 12GB）。
- 评测脚本：`develop/dataset_pipeline/eval_with_rag.py`（支持 `--preset openi|v2|v2-lora`、`--base`、`--adapter`）；原始结果在 `develop/resources/eval_20261215/`（默认不入库）。

### LawBench（子集，2026-12-15）

- 官方代码/数据：`open-compass/LawBench` commit `e30981b`；20 个任务；每任务固定 `seed=42` 抽 50 条（1000 条/模式；过滤 prompt 超过 2000 字符的极端长样本）；zero-shot / one-shot；贪心解码；按任务设置 `max_new_tokens`；用官方 `evaluation/main.py` 评分。
- Windows 兼容：`parallel_to_m2.py` 的 `SIGALRM` 超时装饰器在 Windows 不存在会导致 2-1 被误判为 1.0，评测脚本已自动移除该装饰器后再评分。
- 结果（三类任务等权平均，跨 zero-shot / one-shot 再平均，与论文综合分口径一致）：

| 配置 | 一类：记忆 | 二类：理解 | 三类：应用 | 综合 |
| --- | --- | --- | --- | --- |
| OpenI 法律 Instruct（本轮同子集） | 0.410 | 0.464 | 0.579 | 0.485 |
| v2（本轮同子集） | 0.427 | 0.472 | 0.560 | 0.486 |
| 论文 OpenI 微调模型（全量官方设置） | — | — | — | 0.408 |
| 论文官方 Qwen3-4B-Instruct（全量官方设置） | — | — | — | 0.471 |

- 同子集下 v2 与 OpenI 基本持平（+0.002）：一类/二类略升，三类略降（咨询 3-8 的 ROUGE-L 下降最明显）；与论文“法律微调不必然提升 LawBench 泛化”的趋势一致。
- 绝对分不能与论文表直接横向比较：本轮为 50 条/任务子集、过滤超长样本，且 prompt 拼接/解码设置与论文未公开细节可能不同。官方 Qwen3-4B-Instruct 不在本地，未跑三方对比。
- 论文验证集（表 4-1）原始法律问答数据不在仓库中，未复现 F1 / ROUGE-L / citation accuracy。
- 评测脚本：`develop/dataset_pipeline/eval_lawbench.py`；原始预测/结果在 `develop/resources/eval_20261215/lawbench/`（默认不入库）。
- 可视化对比报告（含论文官方 Qwen3-4B-Instruct 数据）：[`docs/eval_v2_vs_openi.html`](../../docs/eval_v2_vs_openi.html)。

## 部署方式

### 推荐：服务端自动加载 adapter（PyTorch 路线）

`chatlaw/server/server_pt.py` 在以下条件会读取本目录并合并：

- `chatlaw/resources/llm` 是 OpenI `enter/QwenModel` 法律 Instruct 基座（不存在 `.chatlaw_local_model`）
- `models/chatlaw-lora-v2/adapter_config.json` 存在

启动服务端时会自动：
1. 从 OpenI 下载 `enter/QwenModel` 法律 Instruct 基座与 tokenizer（若本地没有）
2. 加载本目录的 LoRA adapter
3. 在内存中 `merge_and_unload`，随后正常推理

需要 `peft` 依赖（`requirements.txt` 已包含）。这样只需分发 66MB adapter，
不需要把 8GB 合并权重放进 git。

### 可选：预先合并成完整权重

```bash
python develop/finetune/merge_lora.py \
  --adapter models/chatlaw-lora-v2 \
  --in-place --backup
```

MindSpore 路线（`server_ms`）不能直接加载 PyTorch LoRA；若使用昇腾路线，
请在 PyTorch 机器上先按上面命令合并权重，再启动 `server_ms`。

## 推理注意事项

- `chatlaw/prompt.py` 使用原始 ChatLaw prompt 模板；本 adapter 是在该模板下训练的。
- `server_pt.py` / `server_ms.py` 已接入 `chatlaw/answer_guard.py`：
  生成后只保留检索结果中的法条引用；若没有有效引用，会补“未检索到直接对应法条”。
- 服务端生成温度已降为 0.2，用于降低编造金额/条文的概率。
- 回答会先生成完整文本再分块返回（守卫需要完整回答）。

## 开源分发

- 本目录（`models/chatlaw-lora-v2/`）需要随仓库提交；基座、tokenizer、向量库仍由
  `chatlaw/dataloader/downloads.py` 从 OpenI 自动下载。
- 若仓库平台限制单文件大小，可用 Git LFS 管理 `adapter_model.safetensors`：

  ```bash
  git lfs track "models/chatlaw-lora-v2/*.safetensors"
  git add .gitattributes models/chatlaw-lora-v2
  ```

- 也可以在 OpenI / HuggingFace / ModelScope 托管 adapter 或合并权重，并在
  `downloads.py` 中增加对应下载地址；当前实现优先保证 git 克隆即可复现。

## 许可与合规

- 项目代码遵循仓库根目录 `LICENSE`。
- 基座模型遵循 Qwen 的模型许可。
- 训练样本来自公开裁判文书/指导案例；其中部分来源于北大法宝，**公开分发数据集与
  衍生权重前请确认相应授权/许可**。如果只分发 adapter 而数据集不公开，也建议在
  README 中说明数据来源与使用限制。
