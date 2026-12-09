# ChatLaw LoRA v2

## 基本信息

- 基座模型：`Qwen/Qwen3-4B-Instruct-2507`（本项目从 OpenI `enter/QwenModel` 下载）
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
- 数据构成：真实案例 Q&A（含 100 条真实 RAG 上下文样本）+ 负样本
- 训练配置：2 epochs，90 steps，bf16，GPU（RTX 5070 Ti Laptop）
- 训练日志：`develop/finetune/train_20261209_131013.log`（本地，默认不入库）
- 当前数据集快照：`develop/resources/finetuning_dataset/`（452 条；本地生成，默认不入库；
  2 条 RAG 样本因 prompt token 超限被剔除）

## 评测

- 真实 RAG 流程（问题 → 精确索引 + FAISS 检索 → `build_prompt` → 生成）：
  - v2 adapter：29/30 通过（案例 21/22，非法律问题 5/5，未检索到法条 3/3）
  - 基座模型：6/30 通过
- 叠加 `chatlaw/answer_guard.py` 引用守卫后：30/30 通过
- 评测脚本：`develop/dataset_pipeline/eval_with_rag.py`
- 原始结果：`develop/resources/rag_eval_v2.json`

## 部署方式

### 推荐：服务端自动加载 adapter（PyTorch 路线）

`chatlaw/server/server_pt.py` 在以下条件会读取本目录并合并：

- `chatlaw/resources/llm` 是 OpenI 官方基座（不存在 `.chatlaw_local_model`）
- `models/chatlaw-lora-v2/adapter_config.json` 存在

启动服务端时会自动：
1. 从 OpenI 下载官方 Qwen3-4B 基座与 tokenizer（若本地没有）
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
