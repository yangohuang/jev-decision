# typed-decisions 决策模型微调

用 [Unsloth](https://unsloth.ai) 的 `FastDecisionModel` 把 Qwen3.5 系列微调成「决策模型」：读一遍输入，对每个问题的各个选项打分，返回带校准的概率分布。它不生成文本。

复现对象是 Unsloth 官方指南 [Train your own decision model with Unsloth](https://unsloth.ai/docs/basics/train-your-own-decision-model-with-unsloth)，评测集是 [LocalLLaMA/typed-decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions)（400 条 / 2000 个决策）。

## 结论

| 模型 | 训练前 | **训练后** | ECE | 整行全对 | 峰值显存 | 训练时长 |
|---|---|---|---|---|---|---|
| Qwen3.5-0.8B（4 epoch） | 33.75% | 77.50% | 0.031 | 34.75% | 2.72 GB | 3.4 min |
| Qwen3.5-2B（4 epoch） | 30.50% | 78.25% | 0.052 | 35.75% | 3.80 GB | 6.3 min |
| **Qwen3.5-4B（4 epoch）** | 30.95% | **80.85%** | **0.026** | **39.25%** | 7.40 GB | 15.0 min |

训练前后的差值在 44–50 个百分点之间，训练前接近随机猜测（官方榜单的 Uniform 参照为 30.8%，Prior 参照为 47.0%）。

三点值得记住的发现：

1. **2B 是收益洼地。** 0.8B→2B 参数量翻 2.5 倍，准确率只涨 0.75pp；2B→4B 翻 2 倍，涨 2.6pp。显存受限时直接用 0.8B，不必经过 2B。
2. **epoch 数对「数值比对」类问题影响很大。** 0.8B 从 2 epoch 到 4 epoch 涨 7.3pp，几乎全部来自 `invoice_processing`（62.4% → 82.2%）。官方指南建议数据量小时用 3–4 epoch，这个建议有实测依据。
3. **规模收益集中在 `choice` 和 `noul`。** `score`（序数评分）类型 0.8B 就已达 85.2%，4B 仅 86.2%——这类任务小模型已经够用。

## 目录

```
.
├── README.md
├── requirements.txt
├── scripts/
│   ├── download.py          # 从 ModelScope 拉取基座模型
│   ├── train_decision.py    # 训练 + 留出集校准 + 保存 LoRA
│   ├── eval_decision.py     # 测试集评估 + 官方 predict 示例
│   └── breakdown.py         # 按 workflow / 类型 / 问题 拆分准确率
└── results/                 # 本仓库实测结果（JSON）
```

`results/` 的命名规则为 `qwen3.5-<size>-<config>.<kind>.json`：

| kind | 内容 |
|---|---|
| `summary` | 训练配置、留出集指标、峰值显存、训练时长 |
| `test_metrics` | 官方测试集指标（accuracy / ECE / record accuracy） |
| `breakdown` | 按 workflow、问题类型、单个问题的准确率与校准 gap |
| `example` | 官方 predict 示例的输出概率 |

## 环境

```bash
pip install -r requirements.txt
```

实测版本：Python 3.11、unsloth 2026.12.3、torch 2.14.1+cu130、transformers 5.17.0、peft 0.22.0、bitsandbytes 0.50.2，显卡为 RTX 4090（24GB）。

如果 Hugging Face 不可达，可以改用 ModelScope 镜像，脚本已经支持：

```bash
python scripts/download.py Qwen3.5-0.8B Qwen3.5-2B Qwen3.5-4B
export MODELSCOPE_CACHE=~/.cache/modelscope   # 默认值
```

模型缓存的两种布局（`models/<org>--<name>/snapshots/<rev>` 和 `hub/models/<org>/<name>/snapshots/<rev>`）脚本都能识别。

## 数据

从 [LocalLLaMA/typed-decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions) 的 `all` 子集取两个 parquet 文件，放到 `data/typed-decisions/all/`：

```
data/typed-decisions/all/train-00000-of-00001.parquet   # 1200 行，6000 个决策
data/typed-decisions/all/test-00000-of-00001.parquet    # 400 行，2000 个决策
```

可用环境变量 `JEV_DATA_DIR` 指向其他位置。数据集包含 4 个 workflow（`customer_service`、`invoice_processing`、`agent_trace_observability`、`security_incidents`），每行 5 个问题，问题类型为 `choice`（单选）、`noul`（是否）、`score`（等级）三种。

实测输入长度最长 958 token（p99 = 871），`max_seq_length=1024` 即可零截断；默认的 2048 属于浪费。

## 用法

```bash
# 快速验证链路（60 步）
python scripts/train_decision.py --model Qwen3.5-0.8B --max-steps 60

# 完整训练
python scripts/train_decision.py --model Qwen3.5-0.8B --bs 8 --grad-accum 4 --epochs 4
python scripts/train_decision.py --model Qwen3.5-2B   --bs 4 --grad-accum 8 --max-seq-length 1024 --epochs 4
python scripts/train_decision.py --model Qwen3.5-4B   --bs 8 --grad-accum 4 --epochs 4

# 评估（--baseline 评估未训练基线）
python scripts/eval_decision.py --model Qwen3.5-4B --run Qwen3.5-4B-jev-ep4
python scripts/eval_decision.py --model Qwen3.5-4B --baseline

# 细分分析
python scripts/breakdown.py --model Qwen3.5-4B --run Qwen3.5-4B-jev-ep4
```

三条命令的有效 batch size 都是 32（`bs × grad_accum`），与官方指南一致；小显存上靠调小 `bs`、调大 `grad_accum` 保持等效。

训练产物写到 `outputs/<run>/`：LoRA 适配器与决策头在 `lora/`，指标在 `summary.json`、`test_metrics.json`、`breakdown.json`。

## 实验结果

### 主指标（官方测试集，400 条 / 2000 个决策）

| 模型 | epoch | 留出集 | **测试集** | ECE | 整行全对 | 峰值显存 | 训练时长 |
|---|---|---|---|---|---|---|---|
| 0.8B 基线 | – | – | 33.75% | 0.012 | 0.25% | – | – |
| 0.8B | 2 | 71.25% | 70.20% | 0.028 | 23.50% | 2.72 GB | 2.2 min |
| 0.8B | 4 | 80.00% | 77.50% | 0.031 | 34.75% | 2.72 GB | 3.4 min |
| 2B 基线 | – | – | 30.50% | – | – | – | – |
| 2B | 4 | 83.00% | 78.25% | 0.052 | 35.75% | 3.80 GB | 6.3 min |
| 4B 基线 | – | – | 30.95% | 0.039 | 0.25% | – | – |
| **4B** | **4** | 81.75% | **80.85%** | **0.026** | **39.25%** | 7.40 GB | 15.0 min |

「整行全对」是 record accuracy，一行 5 个问题全部答对的比例。

### 按问题类型

| 类型 | 0.8B 基线 | 0.8B | 2B | **4B** |
|---|---|---|---|---|
| `choice`（单选） | 25.8% | 73.2% | 74.8% | **78.3%** |
| `noul`（是否） | 25.1% | 75.0% | 76.0% | **78.7%** |
| `score`（等级） | 53.2% | **85.2%** | 84.7% | 86.2% |

`score` 类型的基线明显高于另两类（53.2% vs 25%），因为选项分布不均衡，模型靠猜众数就能拿到一部分分数。

### 按 workflow

| workflow | 0.8B 基线 | 0.8B 2ep | 0.8B 4ep | 2B 4ep | **4B 4ep** |
|---|---|---|---|---|---|
| `customer_service` | 35.8% | 74.0% | 79.2% | 81.4% | **85.2%** |
| `invoice_processing` | 34.8% | 62.4% | 82.2% | 82.4% | **83.6%** |
| `agent_trace_observability` | 35.8% | 71.8% | 73.0% | 73.0% | **74.6%** |
| `security_incidents` | 28.6% | 72.6% | 75.6% | 76.2% | **80.0%** |

`agent_trace_observability` 是最难的 workflow（4B 仅 74.6%），其中 `outcome`（65%）和 `urgency`（66%）两项最弱——这类问题需要综合多个字段做判断，参考答案本身的一致性也偏低。

### 校准质量

| 模型 | ECE | `choice` gap | `noul` gap | `score` gap |
|---|---|---|---|---|
| 0.8B | 0.031 | +0.054 | +0.046 | −0.032 |
| 2B | 0.052 | +0.065 | +0.061 | +0.026 |
| **4B** | **0.026** | **+0.018** | **+0.032** | **+0.020** |

gap 是平均置信度与实际准确率之差。4B 的 gap 全部在 ±3.2% 以内，概率最可信；2B 反而最差（±6.5%），说明准确率更高的模型，概率不一定更可信。

### 与公开榜单对照

typed-decisions 官方榜单（`test` split）上的相关条目：

| 模型 | 准确率 | 说明 |
|---|---|---|
| K-Decision-9B-v2 | 0.8305 | 榜首，Qwen3.5-9B + LoRA |
| Decider-4B | 0.826 | Qwen3.5-4B + LoRA，用了额外训练数据 |
| pramana-2b | 0.8005 | Qwen3.5-2B，两个 LoRA 平均 |
| pramana-0.8b | 0.797 | Qwen3.5-0.8B + LoRA |
| **本仓库 4B** | **0.8085** | 仅用 `train` split |
| 本仓库 2B | 0.7825 | 仅用 `train` split |
| Qwen3.5-4B-typed-decisions | 0.7725 | Qwen3.5-4B + LoRA + Clef head |
| lazydecider-0.8b | 0.770 | Qwen3.5-0.8B + LoRA + Clef head |
| Prior（忽略输入） | 0.470 | 参照 |
| Uniform（均匀分布） | 0.308 | 参照 |

本仓库的 4B（0.8085）高于榜上同为 Qwen3.5-4B + LoRA 的两个条目（0.7725 / 0.826 之间），主要差别在于本仓库只用了 `train` split、没有额外数据。差距来自训练配方还是评测细节，我没有进一步验证。

### 官方 predict 示例的输出

输入是一段客服消息，同时问「该转给哪个团队」（choice）和「是否要求退款」（noul）：

| 模型 | `team` | `refund` |
|---|---|---|
| 0.8B（2 epoch） | billing 0.995 | true **0.508**（接近随机） |
| 0.8B（4 epoch） | billing 0.9999 | true 0.967 |
| 2B（4 epoch） | billing 1.000 | true 0.967 |
| 4B（4 epoch） | billing 0.9999 | true **0.995** |

0.8B 在 2 epoch 时对 `refund` 的判断接近抛硬币，4 epoch 后恢复到 0.967——这是 epoch 数影响 noul 类型的直观例子。

## 实现要点

几个不看源码容易踩的地方：

1. **`head_learning_rate` 属于 `DecisionTrainer`，不是 `TrainingArguments`。** 官方指南的表述有歧义，传错位置会直接报 `TypeError`。默认 1e-4，LoRA 用 `args.learning_rate`（2e-4）。
2. **`build_dataset` 返回的是按行（record）的 item**，每条包含该行全部 5 个问题的 `input_ids`。展开成「每问题一条」发生在 `_decision_logits` 内部，展开后的条目带 `row`（行号）和 `qtype`（0/1/2）。`breakdown.py` 依赖这个结构做分组。
3. **`split_holdout` 默认 `fraction=0.1, max_items=400`，按 record 留出。** 1200 行数据留出 80 行，样本量偏小，留出集指标波动会比较大（本次实验里 2B 留出集 83.0% 但测试集 78.25%，就是这个原因）。
4. **`xformers` 与 torch 2.14+cu130 不兼容**，unsloth 会自动回退到 PyTorch attention，功能正常。
5. `causal_conv1d` 未安装，推理走 PyTorch 回退实现，正确但偏慢。

## 显存占用

| 模型 | 4-bit 权重 | LoRA + 头 | 训练峰值 | 可用显存下限 |
|---|---|---|---|---|
| 0.8B | ~0.6 GB | 38.1M 参数 | 2.72 GB | ~4 GB |
| 2B | ~1.3 GB | 47.3M 参数 | 3.80 GB | ~5 GB |
| 4B | 4.36 GB | 64.5M 参数 | 7.40 GB | ~8 GB |

4B 的 4-bit 权重本身就占 4.36 GB，6 GB 余量下前向能过，但反向传播阶段（gradient checkpointing 重计算需同时容纳激活、梯度和 Triton 工作区）会 OOM，且与 batch size、序列长度无关——`bs=1` + `max_seq_length=1024` + 优化器状态卸载到 CPU 都试过，仍然不够。要跑 4B 需要至少 8 GB 可用显存。

## 许可

本仓库的代码以 MIT 许可发布。基座模型与数据集各自遵循其原始许可（Qwen3.5 系列为 Apache-2.0，typed-decisions 见其数据集页面）。
