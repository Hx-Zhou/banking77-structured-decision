# 基础后训练

从仓库根目录运行。按[项目 README](../../README.md)准备 Qwen3-0.6B、BANKING77 和 CUDA 版 PyTorch，再在同一个环境安装训练依赖。

```bash
python -m pip install -r experiments/training/requirements.txt
python -m pip check
```

[试跑与正式训练](#试跑与正式训练) · [训练参数](#训练参数) · [断点续训](#断点续训) · [检查点评测](#检查点评测) · [探索实验如何复用](#探索实验如何复用)

## 文件与数据流

| 文件 | 输入 | 职责与输出 |
| --- | --- | --- |
| [train.py](train.py) | 本地基础模型、训练和验证 Parquet、训练参数 | 初始化 LoRA、AdamW 和梯度累积，调用数据与损失模块。每次 optimizer update 实时更新终端进度条。每轮保存适配器并评估验证集，写出 `run.json`、`train.log`、检查点和验证结果。 |
| [data.py](data.py) | 分词器、客服文本、按当前选项顺序排列的标签表、真实标签 ID、候选后缀 token | `encode_examples()` 将基线提示词与正确后缀编码成 `TrainingExample`。`collate_examples()` 右侧补齐，返回含输入、掩码、标签 ID、目标 token 和对应 logits 位置的 `TrainingBatch`。 |
| [objectives.py](objectives.py) | 模型、`TrainingBatch`、设备。Listwise 初始化时还接收候选后缀 token | `SFTObjective` 计算答案 token 在全词表上的交叉熵。`ListwiseObjective` 构建候选前缀树，计算正确路径上局部归一化的负对数概率。两者分别返回损失总和，并提供归一化分母。 |
| [checkpoint_state.py](checkpoint_state.py) | 当轮进度、优化器、GradScaler 和随机状态 | 在适配器目录保存 `training_state.pt`，续训时恢复这些状态。同一运行目录只允许一个训练进程写入。 |
| [evaluate_checkpoint.py](evaluate_checkpoint.py) | 训练运行目录或基础模型和适配器路径、评测参数和数据 | 加载已选检查点，复用 `src/` 的两种推理和指标实现。返回逐条预测和指标，可写入 JSON、JSONL，也可单独返回结构化全局 softmax 前的候选分数。 |
| [requirements.txt](requirements.txt) | 已安装基础依赖的环境 | 固定训练所用的 Transformers、PEFT 和 Accelerate 版本。 |

训练时，`train.py` 用 `data.py` 整理批次，交给 `objectives.py` 计算损失，再按每组累积批次的实际分母更新 LoRA 参数。SFT 的分母是答案 token 数，Listwise 的分母是样本数。两种方法共用基线提示词和 `Best answer: [` 前缀，目标续写形如 `63]`。验证和测试的结构化推理沿用基线的全词表打分与 77 类全局归一化。

## 试跑与正式训练

### 小样本试跑

先用 18 条训练样本和 4 条验证样本检查两种方法的端到端流程。以下配置每种方法尝试 5 次更新，最后一次使用剩下的 2 条样本。终端进度条逐次显示 optimizer update、当前累计 loss、已处理样本数和跳过更新数。

```bash
python -m experiments.training.train --method sft --device cuda \
  --epochs 1 --batch-size 1 --gradient-accumulation 4 --train-limit 18 --validation-limit 4
python -m experiments.training.train --method listwise --device cuda \
  --epochs 1 --batch-size 1 --gradient-accumulation 4 --train-limit 18 --validation-limit 4
```

### 估时与全量训练

用拟定的正式批大小和梯度累积再试跑一次。例如，有效批大小为 32 时，设 `--train-limit 320` 可测 10 次更新。用 `train_seconds / update_attempts` 估算每次更新的耗时，再乘以全量每轮的更新次数。验证集耗时可按结构化验证的 `mean_latency_seconds × 1001` 另外估算，保存检查点也有开销。

本入口使用单卡，有效批大小等于 `batch-size × gradient-accumulation`。例如 `1 × 32` 与 `4 × 8` 都是 32。根据峰值显存选择单卡批大小，根据训练和验证耗时选择共同的整数 epoch 数。正式运行省略两个样本限制，每轮遍历全部 9,002 条训练样本、更新尾批，并在全部 1,001 条验证样本上评估。有效批大小为 32 时，每轮尝试 282 次更新。

以下命令按默认有效批大小 32、两轮训练举例。根据试跑替换批大小、累积步数和目标轮数。

```bash
python -m experiments.training.train --method sft --device cuda --epochs 2
python -m experiments.training.train --method listwise --device cuda --epochs 2
```

主实验统一学习率、有效批大小和轮数，以便比较训练目标。当前 AdamW 使用固定学习率 `2e-4`，全程无 warmup 或衰减。两种方法默认 LoRA 缩放为 `32 / 16 = 2`。

### 训练参数

| 参数 | 可选值或默认值 | 用途与选择 |
| --- | --- | --- |
| `--method` | 必填，`sft` 或 `listwise` | 选择训练目标。 |
| `--model` | `models/Qwen3-0.6B/` | 本地基础模型目录，包含权重、配置和分词器。正式对照使用相同版本。 |
| `--train-data` | `data/processed/train.parquet` | 训练集路径。正式训练默认使用全部 9,002 条。 |
| `--validation-data` | `data/processed/validation.parquet` | 每轮评估所用的验证集路径。两个 Parquet 均需有 `text`、`label` 列和一致的 77 类标签元数据。 |
| `--output-root` | `outputs/training/` | 运行目录的上级目录。脚本在其下创建 `<方法>/<run_id>/`。 |
| `--epochs` | 新建训练时必填，正整数 | 目标总轮数，包含已完成轮次。续训时省略则沿用运行记录中的目标。 |
| `--resume-from` | 已有训练运行目录，可省略 | 按 `run.json` 恢复最近完整轮次。续训命令只需此参数，可再用 `--epochs` 改目标总轮数。 |
| `--batch-size` | 正整数，默认 `1` | 单次放入设备的样本数，按峰值显存调整。 |
| `--gradient-accumulation` | 正整数，默认 `32` | 每次更新前累积的小批次数。每轮的尾批按实际样本或 token 数归一化。 |
| `--max-sequence-length` | 正整数，默认 `1024` | 训练序列的长度上限，包含提示词和答案。超限会报出样本行号，可提高上限以保留完整输入。 |
| `--learning-rate` | 正数，默认 `2e-4` | AdamW 的固定学习率。可在验证集选择，消融对照组沿用同一设置。 |
| `--weight-decay` | 非负数，默认 `0.01` | AdamW 的权重衰减。设为 `0` 可关闭。 |
| `--max-grad-norm` | 正数，默认 `1.0` | 在累积完成后、更新前裁剪梯度的范数上限。 |
| `--lora-rank` | 正整数，默认 `16` | LoRA 的秩，决定适配器容量和参数量。 |
| `--lora-alpha` | 正整数，默认 `32` | LoRA 的缩放参数，当前缩放系数为 `alpha / rank`。 |
| `--lora-dropout` | `[0, 1)`，默认 `0.05` | LoRA 分支的 dropout 概率。设为 `0` 可关闭。 |
| `--seed` | 非负整数，默认 `42` | 控制训练随机状态和数据打乱顺序。对照组使用相同种子。 |
| `--device` | `auto`、`cuda`、`cpu`，默认 `auto` | 自动优先选 CUDA。正式 GPU 训练可显式选 `cuda`，CUDA 不可用时会报错。 |
| `--dtype` | `auto`、`float32`、`float16`、`bfloat16`，默认 `auto` | 基础模型与 CUDA 混合精度设置。`auto` 在支持原生 BF16 的 CUDA 卡上用 BF16，V100S 用 FP16，CPU 按模型配置加载。 |
| `--train-limit` | 正整数，默认全量 | 只取训练集前 N 条用于试跑。 |
| `--validation-limit` | 正整数，默认全量 | 只评估验证集前 N 条用于试跑。正式实验省略时使用全部 1,001 条。 |
| `-h`、`--help` | 无 | 显示命令行帮助。 |

基础模型权重冻结。两种训练都在 `q_proj`、`k_proj`、`v_proj`、`o_proj`、`gate_proj`、`up_proj`、`down_proj` 上挂 LoRA，目标模块在 `LORA_TARGET_MODULES` 定义。用于消融的 LoRA 配置和训练预算应与各自的普通训练组对齐。

### 训练结果

启动时会打印实际运行目录，例如 `outputs/training/sft/20261226-203015_s42/`。运行 ID 由时间和随机种子自动生成。

| 产物 | 内容 |
| --- | --- |
| `run.json` | 基础模型与数据校验记录、命令、训练和评测配置、完整轮次记录及 `best_checkpoint`。验证集结构化 Accuracy 最高的轮次入选，并列时选较早的一轮。 |
| `train.log` | 每 25 次更新和 epoch 结束写一条进度记录。`train_seconds` 是单轮训练耗时，单位为秒。CUDA 上 `train_peak_allocated_bytes` 是 PyTorch 张量峰值显存，单位为字节。`update_attempts`、`optimizer_updates` 和 `skipped_updates` 分别记录更新尝试、实际更新和跳过的次数。 |
| `checkpoints/epoch-NNN/` | `adapter_model.safetensors` 和 `adapter_config.json` 用于评测，`training_state.pt` 用于恢复训练。 |
| `eval/validation/epoch-NNN/structured_probability/` | `metrics.json` 保存该轮验证集的 Accuracy、Macro-F1、ECE 和平均推理延迟。`predictions.jsonl` 保存每条样本的真实标签、预测标签和 77 类概率。 |

### 断点续训

把示例路径换成训练日志打印的运行目录。以下分别演示继续原定轮数和延长至指定总轮数。

```bash
# 中断后继续原定轮数
python -m experiments.training.train \
  --resume-from outputs/training/sft/20261226-203015_s42

# 先跑完 2 轮后，将目标延长到总共 4 轮
python -m experiments.training.train \
  --resume-from outputs/training/sft/20261226-203015_s42 --epochs 4
```

续训从 `run.json` 中**最近完成的轮次**恢复适配器、AdamW、GradScaler 和 Python、PyTorch、CUDA 及 DataLoader 的随机状态。只有目标总轮数可以通过命令行覆盖。基础模型、数据路径、设备类型、精度和试跑样本限制均继承原设置。试跑转正式训练时，应省略两个样本限制并新建运行。

一轮训练、验证和状态保存都结束后，才将其记入 `run.json`。中途停止时从该轮开头重跑，残留的检查点和验证输出转存至该运行的 `incomplete/`。若第一轮中断但已有 `run.json`，同样可以重跑。旧版只保存适配器的运行仍可评测，续训需要新版保存的训练状态。

## 检查点评测

将示例中的目录换成训练命令打印的实际路径。默认读取按验证集选出的 `best_checkpoint`，在全部 3,080 条官方测试样本上跑两种决策。若要比较不同轮次，可以用 `--adapter` 指定该轮目录；重复评测时指定新输出目录。

```bash
python -m experiments.training.evaluate_checkpoint \
  --run-dir outputs/training/sft/20261226-203015_s42 --device cuda
```

| 参数 | 可选值或默认值 | 用途与选择 |
| --- | --- | --- |
| `--run-dir` | 训练运行目录，可省略 | 读取 `run.json`，恢复基础模型、所选适配器和评测设置。 |
| `--model` | 本地模型目录，可省略 | 显式指定基础权重路径。省略时优先使用训练记录中的可用路径，其次使用仓库默认模型。跨机器可用它指向同一份权重。 |
| `--adapter` | LoRA 检查点目录，可省略 | 指定含 `adapter_config.json` 和 `adapter_model.safetensors` 的目录。传入时覆盖训练记录中的所选检查点。省略 `--run-dir` 和 `--adapter` 可评测基础模型。 |
| `--data` | `data/processed/test.parquet` | 评测数据路径。可改为 `data/processed/validation.parquet` 做验证集实验。 |
| `--output-dir` | 指定新目录。使用 `--run-dir` 时默认写入其 `eval/<数据文件名去掉扩展名>/` | 评估产物的上级目录。独立评测或探索组复测其他成员的检查点时应填自己的新目录。命令会拒绝已存在的目录。 |
| `--method` | `text`、`structured`、`both`，默认 `both` | 选择文本生成式、结构化概率或两种推理。 |
| `--device` | `auto`、`cuda`、`cpu` | 显式值优先，其次继承训练记录，独立运行默认 `auto`。 |
| `--dtype` | `auto`、`float32`、`float16`、`bfloat16` | 显式值优先，其次继承训练记录，独立运行默认 `auto`。比较延迟时统一 GPU 和精度。 |
| `--max-new-tokens` | 正整数，默认继承运行记录或使用 `32` | 文本生成最多续写的 token 数，正式对照沿用基线的 `32`。 |
| `--candidate-batch-size` | 正整数，默认继承运行记录或使用 `8` | 结构化推理每批并行打分的候选数，调小可降低峰值显存。比较延迟时沿用基线的 `8`。 |
| `--limit` | 正整数，默认全量 | 按顺序取前 N 条样本用于试跑。 |
| `-h`、`--help` | 无 | 显示命令行帮助。 |

输出目录下的 `evaluation.json` 记录实际评测参数，两种方法各有一个策略目录，保存 `metrics.json` 和 `predictions.jsonl`。推理及指标口径见[基线说明](../../src/README.md)。

## 探索实验如何复用

探索组在自己的目录维护入口、数据变换和附加损失。可直接调用默认训练循环，也可在自定义循环里复用数据编码、损失和检查点评测。

| 复用接口 | 怎样使用 |
| --- | --- |
| `data.encode_examples()` 和 `data.collate_examples()` | 公共编码和批量整理。每条 `TrainingExample` 包含提示词、正确答案 token 和标签 ID。调整选项顺序时，用变换后的标签表构造提示词，并把真实标签 ID 转换为新位置。 |
| `objectives.SFTObjective` 和 `objectives.ListwiseObjective` | 选一个作为主损失。Listwise 初始化时传入编号候选的 token 路径。可以直接调用对应损失，也可包装以合并自己的可微辅助损失。 |
| `train.LORA_TARGET_MODULES` 和 `train.train_one_epoch()` | 复用七个 LoRA 目标模块和单轮训练流程。调用方提供模型、批次迭代器、目标函数、优化器、GradScaler、精度和梯度累积设置，得到损失、样本数和实际更新次数。多轮调度、验证及适配器保存由探索入口负责。 |
| `resolve_training_run()` 和 `load_evaluation_model()` | 前者返回基础模型路径、所选适配器路径和评测设置。后者将适配器挂到基础模型上，返回模型、分词器和设备。可直接用 `load_evaluation_model(*resolve_training_run(run_dir))`。 |
| `evaluate_model()` 和 `structured_log_scores()` | 前者返回两种策略的指标和逐条预测，可传入自己的输出目录。后者返回候选序列对数分数，顺序与传入的选项列表一致，用于校准和负例挖掘。根据需要重排或映射后再汇总指标。 |

复用 `train_one_epoch()` 时，自定义目标需要实现 `normalizer(batch) -> int` 和 `__call__(model, batch, device) -> Tensor`。前者返回这一小批的正整数归一化分母，后者返回**可反传的标量损失总和**。循环会用累积组的实际分母统一归一化，尾批也参与更新。若主损失和辅助损失需要各自独立的分母、批次字段或更新时机，由探索组选择合适的封装或训练循环。

- **温度校准**复用模型加载和分数接口，在验证集拟合温度，在测试集评估校准前后的概率。
- **候选顺序扰动**自行实现重排和标签映射。做扰动训练时可以复用默认损失和循环。推理后将预测编号和概率列映射回官方标签顺序，再计算跨排列的翻转率和准确率。
- **困难负例**使用分数接口离线挖掘，将负例信息接入自己的批次和排序损失，再与普通训练对照。
- **KL 正则**自行计算参考分布与可微的训练分布，与普通 Listwise 损失组合。用于评测和挖掘的 `structured_log_scores()` 走无梯度推理，训练时的排序或 KL 损失需要自行构造可反传的分数。

各组沿用统一的 LoRA 适配器格式，把新产物写到自己的运行目录。目录及对照规则见[实验目录规范](../../docs/实验目录规范.md)。
