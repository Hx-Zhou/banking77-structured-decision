# BANKING77｜Listwise 训练中的 KL 正则化

本实验研究一个问题：微调 Qwen3-0.6B 后，能否在保持意图分类准确率的同时，减少模型对 77 个候选类别的概率分布相对于基础模型的偏移？

在 1,001 条验证样本上，加入 KL 正则项后，模型比普通 Listwise 少答对 1 条，平均前向 KL 散度由 8.0071 降至 2.4281，ECE 由 0.0656 降至 0.0306。两组均按验证集准确率选取第 3 轮检查点。

## 1. 方法与对照

对同一条客户咨询，使用相同的提示词、候选顺序和答案格式。数据标签为 0–76，对应提示词中的选项 1–77。答案包含右括号，例如 `12]`。每个前缀只在合法后继 token 之间做局部归一化，沿路径累加对数概率，得到每个候选类别的对数概率。

- **参考分布**：切换到评测模式，临时禁用 LoRA，并关闭梯度记录，得到冻结基础模型的分布 $p_0$。
- **训练分布**：恢复训练模式，启用 LoRA，计算可反向传播的分布 $p_\\theta$。
- **训练目标**：普通 Listwise 对应 $\\lambda=0$，实验组固定 $\\lambda=0.1$。每条样本的损失为

$$
L(x,y)=-\\log p_\\theta(y\\mid x)+\\lambda\\sum_{i=1}^{77}p_0(i\\mid x)
\\log\\frac{p_0(i\\mid x)}{p_\\theta(i\\mid x)}.
$$

`objective.py` 将多个分支前缀拼入同一次前向计算，用注意力掩码隔离不同分支。单个后继的局部概率恒为 1，无需额外计算。目标函数返回批内损失之和，训练循环再按梯度累积组内的实际样本数归一化。首批会检查参考分布的概率和，并与公共 Listwise 实现核对正确路径损失。

## 2. 文件与环境

以下命令均从仓库根目录执行。环境安装见[根目录 README](../../../README.md)，公共训练接口见[训练说明](../../training/README.md)。

| 文件 | 用途 |
|---|---|
| `objective.py` | 计算树分布、正确类别损失及前向 KL |
| `train.py` | 基于公共训练流程实现 KL 训练、验证、保存与续训 |
| `start.sh` | 安装依赖、检查模型、冒烟测试并启动正式训练 |
| `evaluate_kl.py` | 比较基础模型、普通 Listwise 和 Listwise + KL |
| `EVALUATION.md` | 评测命令及输出说明 |

| 项目 | 正式实验配置 |
|---|---|
| 平台 | 华为云 ModelArts，单卡 Tesla V100S-PCIE-32GB，FP16 |
| 软件 | Python 3.10，PyTorch 2.5.1+cu121，Transformers 4.57.6，PEFT 0.18.1 |
| 模型 | `models/Qwen3-0.6B/`，包含基础权重、配置及分词器 |
| 数据 | `data/processed/` 下的 train、validation、test 三份 Parquet 文件，分别为 9,002、1,001、3,080 条 |
| LoRA | r=16，alpha=32，dropout=0.05，覆盖注意力与 MLP 的七个投影层 |
| 优化器 | AdamW，恒定学习率 2e-4，权重衰减 0.01，最大梯度范数 1.0 |
| 训练预算 | 4 轮，单卡批大小 4，梯度累积 8 步，有效批大小 32，随机种子 42 |
| 检查点选择 | 每轮验证，选结构化 Accuracy 最高的一轮，并列时取较早轮次 |

## 3. 复现训练

已有完整检查点时可直接进入第 4 节。以下命令假设已按团队说明配置虚拟环境并下载模型。若已通过 `start.sh` 启动训练，无需重复执行。

```bash
source /home/ma-user/venvs/banking77/bin/activate
TRAIN=experiments.exploration.kl_regularization.train
OUT=outputs/exploration/kl_regularization
```

先用独立目录试跑。小样本试跑采用 128 条训练样本、4 条验证样本，梯度累积设为 1，确保有多次更新机会。检查日志中的 `optimizer_updates` 大于 0，并确认验证完成。

```bash
python -m "$TRAIN" --method listwise_kl --kl-weight 0.1 --device cuda \
  --epochs 1 --batch-size 4 --gradient-accumulation 1 --seed 42 \
  --train-limit 128 --validation-limit 4 --output-root "$OUT/smoke"
```

正式训练从基础权重开始，不加载普通 Listwise 或冒烟测试的适配器。

```bash
python -m "$TRAIN" --method listwise_kl --kl-weight 0.1 --device cuda \
  --epochs 4 --batch-size 4 --gradient-accumulation 8 --seed 42
```

训练产物位于 `outputs/exploration/kl_regularization/listwise_kl/<run_id>/`。其中 `run.json` 记录运行参数、每轮结果与最佳检查点，`train.log` 记录训练日志。续训示例如下，将目录名替换为实际运行编号。

```bash
python -m "$TRAIN" --resume-from "$OUT/listwise_kl/<run_id>" --epochs 4
```

续训从最近完整轮次恢复，4 表示目标总轮数。续训前保留该轮的适配器和 `training_state.pt`。交接时按团队约定仅上传最佳检查点目录，另附配置、日志和评测结果。

## 4. 对照评测

普通 Listwise 默认读取 `outputs/training/listwise/20261227-174654_s42/` 的 `run.json` 和 `checkpoints/epoch-003/`。KL 实验默认自动选择唯一有最佳检查点的正式运行。若存在多次运行，在命令后追加 `--kl-run outputs/exploration/kl_regularization/listwise_kl/<run_id>`。

```bash
source /home/ma-user/venvs/banking77/bin/activate
EVAL=experiments.exploration.kl_regularization.evaluate_kl
python -m "$EVAL" --mode smoke
python -m "$EVAL" --mode validation
```

确认两组均训练满 4 轮并固定设置后，单独运行正式测试，避免其他计算任务占用同一 GPU。

```bash
python -u -m "$EVAL" --mode test
```

| 模式 | 数据与输出 |
|---|---|
| smoke | 验证集前 4 条，用于检查三个模型能否加载和完成评测 |
| validation | 全部验证样本重新计算 KL，复用两个训练组最佳轮次的分类指标，不重复测时 |
| test | 全部测试样本重新计算三个模型的分类指标、延迟及 KL |

**两种概率口径**：Accuracy、Macro-F1、ECE 与平均推理延迟沿用公共结构化推理流程。该流程基于全词表 token 概率计算完整候选序列分数，再在 77 个候选间归一化。ECE 使用 15 个等宽区间。平均前向 KL 则使用与训练一致的树局部归一化分布，按样本取算术平均，使用自然对数，单位为 nat。延迟不包含额外的 KL 计算时间。

输出位于 `outputs/exploration/kl_regularization/comparisons/<时间戳>_<模式>/`。查看 `comparison.json` 核对模型路径、数据和硬件，查看 `summary.csv` 获取汇总指标。每个模型的 `.npz` 保存逐样本对数概率、标签和 KL。正式测试还保存分类指标和逐条预测。进度条仅覆盖树分布计算，汇总表出现三个模型的数据行后再读取完整结果。

## 5. 实验结果

### KL 实验组各轮验证结果

| 轮次 | Accuracy | Macro-F1 | ECE | 平均推理延迟（秒/条） |
|---|---:|---:|---:|---:|
| 1 | 82.92% | 0.8213 | 0.0428 | 0.7562 |
| 2 | 87.31% | 0.8686 | 0.0344 | 0.7454 |
| **3（入选）** | **88.71%** | 0.8795 | 0.0306 | 0.7457 |
| 4 | 88.51% | 0.8801 | 0.0210 | 0.7466 |

第 4 轮的 ECE 更低，Macro-F1 略高。根据预先约定的准确率规则，仍采用第 3 轮进行对照。

### 验证集对照（1,001 条）

| 方法 | Accuracy ↑ | Macro-F1 ↑ | ECE ↓ | 平均前向 KL ↓ |
|---|---:|---:|---:|---:|
| 普通 Listwise | 88.81% | 0.8892 | 0.0656 | 8.0071 |
| Listwise + KL | 88.71% | 0.8795 | 0.0306 | 2.4281 |

加入 KL 正则后，正确分类数由 889 降至 888，Macro-F1 下降约 0.0097。平均前向 KL 降低约 69.7%，ECE 降低约 53.3%。本次验证结果显示，模型对候选类别的概率分配更接近基础模型，预测置信度与实际正确率也更吻合。

### 测试集对照（3,080 条）

| 方法 | Accuracy ↑ | Macro-F1 ↑ | ECE ↓ | 平均前向 KL ↓ | 平均推理延迟（秒/条）↓ |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 20.97% | 0.1639 | 0.4505 | 0.0000 | 0.4501 |
| 普通 Listwise | 90.81% | 0.9083 | 0.0477 | 7.9771 | 0.7305 |
| Listwise + KL | 90.49% | 0.9010 | 0.0265 | 2.3889 | 0.7219 |

与普通 Listwise 相比，KL 组在 3,080 条测试样本中少答对 10 条（2,797 → 2,787），准确率下降 0.32 个百分点，Macro-F1 下降 0.0072。平均前向 KL 降低约 70.05%，ECE 降低约 44.46%。

逐条对照显示，KL 组纠正了普通组的 104 个错误，同时将普通组答对的 114 条判错。两组共有 276 条预测不同，其中 58 条两组均答错。

get_physical_card 类别的 40 条测试文本全部提到 PIN。普通组答对 37 条，KL 组将 40 条全部预测为 change_pin。基础模型也有 37 条预测为 change_pin。类别名称与文本语义存在差异，保留基础模型偏好可能加剧混淆，但仅凭本次对照无法确认原因。

数据来源：`comparisons/20270102-003645_test/` 下的汇总表、逐样本预测和分布文件。

### 解释范围

本实验只比较一个随机种子和一个正则化系数，无法确定最优系数或跨种子的稳定性。较小的 KL 表示 BANKING77 任务内分布偏移较小。判断通用语言或推理能力是否得到保留，还需在独立任务上验证。
