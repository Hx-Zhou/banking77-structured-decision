## 5.2　候选顺序扰动

**研究问题。** 当客服消息和 77 个候选意图保持一致，只改变候选的显示顺序和编号时，模型的预测与准确率会如何变化？训练时随机重排能否在保持原顺序准确率的同时降低预测翻转率？

### 实验设计

在 BANKING77 官方测试集的 3,080 条样本上，分别评估基础 Qwen3-0.6B、普通 SFT（第 2 轮）、普通 Listwise（第 3 轮）和重排 Listwise（第 3 轮）。每组均运行贪心文本生成与结构化概率推理。原顺序按官方标签 ID 显示，扰动顺序为用 Python `random.Random(42).shuffle` 生成并保存的 **1 个固定排列** `permutation-000`。四组模型、两种推理方式及所有测试样本共享这份排列。评测均在华为云 Tesla V100S 32 GB 上以 FP16 进行，文本生成最多续写 32 个 token，结构化候选批大小为 8。

设零基新位置 $j$ 上的官方标签 ID 为 $\pi(j)$。提示词按新位置重新编号为 1–77，文本输出编号 $k$ 还原为 $\pi(k-1)$，结构化预测及 77 维概率也按同一映射还原到官方标签顺序。例如，`getting_virtual_card` 从第 41 项移到第 9 项，两种顺序下分别输出 41 和 9 仍是同一个意图。所有指标基于还原后的官方 ID 计算。

**训练对照。** 普通 Listwise 固定候选顺序，重排 Listwise 每轮为每条训练样本重新采样顺序，并把正确答案编号改为 $\pi^{-1}(y)+1$，同步更新前缀树上的目标路径。两组从相同基础模型出发，使用相同的 Tree-Factorized Listwise 损失、9,002 条训练样本和 1,001 条验证样本。训练配置统一为 LoRA 秩 16、缩放参数 32、dropout 0.05，AdamW 学习率 $2\times10^{-4}$、权重衰减 0.01、梯度裁剪 1.0，最大序列长度 1,024，单卡批大小 4、梯度累积 8，种子 42。两组均**训满 4 轮**，各尝试 1,128 次更新，实际更新分别为 1,126 和 1,125 次。按原顺序验证集的结构化准确率选优，并列取较早轮次。重排组四轮验证准确率为 86.21%、88.01%、89.51% 和 89.21%，因此测试第 3 轮。SFT 用作顺序敏感性的参考组，未额外训练重排 SFT。

### 测试结果

准确率以全部 3,080 条样本为分母，无效输出计错。**翻转率**为原顺序和扰动顺序均得到合法预测、且官方类别发生改变的条数，除以两次预测都合法的条数。**有效预测覆盖率**为双合法条数占 3,080 条的比例。文本无效输出率分别按两种顺序单独计算，分母均为 3,080。准确率变化按未舍入数值计算。

| 模型／训练设置 | 推理策略 | 原顺序 Accuracy | 扰动顺序 Accuracy | 变化（百分点） | 翻转率（次数／双合法数） | 有效预测覆盖率 | 文本无效输出率（原／扰） | 产物 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 基础模型 | 文本生成 | 20.68% | 22.05% | +1.36 | 87.50%（2,695／3,080） | 100.00% | 0.00%／0.00% | [A](#artifacts) |
| 基础模型 | 结构化概率 | 20.97% | 22.21% | +1.23 | 87.11%（2,683／3,080） | 100.00% | — | [A](#artifacts) |
| 普通 SFT | 文本生成 | 91.53% | 85.81% | −5.71 | 10.39%（320／3,080） | 100.00% | 0.00%／0.00% | [B](#artifacts) |
| 普通 SFT | 结构化概率 | 91.59% | 85.84% | −5.75 | 10.19%（314／3,080） | 100.00% | — | [B](#artifacts) |
| 普通 Listwise | 文本生成 | 89.68% | 85.68% | −3.99 | 9.24%（277／2,998） | 97.34% | 1.62%／1.14% | [C](#artifacts) |
| 普通 Listwise | 结构化概率 | 90.81% | 86.95% | −3.86 | 9.74%（300／3,080） | 100.00% | — | [C](#artifacts) |
| 重排 Listwise | 文本生成 | 90.84% | 91.36% | +0.52 | 3.60%（111／3,080） | 100.00% | 0.00%／0.00% | [D](#artifacts) |
| 重排 Listwise | 结构化概率 | 90.84% | 91.40% | +0.55 | 3.31%（102／3,080） | 100.00% | — | [D](#artifacts) |

### 结果解读

**候选顺序会改变个体预测和总体准确率。** 基础模型的准确率小幅上升，但两种推理的预测翻转率都超过 87%，说明仅看准确率变化会掩盖逐条预测的不稳定。SFT 和普通 Listwise 的翻转率明显低于基础模型，但扰动后两种推理的准确率仍明显下降。

**在此排列下，训练重排改善了稳定性，且保留原顺序表现。** 结构化推理中，普通与重排 Listwise 在原顺序上分别答对 2,797 和 2,798 条，扰动后分别答对 2,678 和 2,815 条。重排组原顺序多答对 1 条，扰动后多答对 137 条（+4.45 个百分点）。翻转从 300 次降到 102 次（9.74% 降至 3.31%），其中由正确变错误的次数从 185 降到 30。文本生成也呈现相同趋势。在两组模型、两种顺序都预测合法的 2,998 条共同样本上，翻转由 277 次降至 109 次（9.24% 降至 3.64%），该比较使用相同分母。

**额外指标。** 结构化概率推理下，普通 Listwise 的 Macro-F1 为 0.9083 → 0.8653，ECE 为 0.0477 → 0.0748，平均延迟为 0.727 → 0.728 秒／条。重排 Listwise 对应为 0.9082 → 0.9137、0.0257 → 0.0125 和 0.741 → 0.740 秒／条。箭头均表示原顺序到扰动顺序，延迟取自本节对应评测。

**局限。** 本实验只用一个测试排列和一个训练种子，无法估计不同排列或种子下的平均收益。位置和编号同时变化，也无法从本次设计中分离两者的作用。

<a name="artifacts"></a>

### 复现与产物

下列路径相对仓库根目录。探索评测的原始产物保存在本次实验归档 `option_order_final.zip`，本次提交包含小报告。普通 SFT 和普通 Listwise 的对照训练记录位于主仓库。

| 标识 | 模型来源 | 评测汇总路径 |
|---|---|---|
| A | `models/Qwen3-0.6B` 基础权重 | `outputs/exploration/option_order/inference/20261229-165310_s42/analysis/summary.json` |
| B | [普通 SFT](../../../outputs/training/sft/20261227-164924_s42/run.json)，`checkpoints/epoch-002` | `outputs/exploration/option_order/inference/20261230-010328_s42/analysis/summary.json` |
| C | [普通 Listwise](../../../outputs/training/listwise/20261227-174654_s42/run.json)，`checkpoints/epoch-003` | `outputs/exploration/option_order/inference/20261230-035922_s42/analysis/summary.json` |
| D | `outputs/exploration/option_order/listwise_shuffled/20261229-230238_s42`，`checkpoints/epoch-003` | `outputs/exploration/option_order/inference/20261230-105100_s42/analysis/summary.json` |

每个评测目录的 `run.json` 记录实际命令、版本、模型和硬件。两种顺序的 `metrics.json` 与 `predictions.jsonl` 位于 `eval/test/{original,reordered/permutation-000}/{text_generation,structured_probability}/`。D 的训练目录含 `run.json`、训练日志与各轮验证结果。评测排列文件位于 A 的 `analysis/permutations.json`，SHA-256 为 `ba4b0617c33c063cdcc8e58bf952eebabf9f6e742e6e8a5df3b1ae1cff15ccac`。其中 `position_to_label_id` 如下，数组第 $k-1$ 项对应提示词编号 $k$。

```text
33, 47, 8, 30, 46, 36, 49, 15, 40, 39, 29, 56, 61, 66, 52, 7, 59,
25, 58, 18, 64, 19, 20, 55, 50, 73, 57, 65, 42, 51, 23, 2, 16, 53,
22, 60, 24, 5, 6, 43, 70, 9, 48, 21, 63, 67, 10, 0, 71, 37, 72,
62, 26, 34, 44, 41, 45, 12, 74, 1, 38, 32, 76, 27, 68, 75, 4, 54,
11, 69, 13, 17, 28, 31, 35, 3, 14
```

使用归档中的探索代码和排列文件，从仓库根目录运行以下命令。基础模型也可用 `--permutation-count 1 --permutation-seed 42` 生成相同排列，再供其他组复用。

```bash
MODULE=experiments.exploration.option_order
DATA=data/processed/test.parquet
PERM=outputs/exploration/option_order/inference/20261229-165310_s42/analysis/permutations.json

python -m "$MODULE.evaluate_order" --method both --device cuda --dtype auto \
  --data "$DATA" --permutations "$PERM"
python -m "$MODULE.train_shuffled" --device cuda --dtype auto --epochs 4 \
  --batch-size 4 --gradient-accumulation 8 --seed 42

# 如果上一步重新训练，替换 SHUFFLED 为训练命令打印的新目录。
SHUFFLED=outputs/exploration/option_order/listwise_shuffled/20261229-230238_s42
for RUN in outputs/training/sft/20261227-164924_s42 \
           outputs/training/listwise/20261227-174654_s42 "$SHUFFLED"
do
  python -m "$MODULE.evaluate_order" --run-dir "$RUN" --permutations "$PERM" \
    --data "$DATA" --method both --device cuda --dtype auto || break
done
```
