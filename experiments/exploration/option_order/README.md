# BANKING77 候选顺序扰动

同一条客服消息，换一遍候选顺序，模型还会选同一意图吗？本实验把 77 个意图重新编号，比较基础模型、SFT、普通 Listwise 和逐样本重排训练的 Listwise。我们在华为云 Tesla V100S 32 GB 上完成了全部 3,080 条测试样本的原顺序与扰动评测。

**主要结果**　按结构化概率推理，普通 Listwise 在两个顺序间翻转 300 次，重排训练后翻转 102 次，减少 66%。两组在原顺序上分别答对 2,797 和 2,798 条。在本次固定排列下，重排训练使模型在扰动顺序上多答对 137 条。

[Word 报告](./候选顺序扰动实验报告.docx) · [纯文字报告](./候选顺序扰动实验报告.txt) · [四组对照表](./results.csv) · [项目实验计划](../../../docs/实验计划.md)

## 测试结果

同一组的两列准确率都以 3,080 为分母。变化量按未舍入的“扰动准确率 − 原始准确率”计算。翻转率只在两次都得到合法意图的样本中统计，覆盖率为这些样本占全测试集的比例。

| 模型 | 推理 | 原始准确率 | 扰动准确率 | 变化（百分点） | 翻转数 / 双合法数 | 翻转率 | 覆盖率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 基础模型 | 文本 | 20.68% | 22.05% | +1.36 | 2695 / 3080 | 87.50% | 100% |
| SFT | 文本 | 91.53% | 85.81% | −5.71 | 320 / 3080 | 10.39% | 100% |
| 普通 Listwise | 文本 | 89.68% | 85.68% | −3.99 | 277 / 2998 | 9.24% | 97.34% |
| 重排 Listwise | 文本 | 90.84% | 91.36% | +0.52 | 111 / 3080 | 3.60% | 100% |
| 基础模型 | 结构化 | 20.97% | 22.21% | +1.23 | 2683 / 3080 | 87.11% | 100% |
| SFT | 结构化 | 91.59% | 85.84% | −5.75 | 314 / 3080 | 10.19% | 100% |
| 普通 Listwise | 结构化 | 90.81% | 86.95% | −3.86 | 300 / 3080 | 9.74% | 100% |
| 重排 Listwise | 结构化 | 90.84% | 91.40% | +0.55 | 102 / 3080 | 3.31% | 100% |

普通 Listwise 文本生成的无效输出率为原顺序 1.62%、扰动后 1.14%，其余三组均为 0。只比较两组 Listwise 在两个顺序下都有效的 2,998 条样本，重排组翻转 109 次（3.64%）。CSV 另列相对变化、Macro-F1、平均延迟、无效率和 15 箱 ECE。空白表示该推理方式不适用此指标。所有观察仅针对种子 42 的一个测试排列。

## 运行记录

所有链接均指向 [本方向结果目录](../../../outputs/exploration/option_order/)。每个评测目录的 `run.json` 保存实际命令、模型、设备、数据和代码信息。下表链接直达 `analysis/summary.json`。

| 模型 | 训练来源与检查点 | 评测运行 |
| --- | --- | --- |
| Qwen3-0.6B | 基础权重 | [20261229-165310_s42](../../../outputs/exploration/option_order/inference/20261229-165310_s42/analysis/summary.json) |
| 普通 SFT | `outputs/training/sft/20261227-164924_s42` 第 2 轮 | [20261230-010328_s42](../../../outputs/exploration/option_order/inference/20261230-010328_s42/analysis/summary.json) |
| 普通 Listwise | `outputs/training/listwise/20261227-174654_s42` 第 3 轮 | [20261230-035922_s42](../../../outputs/exploration/option_order/inference/20261230-035922_s42/analysis/summary.json) |
| 重排 Listwise | [20261229-230238_s42](../../../outputs/exploration/option_order/listwise_shuffled/20261229-230238_s42/run.json) 第 3 轮 | [20261230-105100_s42](../../../outputs/exploration/option_order/inference/20261230-105100_s42/analysis/summary.json) |

- 四组均使用同一份 [permutations.json](../../../outputs/exploration/option_order/inference/20261229-165310_s42/analysis/permutations.json)，SHA-256 为 `ba4b0617c33c063cdcc8e58bf952eebabf9f6e742e6e8a5df3b1ae1cff15ccac`。云端仓库基点为 `2a61629`，运行源码指纹见各组 `implementation_sha256`。
- 逐条预测和指标保存在 `eval/test/{original,reordered/permutation-000}/{text_generation,structured_probability}/`。比较时按 `row` 对齐并核对 `gold_id`。`prediction_id`、`prediction_option_number` 和概率列都已还原到官方顺序，`generated_text` 保留当时显示的编号。
- 本地复核覆盖 16 份测试预测和 4 份验证预测，合计 53,284 行。逐条核对官方标签、生成编号映射、概率列和预测类别，复算 Accuracy、Macro-F1、无效率、ECE、翻转率与覆盖率。延迟取自各条件的 `metrics.json`。已核对测试集、训练集、验证集文件摘要及四轮训练排列摘要。

## 实现与训练

`perturbations.py` 保存双向位置映射。若新位置 j 对应官方意图 π(j)，则生成编号 j+1 映射为 π(j)，训练时的目标编号为 π⁻¹(y)+1。结构化决策累加各候选完整后缀在全词表上的逐 token 对数概率，再对 77 项做全局 softmax。`evaluate_order.py` 先还原标签，再比较两次预测。

`train_shuffled.py` 在每轮对每条训练样本重排一次。以 `training:<seed>:<epoch>:<row>` 的 8 字节 BLAKE2b 摘要派生随机种子，同步更新提示词、答案位置和前缀树目标路径。每轮用原顺序验证集的结构化准确率选优，并列取较早轮次。

| 轮次 | 训练损失 | 实际更新 / 尝试 | 验证准确率 | 验证 Macro-F1 | 验证 ECE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.1433 | 280 / 282 | 86.21% | 0.8624 | 0.0586 |
| 2 | 0.4526 | 282 / 282 | 88.01% | 0.8781 | 0.0735 |
| **3** | **0.3029** | **282 / 282** | **89.51%** | **0.8935** | **0.0327** |
| 4 | 0.2164 | 281 / 282 | 89.21% | 0.8918 | 0.0555 |

每轮完整遍历 9,002 条训练样本，用 1,001 条验证样本选优。训练共尝试 1,128 次更新，实际执行 1,125 次。交接目录保留训练配置、日志、四轮验证结果及 [最佳检查点](../../../outputs/exploration/option_order/listwise_shuffled/20261229-230238_s42/checkpoints/epoch-003/)，可直接用于评测。

## 复现步骤

在仓库根目录按 [华为云配置](../../../README.md) 和 [训练依赖](../../training/README.md) 准备环境。确认 `models/Qwen3-0.6B/`、三份 Parquet 和上表中的两个普通训练目录均可用。每个训练目录需包含 `run.json` 和选中轮次的适配器。模型精度为 FP16，候选批大小为 8，生成长度上限为 32。

### 环境与冒烟测试

```bash
cd /home/ma-user/work/banking77-structured-decision
source /home/ma-user/venvs/banking77/bin/activate
python -m unittest experiments.exploration.option_order.test_option_order -v
bash experiments/exploration/option_order/run_modelarts.sh smoke
```

冒烟测试使用 4 条验证样本检查两种推理，另用 18 条训练样本和 4 条验证样本检查训练、尾批与保存。输出写到 `outputs/cuda-smoke/`。在 ModelArts 保存自定义镜像，仓库、权重和结果放在持久卷。

### 复现本次单排列实验

```bash
MODULE=experiments.exploration.option_order
ROOT=outputs/exploration/option_order
PERM="$ROOT/inference/20261229-165310_s42/analysis/permutations.json"

python -m "$MODULE.evaluate_order" --data data/processed/test.parquet \
  --method both --device cuda --dtype auto --permutations "$PERM"

python -m "$MODULE.train_shuffled" --epochs 4 --device cuda --dtype auto \
  --batch-size 4 --gradient-accumulation 8 --seed 42
```

首次从零生成排列时，基础模型评测将 `--permutations "$PERM"` 换成 `--permutation-count 1 --permutation-seed 42`，再把 `PERM` 指向该轮次新保存的排列。下面的 `SHUFFLED` 指向本次交接结果，若重新训练则改为新打印的运行目录。

```bash
SHUFFLED="$ROOT/listwise_shuffled/20261229-230238_s42"
for RUN in outputs/training/sft/20261227-164924_s42 \
           outputs/training/listwise/20261227-174654_s42 "$SHUFFLED"
do
  python -m "$MODULE.evaluate_order" --run-dir "$RUN" --permutations "$PERM" \
    --data data/processed/test.parquet --method both --device cuda --dtype auto || break
done
```

三个模型都从各自 `run.json` 读取最佳检查点。每次评测生成独立的时间戳目录。只有 `status` 为 `complete` 且存在汇总和两种顺序的指标、预测文件时才纳入比较。`run_modelarts.sh full` 使用默认的 5 个排列，可用于追加实验。本报告采用上文的单排列命令。

### 中断恢复

训练中断时，在保有最近完整轮次适配器及 `training_state.pt` 的原工作目录执行下列命令。把 `RUN_DIR` 设为中断的训练目录。参数 4 表示目标总轮数，其他参数由原配置恢复。

```bash
python -m experiments.exploration.option_order.train_shuffled \
  --resume-from "$RUN_DIR" --epochs 4
```

交接包仅保留第 3 轮，已完成 4 轮的记录若要继续训练需另保留第 4 轮状态。推理脚本按模型重跑中断的评测，沿用同一份排列。
