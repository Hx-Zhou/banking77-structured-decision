# BANKING77 温度校准

[第 5.1 节小报告](section-5.1.md) · [结果表](results.csv) · [测试集可靠性图](reliability.svg) · [验证集轮次对比](epochs.svg)

从仓库根目录运行。使用 Python 3.12 和 NumPy 2.3.5 验证过，已有全部概率，无需加载模型或使用 GPU。

```bash
M=experiments.exploration.temperature_calibration
ID="$(date +%Y%m%d-%H%M%S)_s42"
python3 -m unittest "$M.test_calibration" -v
python3 -m "$M.run" --seed 42 --run-id "$ID" --final
python3 -m "$M.verify" "$ID"
python3 -m "$M.visualize" "$ID"
```

## 输入

以团队仓库提交 `03bf300e` 为基准，使用同一类别顺序下的 77 维结构化概率。

- 基础模型 Qwen3-0.6B 的验证集预测由本实验补跑，保存在 [inputs/base/validation/structured_probability](inputs/base/validation/structured_probability) 中，含推理设置、权重和数据摘要。测试集读取 `outputs/baselines/structured_probability/`。
- SFT 读取 `outputs/training/sft/20261227-164924_s42/`，Listwise 读取 `outputs/training/listwise/20261227-174654_s42/`。读取各自的四轮验证结果以及 run.json 指定检查点对应的测试结果。
- 省略 `--final` 只执行两个微调模型的验证分析。完整复现和核验请按上方命令运行。

## 输出与复核

每次使用新的运行编号，输出到 `outputs/exploration/temperature_calibration/<model>/<ID>/`。每个 run.json 保存数据和代码摘要、分折参数、全验证集拟合值、测试结果及配对重采样区间。verify 会重新拟合，核验数据摘要、标签、概率、类别和各项指标。

三个模型共用的汇总表和图片分别生成在 `sft/<ID>/analysis/results.csv` 与 `sft/<ID>/analysis/figures/` 下。本目录保留汇总表和报告引用的两张图。

- `uncalibrated`、`calibrated`、`adaptive` 分别对应原始概率、全局温度、熵自适应温度。基础模型的 epoch 记作 0。
- `validation_fit_nll` 为全验证集拟合值。另存的 `validation_oof` 使用分层五折，每条数据均由未使用该条数据拟合的温度评测。
- 全局温度可读 `test_median_T`，其数值等于 exp(b)。自适应温度的该列为测试样本温度的中位数。`high_count` 和 `high_wrong` 以置信度 0.95 为阈值，表中 ECE 区间相对于同模型原始概率计算。
