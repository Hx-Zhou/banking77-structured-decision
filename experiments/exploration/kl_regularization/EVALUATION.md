# KL 评测
在 KL-Start 项目根目录解压补充包。不要覆盖共享文件。使用同一虚拟环境，训练结束后单独运行。
```bash
source /home/ma-user/venvs/banking77/bin/activate
mod=experiments.exploration.kl_regularization.evaluate_kl
python -m "$mod" --mode smoke
python -m "$mod" --mode validation
# 确定实验设置并完成两组四轮训练后才执行
nohup python -u -m "$mod" --mode test > kl-test.log 2>&1 < /dev/null &
```
多个运行时追加 --kl-run outputs/exploration/kl_regularization/listwise_kl/实际运行目录名。--batch 仅调整树分布计算批大小。
- smoke 用验证集前 4 条检查三个模型，禁止作为正式结果。
- validation 在 1001 条验证样本上计算树分布 KL，读取训练日志中的最佳结构化分类指标。基础模型分类和各组延迟留空。未满四轮时只能作为阶段性诊断。
- test 在 3080 条测试样本上对三个模型重新运行共享结构化评测。保持独占同一 GPU，检查 comparison.json 中硬件和精度。测试耗时较长。
- outputs/exploration/kl_regularization/comparisons/时间_模式/ 保存 summary.csv、comparison.json 和逐样本 npz（自然对数概率、标签、KL）。检查三行齐全。KL 越小表示该数据集上的分布越接近基础模型。校准与准确率单独分析。共享推理分数和树局部归一化分布用途不同。
- 仅提交自己目录的新增文件和约定产物。普通 Listwise 检查点来自团队原仓库，无需重复提交。
