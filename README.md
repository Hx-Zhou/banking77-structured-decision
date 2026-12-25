# BANKING77 结构化决策与后训练

使用 Qwen3-0.6B 对银行客服消息做 77 类意图识别。当前已实现数据划分、文本生成式决策、结构化概率决策及基线评测。SFT 和 Listwise Decision Training 是后续训练任务。

## 快速开始

从仓库根目录运行。使用 NVIDIA GPU 时，先安装与显卡驱动兼容的 CUDA 版 PyTorch。[PyTorch 安装指南](https://pytorch.org/get-started/locally/)

```bash
pip install -r requirements.txt
```

将模型权重、配置和分词器文件放入 `models/Qwen3-0.6B/`。如果需要重新生成处理后的数据，先将原始训练集和测试集放入 `data/raw/banking77/data/`，再运行 `python src/prepare_data.py`。[模型来源](https://huggingface.co/Qwen/Qwen3-0.6B) · [数据来源](https://huggingface.co/datasets/PolyAI/banking77) · [原始文件说明](data/raw/banking77/README.md)

在目标 CUDA 机器上运行两种基线，默认评估完整测试集。

```bash
python src/run_baselines.py --device cuda
```

指标和逐条预测按策略保存到 `outputs/baselines/`。试跑命令、参数和输出字段见[基线运行说明](src/README.md)，各指标的含义和计算口径见[评测指标](src/README.md#评测指标)。

## 项目目录

| 目录 | 内容 |
| --- | --- |
| `docs/` | 选题说明和课程评分标准 |
| `data/raw/` | 原始 BANKING77 文件 |
| `data/processed/` | 9,002 条训练样本、1,001 条验证样本、3,080 条官方测试样本 |
| `models/` | 本地模型权重和分词器 |
| `src/` | 数据划分、两种推理方法和评测代码 |
| `configs/` | 预留给训练和实验配置。当前基线使用命令行参数 |
| `outputs/` | 指标、预测等实验产物 |
| `reports/` | 实验分析和报告材料 |

验证集从原始训练集按 77 个标签分层抽取约 10%，随机种子为 42。使用验证集调试和选参数，保留官方测试集用于最终评估。[数据划分说明](data/processed/README.md)
