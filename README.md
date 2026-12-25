# BANKING77 结构化决策与后训练

使用 Qwen3-0.6B 对银行客服消息做 77 类意图识别。当前已实现数据划分、文本生成式决策、结构化概率决策及基线评测。SFT 和 Listwise Decision Training 是后续训练任务。

## 快速开始

从仓库根目录运行。使用 NVIDIA GPU 时，先安装与显卡驱动兼容的 CUDA 版 PyTorch。[PyTorch 安装指南](https://pytorch.org/get-started/locally/) · [华为云配置](#华为云环境配置)

```bash
pip install -r requirements.txt
```

将模型权重、配置和分词器文件放入 `models/Qwen3-0.6B/`。如果需要重新生成处理后的数据，先将原始训练集和测试集放入 `data/raw/banking77/data/`，再运行 `python src/prepare_data.py`。[模型来源](https://huggingface.co/Qwen/Qwen3-0.6B) · [数据来源](https://huggingface.co/datasets/PolyAI/banking77) · [原始文件说明](data/raw/banking77/README.md)

在目标 CUDA 机器上运行两种基线，默认评估完整测试集。

```bash
python src/run_baselines.py --device cuda
```

指标和逐条预测按策略保存到 `outputs/baselines/`。试跑命令、参数和输出字段见[基线运行说明](src/README.md)，各指标的含义和计算口径见[评测指标](src/README.md#评测指标)。

## 华为云环境配置

以下命令适用于 ModelArts 的 PyTorch 2.1.0 / CUDA 12.1 / Python 3.10 镜像和 Tesla V100S 32 GB。将仓库和虚拟环境都放在持久化目录 `/home/ma-user/work` 下。项目需要 PyTorch 2.5.1 或更新版本，在独立环境中锁定 `2.5.1+cu121` 可以避免升级镜像自带的 PyTorch 及其配套依赖。

**首次安装**。在 Jupyter 终端进入已拉取的仓库，创建并激活虚拟环境。

```bash
cd /home/ma-user/work/banking77-structured-decision
python -m venv /home/ma-user/work/venvs/banking77 && \
  source /home/ma-user/work/venvs/banking77/bin/activate
```

确认终端显示 `(banking77)` 后安装依赖并检查 CUDA。

```bash
python -m pip install 'torch==2.5.1+cu121' --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt 'torch==2.5.1+cu121'
python -m pip check
python -c 'import torch; print(torch.__version__, torch.version.cuda); print(torch.ones(1, device="cuda"))'
```

检查结果应显示 PyTorch `2.5.1+cu121`、CUDA `12.1` 以及位于 `cuda:0` 的张量。以后每次打开新终端，执行 `source /home/ma-user/work/venvs/banking77/bin/activate` 即可使用已有环境。

**下载模型并试跑**。如果本地还没有模型，在仓库根目录下载。随后用一条验证样本检查两种方法。

```bash
hf download Qwen/Qwen3-0.6B --local-dir models/Qwen3-0.6B
python src/run_baselines.py --method both --device cuda --dtype auto \
  --data data/processed/validation.parquet --limit 1 --output-dir outputs/cuda-smoke
```

V100S 上自动选择 FP16。试跑通过后，使用上方快速开始的命令评估完整测试集。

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
