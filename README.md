# BANKING77 结构化决策与后训练

使用 Qwen3-0.6B 对银行客服消息做 77 类意图识别。仓库提供数据划分、文本生成与结构化概率基线，以及 SFT 和 Listwise 的 LoRA 训练入口。[基础后训练说明](experiments/training/README.md)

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

以下步骤适用于 ModelArts 的 PyTorch 2.1.0 / CUDA 12.1 / Python 3.10 镜像和 Tesla V100S 32 GB。仓库、模型和实验结果放在持久卷 `/home/ma-user/work`。虚拟环境装在 `/home/ma-user/venvs/banking77`，通过保存自定义镜像保留。项目需要 PyTorch 2.5.1 或更新版本，此处在独立环境中锁定 `2.5.1+cu121`，以兼容 CUDA 12.1 并保留镜像自带的环境。

### 创建环境并安装依赖

在 Jupyter 终端进入仓库。安装前检查容器目录、持久卷和临时目录的剩余空间。PyTorch 的 CUDA 依赖在下载解包和安装时都需要磁盘空间。

```bash
cd /home/ma-user/work/banking77-structured-decision
df -h /home/ma-user /home/ma-user/work "${TMPDIR:-/tmp}"
python -m venv /home/ma-user/venvs/banking77 && \
  source /home/ma-user/venvs/banking77/bin/activate
```

确认终端显示 `(banking77)` 后，先从 CUDA 12.1 专用源安装 PyTorch，再用华为云 PyPI 镜像安装项目依赖。两步都锁定同一个 PyTorch 版本，并关闭 pip 下载缓存。

```bash
python -m pip install --no-cache-dir 'torch==2.5.1+cu121' \
  --index-url https://download.pytorch.org/whl/cu121 &&
python -m pip install --no-cache-dir -r requirements.txt 'torch==2.5.1+cu121' \
  --index-url https://mirrors.huaweicloud.com/repository/pypi/simple/ &&
python -m pip check
```

若 PyTorch 官方源下载较慢，可试用上海交大镜像，把第一条命令的 `--index-url` 换成 `https://mirror.sjtu.edu.cn/pytorch-wheels/cu121`。镜像无法访问或缺少对应版本时，用官方源重试。若安装报 `No space left on device`，先退出并清理本次未装完的虚拟环境，检查上面三个路径所在的文件系统，再重新创建环境。

### 验证 GPU 并试跑

```bash
python -c 'import torch; print(torch.__version__, torch.version.cuda); print(torch.ones(1, device="cuda"))'
```

预期输出 PyTorch `2.5.1+cu121`、CUDA `12.1` 和位于 `cuda:0` 的张量。模型文件缺失时，在仓库根目录执行下面的下载命令。然后用一条验证集样本检查两种方法。

```bash
hf download Qwen/Qwen3-0.6B --local-dir models/Qwen3-0.6B
python src/run_baselines.py --method both --device cuda --dtype auto \
  --data data/processed/validation.parquet --limit 1 --output-dir outputs/cuda-smoke
```

V100S 上自动选择 FP16。试跑通过后，使用上方快速开始的命令评估完整测试集。

### 最后一步：保存自己的镜像

1. 两种基线试跑通过后，在当前运行的 ModelArts Notebook 中选择「保存镜像」，填写镜像名称和版本（标签），提交保存。
2. 在 ModelArts 控制台确认自定义镜像保存成功，再停止或重建 Notebook。

**下次启动**。选择自己保存的镜像，挂载原持久卷，然后在终端激活环境并回到仓库。

```bash
source /home/ma-user/venvs/banking77/bin/activate
cd /home/ma-user/work/banking77-structured-decision
```

## 项目目录

| 目录 | 内容 |
| --- | --- |
| `docs/` | 选题说明和课程评分标准 |
| `data/raw/` | 原始 BANKING77 文件 |
| `data/processed/` | 9,002 条训练样本、1,001 条验证样本、3,080 条官方测试样本 |
| `models/` | 本地基础模型、配置和分词器 |
| `src/` | 数据划分、两种推理方法和评测代码 |
| `experiments/` | LoRA 训练、检查点评测和探索实验 |
| `outputs/` | 指标、预测、运行配置和 LoRA 检查点 |
| `reports/` | 实验分析和报告材料 |

验证集从原始训练集按 77 个标签分层抽取约 10%，随机种子为 42。使用验证集调试和选参数，保留官方测试集用于最终评估。[数据划分说明](data/processed/README.md)
