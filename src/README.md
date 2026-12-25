# 基线运行说明

从仓库根目录运行以下命令。依赖、模型和数据准备见 [项目 README](../README.md)。

```bash
# 在 CUDA GPU 上评估完整测试集，运行两种基线
python src/run_baselines.py --device cuda

# 用验证集前 8 条样本试跑，结果写入单独的目录
python src/run_baselines.py --data data/processed/validation.parquet \
  --limit 8 --output-dir outputs/validation-smoke

# 在 CPU 上单独试跑文本生成
python src/run_baselines.py --method text --device cpu --dtype float32 \
  --data data/processed/validation.parquet --limit 8 --output-dir outputs/text-smoke
```

## 命令行参数

| 参数 | 取值 | 默认值 | 作用 |
| --- | --- | --- | --- |
| `--method` | `text`、`structured`、`both` | `both` | 运行文本生成、结构化概率决策或依次运行两者。 |
| `--model` | 本地模型目录 | `models/Qwen3-0.6B/` | 加载目录中的 Qwen3 权重、配置和分词器。 |
| `--data` | Parquet 文件路径 | `data/processed/test.parquet` | 指定评测数据。文件须有 `text`、`label` 两列以及 77 个标签名称的元数据。 |
| `--output-dir` | 目录路径 | `outputs/baselines/` | 指定策略目录的上级目录。重复使用同一目录运行同一策略时，该策略的结果文件会覆盖。 |
| `--limit` | 正整数 | 全部样本 | 按文件顺序只评估前 N 条，用于小样本试跑。 |
| `--max-new-tokens` | 正整数 | `32` | 文本生成单条答案的最大新 token 数。 |
| `--candidate-batch-size` | 正整数 | `8` | 结构化推理每次前向打分的候选数。调小可降低显存占用。 |
| `--device` | `auto`、`cuda`、`cpu` | `auto` | 自动优先使用可用的 CUDA GPU，否则用 CPU。显式选 `cuda` 时若 GPU 不可用，脚本会报错。 |
| `--dtype` | `auto`、`float32`、`float16`、`bfloat16` | `auto` | 指定模型精度。`auto` 在支持原生 BF16 的 CUDA GPU 上用 BF16，其余 CUDA GPU 用 FP16，CPU 上按模型配置加载。显式为 CUDA 指定 `bfloat16` 需要 GPU 原生支持。 |
| `-h`、`--help` | 无 | — | 显示帮助并退出。 |

`python src/prepare_data.py` 直接读取约定目录下的原始数据。划分比例和随机种子由脚本设置，当前为 10% 和 42。

## 决策方式

两种方法共用同一提示词。`State` 中是客服消息，`Options` 中是 77 个编号选项。指令要求只回答一个带方括号的编号，助手开头预填 `Best answer: [`。选项编号是官方标签 ID 加 1。

| 方法 | 如何选答案 |
| --- | --- |
| 文本生成 | 贪心续写，遇到 `]`、模型结束符或达到 token 上限即停止。去除首尾空白后，完整续写须匹配 `1]` 至 `77]`，如 `10]`。缺少右括号、重复输出左括号、越界或附带说明均计为无效及分类错误。 |
| 结构化概率 | 对 `1]` 至 `77]` 分别累加完整词表下的逐 token 对数概率。例如 `10]` 切为 `1` → `0` → `]`。对 77 个序列分数做一次全局 softmax，取概率最高的类别。 |

后训练对照使用同一答案格式。SFT 对正确续写的 token（含 `]`）计算交叉熵，提示词不计损失。Listwise 训练在正确类别路径的每一步对合法后继 token 做局部归一化。训练前后的正式比较使用带右括号格式的基线结果。

## 评测指标

下表的字段名与 `metrics.json` 一致。除延迟外，各指标的取值范围为 0–1。

| 指标 | 字段 | 适用方法 | 含义 |
| --- | --- | --- | --- |
| Accuracy（准确率） | `accuracy` | 两种方法 | 预测正确的样本占比，无效生成也计入总样本数。越高越好。 |
| Macro-F1（宏平均 F1） | `macro_f1` | 两种方法 | 分别计算 77 个意图类别的 F1（精确率和召回率的调和平均），再等权平均。分母为零的类别按 0 计。越高越好。 |
| 平均推理延迟 | `mean_latency_seconds` | 两种方法 | 从构造单条提示词到得到预测结果的平均耗时，单位为秒。CUDA 上在每条样本计时前后同步。越低越好。 |
| ECE（期望校准误差） | `ece` | 结构化概率 | 以预测类别的归一化概率为置信度，分入 15 个等宽区间。计算每个区间内平均置信度与准确率的绝对差，再按各区间的样本占比加权。越低越好。 |
| 无效输出率 | `invalid_output_rate` | 文本生成 | 无法按答案格式解析为合法编号的输出占比。例如缺少右括号或编号越界。越低越好。 |

## 输出与代码结构

```text
outputs/baselines/
├── text_generation/
│   ├── metrics.json
│   └── predictions.jsonl
└── structured_probability/
    ├── metrics.json
    └── predictions.jsonl
```

`metrics.json` 保存指标、样本数和按官方标签 ID 排列的 `label_names`。`predictions.jsonl` 每行保存一条样本的真实与预测标签，以及文本生成的 `generated_text` 或结构化决策的 `probabilities`。概率向量按标签 ID 索引，例如选项 10 对应索引 9。文本生成无效时，`prediction_id` 为 `-1`，`prediction_option_number` 为 `null`。

| 文件 | 职责 |
| --- | --- |
| [prepare_data.py](prepare_data.py) | 生成训练、验证和测试 Parquet 文件。 |
| [banking77.py](banking77.py) | 读取样本与标签表，统一编号映射和题目格式。 |
| [text_generation.py](text_generation.py) | 生成并解析编号，返回预测结果和延迟。 |
| [structured_decision.py](structured_decision.py) | 批量给候选打分，返回预测结果、概率和延迟。 |
| [evaluation.py](evaluation.py) | 将预测与真实标签对齐，计算指标并创建策略目录、写入结果。 |
| [run_baselines.py](run_baselines.py) | 解析参数、加载模型和数据，调用推理与评估。 |
