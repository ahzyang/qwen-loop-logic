# 复验说明

[结果与选题判断](README.md) · [主实验约定](plan.md) · [补充检验约定](secondary.md)

## 在普通电脑上复核

从代码仓库根目录开始。使用 Python 3.10 或更高版本和 NumPy，保留 Python 断言。无需登录训练服务器，复核不加载原始题库或权重。

```bash
python -m pip install -r requirements.txt
cd QwenLogic/BalanceStudy
python test_method.py
python audit.py
```

`audit.py` 会逐题复算成绩、核对每个种子三轮的输入摘要和优化步数、核对开发集选择与真实停止记录、按题干抽样复算区间，再对比 [summary.json](summary.json) 和 [predictions.csv](predictions.csv)。要重新生成两份统计文件请在独立副本运行 `python audit.py --write`。开发集仅用于附加实验选参数。统计程序不在测试集上拟合或选择模型。

- 主结果按 `split + id + seed` 定位。`single` 为独立训练单遍，`loop` 为独立训练三步。`singleK3` 将单遍权重切到三步，`loopK1` 将三步权重切到单遍。后两项训练与推理步数不同，分数变化也可能来自分布偏移。
- `loopK2`、`loopK4` 只在中文 LogiQA 开发和测试集评估。`budget` 为近似匹配推理层数的单遍对照。`prior1` 和 `priorJoint` 代表上一轮未使用换序增强的单遍和联合训练三步，历史比较存在其他训练差异。`noaug` 为[追加消融](ablation.md)中重新训练的单遍，严格复用本轮增强单遍的题序、批次及每个微批边界。
- `corrected` 为带残差历史更新的三步。`hard1`、`hard2` 是第一和第二轮轻量出口的直接答案，`soft1`、`soft2` 额外用终点概率监督。`hard` 和 `soft` 按开发集阈值从保存的分数重放，`live` 是实际跳过后续运算的输出。`*_round` 是作答时到达的轮次。空值代表未执行该项评测。
- 逐题分数仅保存编号、标签和四个候选值。`runs/k1-种子` 与 `runs/k3-种子` 的常规划分依次保存 K=1 和 K=3，后三步权重的开发和测试文件再补 K=2、K=4。`rot1` 至 `rot3` 已映射回原选项内容。`runs/diag-种子` 内常规划分依次为状态修正、原始三步、硬标签一二轮、蒸馏一二轮。`grid` 是开发集残差系数候选，`live_stage.npy` 为实际退出位置，0、1、2 对应第 1、2、3 轮。
- `runs/raw`、`numeric`、`jev` 各来自一个固定权重和提示设置，单独计分。不同种子是相同试题上的重复训练，不扩充样本量。

区间图由 [figure.py](figure.py) 从同一份统计文件绘制。若要重画，另安装 Pillow，运行 `python figure.py`。Windows 默认读取微软雅黑，其他系统请用 `--font` 和 `--bold` 指定支持中文的常规和粗体字体路径。

## 新题来源及恢复

[行测逻辑判断主来源](https://github.com/jangviktor-web/GongkaoNaoku/tree/788dbc80263da5f910f39c6569c3baf6679e322f)提供社区整理的试题及答案。[复核来源](https://github.com/36hxqw/gongkao-zhenti-knowledge/tree/df6bfad20ba0a89b1ee546a3512325c466ccf606)用于查找可匹配题，核对选项内容对应的答案。项目使用的数据副本由 [holdout.py](holdout.py) 从指定版本恢复。两份资料可能共享来源，均不能当作独立的官方标注。

题面、选项、解析、权重和训练缓存不随结果分发。请在有权使用源数据的环境中操作。评测仅需两个只读数据文件，不运行外部仓库的任何程序。将主来源根目录中的 `kaogong.db.part-00` 至 `part-04` 依次拼接为 SQLite 数据库，从复核来源取 `data/xingce.jsonl`。用 `EXAM_DB` 和 `CHECK_JSONL` 分别指定这两个文件的绝对路径。脚本校验 SHA-256，按固定条件排除图片、材料组、存疑及疑似不完整题，再核对答案、与项目既有 23,626 行样本交叉排重，并核验 [匿名清单](exam_index.json)。此处用规范化文本、乱序不变的选项指纹和六字片段重叠过滤，无法覆盖完全改写、预训练记忆或所有语义重复。

## 重训与测量

重训请使用新目录，避免改写既有输出。先按[项目复现说明](../../REPRODUCE.md)恢复题库和模型，再恢复[上一轮输入与外部适配器](../JointStudy/README.md)。本轮用到 Qwen3-0.6B 对话模型、`cache/dev.pt`、历史单遍和联合模型权重、`JointStudy/data/reserve.json` 以及公开 LLM-JEV 权重。核验对照还需要仓库内的 LoopLab 及 JointStudy 原始分数与题号索引。

训练使用两张 RTX 5090。测量环境为 Linux、Python 3.10、PyTorch 2.11.0+cu128、Transformers 5.16.1。本轮调用 [paths.py](paths.py) 与 [上一轮的设备选择器](../JointStudy/device.py) 将指定的物理 GPU 通过 UUID 映射到单进程，仅允许卡 2 和 7。以下命令从仓库根目录执行。不要用历史实验中允许 2、6 的脚本直接启动本轮。

```bash
set -eu
cd QwenLogic/BalanceStudy
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python holdout.py "$EXAM_DB" "$CHECK_JSONL"
python fit.py 2 1-42 3-43 1-44 &
a=$!
python fit.py 7 3-42 1-43 3-44 &
b=$!
wait "$a"
wait "$b"
python measure.py 2 main 1-42 3-42 1-43 3-43 1-44
python measure.py 7 main 3-44
python measure.py 2 diag 3-42
python measure.py 7 diag 3-44 3-43
python external.py 2
python fit.py 2 noaug-42 noaug-44
python fit.py 7 noaug-43
python ablate.py 2 42 44
python ablate.py 7 43
python audit.py --write
python audit.py
```

重训脚本拒绝覆盖同名训练记录和权重。若用既有仓库准备复现目录，请先将 `BalanceStudy/runs` 改名保留，避免清除历史数据。并行训练以不同种子和路径隔离。实测时用 [follow.sh](follow.sh) 在对应训练退出且显存空闲后串联部分评测，以上按依赖关系给出了等价的顺序执行方法。追加未增强单遍时，先重建同种子增强组的每轮训练输入，并逐项比对元数据和摘要，随后将位置恢复到原序，只重新计算必要的输入及标签，保留微批按行切分的位置。

### 实验实现

1. [fit.py](fit.py) 从相同的模型开始。12,126 道题按原题长度分 267 批，先固定每批题号，再按种子打乱批次。每个种子为每题抽取一个随机排列，之后两轮在该排列上分别左移一位、两位。标签按位置重算，保护有位置依赖风险的 25 题。每轮打包时用 SHA-256 同时记录排列、标签、批内行号、填充后的词元、有效长度和微批划分。训练行号用于消除来源题号重复的歧义。
2. 全参数 AdamW，最大学习率 1e-5、权重衰减 0.02、48 步预热、余弦衰减至峰值的 0.1 倍，梯度范数上限 1。BF16 前后向与 FP32 主权重。两个模型均采用最终答案交叉熵加 0.5 倍多分类 Brier 损失。两个模型都只看题面和选项，前 9 层和后 9 层各运行一次。中间共享的 10 层按预设预算 K 迭代，`h ← h + (F(h) − h)/K`。每轮只读一次最终答案。
3. [measure.py](measure.py) 读取同一套固定权重，先运行主对照，再做补充诊断。状态修正只用当前和上一轮的残差，按开发集选择系数。提前退出只走固定三步轨迹，每步的更新系数均为 1/3，与单独设 K=1 或 K=2 得到的路径不同。
4. [exits.py](exits.py) 在三步主干冻结后，用原序训练题拟合第一、二轮的两个线性读出头，分别与仅使用标签的训练对照。蒸馏组把标签损失与温度 2 的终点 KL 损失等权相加，KL 乘温度平方。两种方法均独立训练 10 轮，每批 256 题。开发集只按[既定阈值](gate.py)选策略。置信度达标时直接退出，剩余题才进入下一轮，实际最多只走一次尾部 9 层。单题分别经历 19、29 或 48 层，批量推理还需处理掩码和重新聚集。
5. 在已经完成分词且放入显存的同一批 1,594 道测试题上轮换执行次序，CUDA 同步后计时三次，取各随机种子的中位数。计时中的 K=1、K=3 与提前退出均用三步权重，只比较执行成本。三组动作都不含启动、分词或下载时间，无法代表单题交互延时。
