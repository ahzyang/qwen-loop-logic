# NarrativeLoop · 中文剧本角色知情核验

**项目进度**　数据复核、对照索引和 FANToM 评测接口已可运行。中文剧本的标注、模型训练和循环增益验证待完成。目前没有新任务的模型成绩。

[研究方案](研究方案.md) · [中文标注练习](中文标注练习.md) · [数据复核说明](复核说明.md) · [统计结果](audit.json)

同一段剧情里，小满把曲名发给沈岚，把取消安可的消息发给周宁。沈岚知道曲名，她也知道安可取消了吗？我们想让模型查出截至台词出现之前，角色接触过什么信息、通过什么渠道，并指出能核查的原文。

## 第一次运行

使用 Python 3.10 及以上版本，以下命令只依赖标准库，无需 GPU、模型权重或 API 密钥。首次克隆时运行以下命令。

```shell
git clone --branch narrative-loop https://github.com/ahzyang/qwen-loop-logic.git
cd qwen-loop-logic/NarrativeLoop
python -m unittest -v test_handoff
```

已有本地仓库的同学先保存手头改动，在仓库根目录运行以下命令。

```shell
git fetch origin
git switch narrative-loop
git pull --ff-only origin narrative-loop
cd NarrativeLoop
python -m unittest -v test_handoff
```

通过三个离线测试后，运行一个能完整走通预测和评分的规则基线。第一行下载约 1 MB 的官方英文 FANToM 数据并校验文件。

```shell
python audit.py --fan-only --fetch --cache ./local-corpus
python predict.py --cache ./local-corpus --out ./outputs/fewest.csv
python score_pairs.py --cache ./local-corpus --predictions ./outputs/fewest.csv
```

**预期结果**　发言最少的人被判断为不知情，其余人判为知情。3,014 个判断中，逐题准确率约 87.72%，同一人面对两条不同事实时，配对通过率为 0%。这个差异说明发言频率会干扰评估。英文配对题用于检查这种捷径，中文场景另做盲测。

## 三个人可以分别从哪里接手

| 方向 | 先读或运行 | 第一份可以交付的成果 |
|---|---|---|
| 中文数据 | [六组标注练习](中文标注练习.md)、[165 个候选事实](stage_candidates.csv) | 独立标注一批中文片段，记录角色、发言截止点、来源、证据句和分歧。按底稿或影片划分 |
| 模型 | [已有中间层循环](../QwenLogic/LoopLab/inner.py)、[原跨轮记忆](../QwenLogic/RecurStudy/core.py)、[预测入口](predict.py) | 适配输入和任务头，从同一个初始权重独立训练 K=1 和 K=3，保留同批次和种子的记录 |
| 评测 | [配对评分](score_pairs.py)、[244 对索引](pairs.csv)、[数据复核](复核说明.md) | 重跑规则基线，补自动事件抽取与图推理对照，按会话汇总修正和改错的案例 |

**模型接入约定**　从本目录导入 `predict.run`。将接收一条 `Query`、返回小写 `yes` 或 `no` 的独立预测函数传给第三个参数，先用内置的 `fewest_lines` 对照。每条 Query 只有对白、事实问题、事实答案和知情问题。事实答案用来指明核查对象，角色是否知情的答案只在评测时读取。每次预测清空跨样本状态。

```python
from pathlib import Path
from predict import run, fewest_lines

run(Path("local-corpus"), Path("outputs/fewest.csv"), fewest_lines)
```

该接口对应英文知情二分类。中文主任务还要区分“有支持、明确冲突、依据不足”，另外评估消息来源与证据句。两项成绩分开报告。训练数据不得混入 FANToM 诊断题、ToMBench、OmniToM 或中文盲测。

## 交接与提交

在这个分支的最新提交上新建自己的工作分支。例如在仓库根目录运行 `git switch -c team/narrative-data`。只提交自己改动的文件。若 `narrative-loop` 还未合入主分支，合并请求先以它为目标，合入后改用 `main`。

- [数据来源](sources.json)锁定 183 个输入的下载地址和校验值。完整复核见[复核说明](复核说明.md)。
- 论文配套 STAGE 与另一公开快照存在文本版本差异。候选索引仅用于定位，先核对上下文，再确定标签。
- 公开仓库只放可分享的代码、原创材料和派生统计。请保留默认的缓存和输出目录，避免提交原剧本、参考答案、访问凭证、权重及临时预测。
