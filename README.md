# Qwen3-0.6B 中文行测循环推理实验

第一次参与项目？请从[组员上手指南](TEAM_GUIDE.md)开始，跟着两道例题复核模型改对和改错的题数，并学习如何提交自己的分析。

对同一道中文逻辑题，让千问重复计算中间层，能多答对几题？我们让模型直接读取题干、问句和四个选项，比较独立单遍、共享权重循环、跨轮记忆与外挂修正模块。模型根据四个选项的分数作答，全程不手工转换逻辑表达式。

**三步复验已完成。** 中文 LogiQA 2.0 共 1,594 道测试题。相同训练数据下，Qwen2.5-0.5B-Instruct 单遍为 **60.31%**，Qwen3-0.6B 独立单遍为 **62.32%**，一步与三步联合训练后的三步为 **62.65%**。三步相对独立单遍净增 −19、+15、+20 题，平均提高 0.33 个百分点，按题干分组的 95% 配对区间为 −0.85 至 +1.57。训练时长约为单遍的 2.53 倍，尚无稳定收益，也缺乏同规模 SOTA 的排名依据。

[三步复验与公开成绩对照](QwenLogic/JointStudy/README.md) · [本轮逐题预测](QwenLogic/JointStudy/predictions.csv) · [上轮实验](QwenLogic/LoopLab/README.md) · [架构设计](QwenLogic/LoopLab/architecture.md) · [完整消融](QwenLogic/LoopLab/tables.md) · [数据与复现](REPRODUCE.md)

## 在自己的电脑上核对结果

只需 Python 3.10 或更高版本。克隆后可以离线复核，无需显卡、千问权重或原始题库。

```bash
git clone https://github.com/ahzyang/qwen-loop-logic.git
cd qwen-loop-logic
python verify_results.py
```

脚本核对 LoopLab 的 17,718 行和 JointStudy 的 19,140 行预测，按题号和种子计算准确率以及改对、改错题数。若要进一步读取原始选项分数、复核五个阶段及三步的配对区间，运行以下命令。

```bash
python -m pip install -r requirements.txt
python verify_results.py --full
```

## 试过哪些架构

每行比较同一阶段的单步对照和多步方案。数字是种子 42、43、44 在中文 LogiQA 测试集上的准确率均值。差值按百分点计。各阶段的训练参数和数据存在差异，跨行差值不能直接归因于循环。

| 实验方案 | 具体改动 | 单步对照 | 多步 | 差值 |
| --- | --- | ---: | ---: | ---: |
| [末三层 LoRA](QwenLogic/tail.py) | 混合首轮输出与入口状态，复用末三层 | 42.87% | 2 步 44.21% | +1.34 |
| [多层选项比较](QwenLogic/options.py) | 读取五层表示，重复比较题干与各选项 | 47.70% | 3 步 47.99% | +0.29 |
| [全层 LoRA](QwenLogic/DepthStudy/joint.py) | 在 28 层训练适配器，复用末三层 | 59.51% | 4 步 59.41% | −0.10 |
| [跨轮记忆](QwenLogic/RecurStudy/core.py) | 冻结相同 LoRA，第 12–14 层读取前几轮状态 | 59.51% | 4 步 55.83% | −3.68 |
| [全参阻尼循环](QwenLogic/LoopLab/inner.py) | 第 10–19 层运行 K 遍，每遍只采纳 1/K 的改变量 | 62.32% | **3 步 62.65%** | +0.33 |
| [一步与三步联合训练](QwenLogic/JointStudy/train.py) | 两条路径共享前 9 层，每道题同时监督两个答案，以独立单遍对照 | 62.32% | **3 步 62.65%** | +0.33 |
| [独立答案头](QwenLogic/LoopLab/latent.py) | 直接用外挂模块的表示选答案 | 49.73% | 4 步 49.12% | −0.61 |
| [残差修正](QwenLogic/LoopLab/latent.py) | 保留千问原始分数，学习每个选项的修正量 | 62.00% | 4 步 62.17% | +0.17 |
| [预测误差反馈](QwenLogic/LoopLab/latent.py) | 用特征预测误差指导下一轮读取 | 61.94% | 4 步 62.07% | +0.13 |
| [选项反馈](QwenLogic/LoopLab/belief.py) | 结合各选项的概率与冲突信息更新查询 | 61.67% | 4 步 61.94% | +0.27 |

**哪个基线回答哪个问题？** 上轮随机步数训练中，同一模型从一步 61.88% 到三步 62.65%，提升 0.77 个百分点。本轮联合训练中，从一步 62.11% 到三步 62.65%，提升 0.54 个百分点。两组与独立全参单遍相比都只高 0.33 个百分点。前者衡量同一模型增加计算的作用，后者衡量替换单遍模型是否值得。上轮按题分配步数的方案平均用 2.22 步，得分 61.96%。详见[上轮分析](QwenLogic/LoopLab/posthoc.json)和[本轮结果](QwenLogic/JointStudy/summary.json)。

## 换一套题，结果如何

下表为 LoopLab 的随机步数训练结果。最新联合训练在额外留出的 474 道 MTR-QA 逻辑题上为 44.37%，独立单遍 44.23%。国考子集上两者分别为 47.31% 和 48.39%。完整比较见[跨题库复验与选项轮换](QwenLogic/JointStudy/README.md)。

| 评测数据 | 题数 | 独立单遍 | 阻尼一步 | 阻尼三步 | 阻尼四步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 中文 LogiQA 测试集 | 1,594 | 62.32% | 61.88% | 62.65% | 62.23% |
| MTR-QA 新增逻辑题 | 1,024 | 43.95% | 44.92% | 44.43% | 44.30% |
| 国考逻辑判断 | 93 | 48.39% | 48.03% | 48.75% | 47.67% |
| MTR-QA 原抽样 | 1,536 | 44.29% | 42.88% | 43.73% | 44.40% |
| C-Eval 四科子集 | 97 | 41.24% | 45.36% | 44.67% | 42.96% |

国考样本只有 73 组题干。中文 LogiQA 的 62.65% 不能当作真实国考成绩。外挂模块使用额外的 5,120 道 MTR-QA 训练题，比较时应配对使用同样训练数据的单步模型。65% 是中文 LogiQA 上的挑战目标，尚未达到。

## 代码和数据从哪里读起

| 阶段 | 主要问题 | 报告与可复核记录 |
| --- | --- | --- |
| 01 初步实验 | 选项顺序和多层表示的影响 | [报告](QwenLogic/README.md) · [测试集预测](QwenLogic/results/test-answers.csv) · [融合结果](QwenLogic/results/aligned_summary.json) |
| 02 DepthStudy | LoRA 放在哪些层，末层循环何时停 | [报告](QwenLogic/DepthStudy/README.md) · [逐题对照](QwenLogic/DepthStudy/answers.csv) · [八步轨迹](QwenLogic/DepthStudy/joint_trajectories.csv) |
| 03 RecurStudy | 固定 LoRA 后加入跨轮记忆，全参训练成本如何 | [报告](QwenLogic/RecurStudy/README.md) · [配对统计](QwenLogic/RecurStudy/paired_summary.json) · [分数文件](QwenLogic/RecurStudy/runs) |
| 04 LoopLab | 内部阻尼、外挂预测误差与动态步数 | [报告](QwenLogic/LoopLab/README.md) · [实验约定](QwenLogic/LoopLab/plan.md) · [训练与分数文件](QwenLogic/LoopLab/runs) |
| 05 JointStudy | 联合训练、同规模模型复测、未用题与换序测试 | [报告](QwenLogic/JointStudy/README.md) · [实验约定](QwenLogic/JointStudy/plan.md) · [统计与区间](QwenLogic/JointStudy/summary.json) |

公开版保留训练和分析代码、题目编号、参考选项、逐步预测、分数数组和统计报告。原始题库、内嵌题目的网页、权重、缓存和服务器配置留在本地。数据来源、恢复顺序、训练环境和协作流程见[复现指南](REPRODUCE.md)。
