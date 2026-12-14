# Qwen3-0.6B 中文行测循环推理实验

第一次参与项目？请从[组员上手指南](TEAM_GUIDE.md)开始，跟着两道例题复核模型改对和改错的题数，并学习如何提交自己的分析。

对同一道中文逻辑题，让千问重复计算中间层，能多答对几题？我们让模型直接读取题干、问句和四个选项，比较独立单遍、共享权重循环、跨轮记忆与外挂修正模块。模型根据四个选项的分数作答，全程不手工转换逻辑表达式。

**最新配对实验**　两个 Qwen3-0.6B 模型使用完全相同的换序训练输入、微批和 801 次全参数更新。中文 LogiQA 2.0 单遍 **62.99%**，三步 **63.51%**，净变化 −15、+10、+30 题。平均提高 0.52 个百分点，按题干聚类的 95% 配对区间为 −0.65 至 +1.69。训练耗时增加约 65%。四种选项顺序下，19,128 次作答中两者仅差一次答对。不能据此宣称循环稳定提分或达到同规模 SOTA。

[选项增强与循环对照报告](QwenLogic/BalanceStudy/README.md) · [本轮逐题预测](QwenLogic/BalanceStudy/predictions.csv) · [公开成绩对标](QwenLogic/JointStudy/README.md) · [早期实验](QwenLogic/LoopLab/README.md) · [架构设计](QwenLogic/LoopLab/architecture.md) · [数据与复现](REPRODUCE.md)

**更稳定的改进来自选项增强。** 另外重训三个未增强单遍作为对照。在相同的微批边界和日程下，四序平均准确率从 59.62% 提高至 63.24%，四种顺序全部答对的比例从 43.87% 提高至 52.82%。该消融在主实验之后追加，跨题库收益仍待验证。

## 在自己的电脑上核对结果

只需 Python 3.10 或更高版本。克隆后可以离线复核，无需显卡、千问权重或原始题库。

```bash
git clone --branch experiment/balanced-loop-20261214 https://github.com/ahzyang/qwen-loop-logic.git
cd qwen-loop-logic
python verify_results.py
```

脚本核对 LoopLab 的 17,718 行、JointStudy 的 19,140 行和 BalanceStudy 的 14,907 行预测，按题号和种子计算准确率以及改对、改错题数。若要进一步读取原始选项分数、复核六个阶段及三步的配对区间，运行以下命令。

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
| [选项排列增强](QwenLogic/BalanceStudy/fit.py) | 两组用相同的选项排列，分别只监督一步或三步的最终答案 | **62.99%** | **3 步 63.51%** | +0.52 |
| [独立答案头](QwenLogic/LoopLab/latent.py) | 直接用外挂模块的表示选答案 | 49.73% | 4 步 49.12% | −0.61 |
| [残差修正](QwenLogic/LoopLab/latent.py) | 保留千问原始分数，学习每个选项的修正量 | 62.00% | 4 步 62.17% | +0.17 |
| [预测误差反馈](QwenLogic/LoopLab/latent.py) | 用特征预测误差指导下一轮读取 | 61.94% | 4 步 62.07% | +0.13 |
| [选项反馈](QwenLogic/LoopLab/belief.py) | 结合各选项的概率与冲突信息更新查询 | 61.67% | 4 步 61.94% | +0.27 |

**哪个基线回答哪个问题？** 本轮三步权重只跑一步为 62.09%，恢复三步后为 63.51%，说明增加计算对这份权重有用。独立训练的单遍达到 62.99%，替换它的平均收益缩小到 0.52 个百分点。加入换序复答、近似匹配推理层数的单遍方案达到 63.78%。详见[本轮比较](QwenLogic/BalanceStudy/README.md)及[历史结果](QwenLogic/JointStudy/summary.json)。

## 换一套题，结果如何

本轮新增 222 道 2022–2026 年公考题，独立单遍 58.11%，三步 59.01%。题单由社区题库排重后产生，未经官方核验。完整比较和其他外测见[本轮实验](QwenLogic/BalanceStudy/README.md)。下表保留早期 LoopLab 的随机步数训练记录。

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
| 06 BalanceStudy | 同条件换序训练、推理步数交叉验证、状态修正与实测早停 | [报告](QwenLogic/BalanceStudy/README.md) · [实验约定](QwenLogic/BalanceStudy/plan.md) · [统计与区间](QwenLogic/BalanceStudy/summary.json) |

公开版保留训练和分析代码、题目编号、参考选项、逐步预测、分数数组和统计报告。原始题库、内嵌题目的网页、权重、缓存和服务器配置留在本地。数据来源、恢复顺序、训练环境和协作流程见[复现指南](REPRODUCE.md)。
