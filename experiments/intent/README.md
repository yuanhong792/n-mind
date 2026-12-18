# INTENT 实验记录

2026-12-18 · 4×4、8×8、16×16 合成网格 · NumPy · CPU

模型能否利用自己走过的路径选动作，遇到路障后又能否根据新反馈纠错？仅 INTENT-01 进行了独立训练，后续实验沿用冻结权重。实验和 N-MIND 正式模型、训练流程及封存评测相互隔离。

| 阶段与报告 | 做了什么 | 主要证据 |
|---|---|---|
| [INTENT-01](intent01/N-MIND_INTENT-01.md) | 随机初始化的 1,492 参数小模型。3 个种子 × 4 组 × 64 步，共 768 次更新 | [训练结果](intent01/trial/report.json) · [逐步指标](intent01/trial/steps.csv) · [封路测试](intent01/trial/challenge.json) · [规则对照](intent01/trial/memory.json) |
| [INTENT-02](intent02/N-MIND_INTENT-02.md) | 比较重试和绕行，完成 H1、H4 预登记与运行前检查。神经更新 0 次 | [预登记](intent02/prereg.md) · [诊断](intent02/diagnostic.json) · [历史一致率](intent02/label_audit.json) · [重试](intent02/contrast.json) |
| [INTENT-02B](intent02b/N-MIND_INTENT-02B.md) | 比较外部记忆规则，核查 352 段经历、32 对同观察反例及 2,304 条后续轨迹。神经更新 0 次 | [反例](intent02b/counterfactuals.csv) · [轨迹](intent02b/recovery.csv) · [汇总](intent02b/recovery.json) · [独立核查](intent02b/check.json) |
| [INTENT-03A](intent03a/N-MIND_INTENT-03A.md) | 比较记忆内容、期限与换图后的到达率，按首趟、三趟至少一次、三趟全成功分别计分 | [对比图](intent03a/N-MIND_INTENT-03A.png) · [统计](intent03a/summary.csv) · [复核与数据字典](intent03a/README.md) |
| [INTENT-03B](intent03b/N-MIND_INTENT-03B.md) | 检验环境变化、预测误差和重复验证对记忆期限的影响，追加测试本趟保护 | [案例回放](intent03b/N-MIND_INTENT-03B.html) · [配对比较](intent03b/contrasts.csv) · [复核与数据字典](intent03b/README.md) |

03A 和 03B 用外部程序维护记忆。冻结网络只在 4×4 网格上参与对照。更大网格使用程序规划器。各目录的 `episodes.csv.gz` 与 `extra_episodes.csv.gz` 分别保存主批和追加批逐趟记录。请下载 03B 的 HTML 文件后用浏览器离线打开。

## 结果怎么读

01 的 D 组在每个种子的 64 对保留起终点中，均在 3 步内完成 64 对。单条通道封闭且必须绕行时，每个种子在 6 步内完成 0/48。此前的监督信号来自枚举动作记录。没有在真实环境中测试自主探索。

02B 给脚本探路后返回同一路口的策略分别设置 3 步和 4 步期限。下表来自 [recovery.json](intent02b/recovery.json) 的 `all`。分母为 64 段经历 × 3 份冻结副本，涉及 16 对起终点。每行复用相同场景。整条路径抵达才计成功。

| 冻结 D 的外部规则 | 原路障 3 步 | 原路障 4 步 | 换路障 3 步 | 换路障 4 步 |
|---|---:|---:|---:|---:|
| 无 | 96 | 96 | 96 | 96 |
| 只查上一步 | 96 | 190 | 96 | 190 |
| 检查最近四步 | 143 | 190 | 48 | 189 |
| 锁定探路时最后一条受阻通道 | 190 | 190 | 0 | 0 |
| 新的内部受阻覆盖旧记录 | 190 | 190 | 0 | 188 |

换路障时，环境在探路后无提示地交换两条近路的通行状态。这项压力测试会翻转正确首步。以上规则由程序实现，不能用来推断 H1、H4 神经网络的学习成绩。

## 离线复核

使用已装 NumPy 的 Python 环境，从仓库根目录执行。复核所用版本为 Python 3.12.16、NumPy 2.3.5。若更换数值环境，初值、精度或指纹可能不同。

```bash
# 01、02、02B
python -B experiments/intent/verify_all.py
# 03A 和 03B 可分别执行
python -B experiments/intent/intent03a/verify_all.py
python -B experiments/intent/intent03b/verify_all.py
```

脚本按阶段核对 SHA-256、模拟计数、旧权重的打分、反例和后续轨迹。复核只使用 CPU，不联网、不进行优化器更新。不要用执行训练的参数代替验证命令。

## 归档说明

- 原始包的指纹见 [provenance.json](provenance.json)。各阶段目录的 SHA256SUMS 对应仓库版文件。公开版报告使用仓库相对链接，原有私人文件链接已移除。
- 01 的 [steps.csv](intent01/trial/steps.csv) 每行对应一次更新，保留损失、阶段用时和前后指纹。[verify_trial.py](intent01/verify_trial.py) 在临时目录重建记录，核对原始 SHA-256，再执行原验证程序。原始运行日志不入库。
- 12 份独立实验模型的末轮参数每份约 14 KB。后续各阶段引用相同的三份 D 组快照，Git 按内容复用。未包含正式系统权重、密钥或用户数据。
- [01 预登记](intent01/prereg.md) 保留实验开始前的状态，已完成的步骤由 [01 实验记录](intent01/trial/report.json) 标识。02 的 289 参数候选模块没有训练结果。
