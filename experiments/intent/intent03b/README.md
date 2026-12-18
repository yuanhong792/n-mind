# N-MIND INTENT-03B

阅读 [完整报告](N-MIND_INTENT-03B.md)，在桌面浏览器打开 [第 17 号案例回放](N-MIND_INTENT-03B.html)。页面自包含，不联网。主设计见 protocol.md，追加假设及适用边界见 extension.md。两份设计文件都在对应模拟前保存，未做第三方时间戳认证。

## 复核

将整个压缩包解压，在目录内运行 `python -B verify_all.py`。使用 Python 3.12.16、NumPy 2.3.5 测试。保持默认断言，不要使用 -O。程序会启动最多三个 CPU 进程，不访问网络。所有重放从已保存的数据开始，不启动优化器。

- core.py 沿用上一阶段网格、冻结前向与规划器。cases.py 构造测试地图。simulate.py 实施 14 种程序条件。unit.py 检查信号方向、保留步数、撤销与容量限制。
- validate.py 用反向最短路、单样本网络分数、绝对到期时刻和独立信号实现逐步核对两个批次的主测试。summarize.py 复算统计和分组重抽。diagnostic.py 在固定 8 步程序已经走出的轨迹上比较写入信号。
- extension.py 提供单列的追加设计及重放。trace.py 还原案例，HTML 页面内的数据须与 trace.json 一致。source 只有 INTENT-01 的三份冻结小模型参数与原成绩。原记录中的历史更新次数不属于 03B。
- 如需从种子重新生成，请在单独副本中依次运行 cases.py、simulate.py、validate.py --write、summarize.py --write、diagnostic.py --write、extension.py --write 和 trace.py --write。命令前加 `python -B`。这些重建步骤将重写数据文件。压缩二进制可能受库版本影响，可按解压内容核对。常规验证只需 verify_all.py。

## 数据字典

- worlds.csv 中 n 为边长，case 为地图对编号，seed 为生成种子。格子从 0 开始按行编号。每格依下、上、右、左次序扫描合法相邻边，首次出现的无向边从 1 编号。X、Y 记录实际封闭边编号，distX、distY 为真实最短距离。flip 列按竖线分趟，1 表示该步的 10% 噪声条件下写入标志翻转。
- episodes.csv.gz 以 gzip 压缩。policy 为 plan 或旧模型种子，schedule 为 static、slow 或 fast，noise 为 0 或 10，arm 为规则，trip 从 1 开始。ok 是按期到达，steps 是真实动作数，hits 是碰壁数，flips 为实际翻转次数。active 和 stale 累计每步决策时考虑为封闭的通道数以及其中实际可以通过的数目。actions 以 DURL 表示下上右左。exponents 字符串逐个记录每次报堵时以 2 为底的寿命指数。C16、C32 使用固定历史窗口，此列留空。
- summary.csv 中 frozen 为合并三份冻结副本。focus 取第 4、7、10 趟。overall 取 12 趟。any3 和 all3 分别表示从指定趟次起的三个尝试中至少成功一次及全部成功。after_change 取实际换图首趟。上述前缀加 _hits 表示成功数。wall_hits 为碰壁数，wrong_pct 为实际可通的记忆边数占生效边数的比例（按每步加总）。mean_ttl 为全部受阻写入的平均设定寿命，不等于实际驻留时间。
- contrasts.csv 给出两种规则的配对差。delta、low、high、half1、half2 单位为百分点，wins/losses 为成败相反的配对次数。factorial.csv 是三个信号的平均开关效应。common_history.csv 的 change_ratio 在每次 F8 报堵前的历史窗口中把各可比次数合并计算，窗口重叠，仅作过程描述。vplus/vminus、pminus、rplus 对应各信号改变寿命的报告比例。VPR、PR、VR、VP 为对应条件的平均设定寿命。
- extra_ 文件来自另一批 16×16 地图。extra_summary.csv 的 success 是指定三趟成功次数，hits 是真实碰壁次数，repeat_hits 是同趟在同一通道第二次及以后碰壁的次数。full_success 用全部 12 趟计。G8、Gmix、Reset 见 extension.md。JSON 文件保存校验结果、版本追踪信息及逐步回放。
