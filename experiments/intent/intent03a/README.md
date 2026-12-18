# INTENT-03A 离线复核包

阅读 [报告](N-MIND_INTENT-03A.md) 与 [对比图](N-MIND_INTENT-03A.png)。本目录独立运行，无需访问正式 N-MIND 代码、在线服务或训练设备。

## 复核顺序

在 Python 3.12 与 NumPy 2.3.5 环境中解压，运行 `python -B verify_all.py`。保留默认断言，勿使用 -O。脚本逐文件检验 SHA-256，按动作独立重放主批和追加批，再复算分组统计、配对区间和相同趟次对照。程序无神经训练入口。运行时间取决于 CPU。计时分析只核对已有样本格式与正值。

要从头重建数据，请在解压目录的单独副本中操作。以下命令会写入该副本的模拟结果，原始归档应保留。环境差异可能改变压缩头、浮点数末位和时间读数。

```bash
python -B engine.py
python -B engine.py --extra
python -B verify.py --write
python -B verify.py --extra --write
python -B analyze.py --write
python -B horizon.py --write
```

重测耗时用 `python -B timing.py`，会替换 timing.json。重画图用 `python -B chart.py`，另需 Matplotlib 与中文字体，可在环境变量 INTENT_FONT 给出字体路径。图表与计时工具不参与主仿真。重建后应按未压缩 CSV 值比较。

## 文件和字段

- protocol.md 是主批设计。followup.md 是看到首批计数后追加的对照。首批和追加批分别用 20261218 和 20261219 为主种子。均为探索性仿真。
- source 仅含早期独立实验 INTENT-01 的旧结果及三个冻结副本，旧文件中的 updates 字段属于历史训练。verified.json、extra_verified.json 给出本次重放与零更新记录。
- worlds.csv 每行是一对地图。n 是边长，case 是组内编号，格子从左上角按行从 0 编号。X、Y 为封闭的无向边编号。按行扫描每格，再按下、上、右、左扫描合法相邻边，第一次遇到的边依次从 1 编号。distX、distY 是独立评分用的最短距离。flip 字符串以竖线分隔 9 趟，每趟一串 0/1，1 表示在有噪声条件下翻转写入信号。
- episodes.csv.gz 是 gzip 压缩 UTF-8 CSV。policy 为 plan 或旧网络种子，noise 取 0 或 10。series 为 XXX 或 XYX，run 为 1 至 9。mode 是记忆策略，详见报告。DURL 分别表示下、上、右、左。ok 是限时成功，cold 为清空记忆的结果，−1 表示未另测。steps 为动作数，hits 为实际碰壁数，flips 为写入标志被扰动次数。active、stale、occupied 分别累计每步决策前的受阻边数、其中实际畅通的边数、已占槽数。changed 是相同位置下屏蔽前后首选动作不同的次数。extra_ 前缀文件遵循相同格式。
- summary.csv 中 policy=frozen 汇总三个旧网络。scope=shift 指第 4、7 趟合计，switch 和 return 分别单列，XXX 和 XYX 对应 9 趟总体。help 与 hurt 是继承记忆和空记忆对照中的两种相反成败。first1 到 first3 为第几趟首次达标，first4 表示 3 趟均未达标。stale_pct 为 stale 除以 active 的百分比，分母为零时留空。百分比按 0 至 100 输出。
- pairs.csv 的 pair=X-Y 表示 X 组减 Y 组。delta_pp、lo_pp、hi_pp 以百分点计。wins、losses 是只有一方成功的配对次数。identical_actions 只比较动作串。horizon.csv 每个阶段起点为一窗口，any 为至少到达一次，all_three 为三趟全部到达，successes 的分母为窗口数乘 3。horizon_pairs.csv 提供对应差异。时间测量口径见报告与 timing.py。
