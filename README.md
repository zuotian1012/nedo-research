# 冻结 NeDO 在高分辨率布料仿真中何时失效？

[English](README.en.md) · [五层布落球视频 · 12 秒](https://raw.githubusercontent.com/zuotian1012/nedo-research/main/research/reports/logspherehd01/compare.mp4) · [多层堆叠视频 · 18 秒](https://raw.githubusercontent.com/zuotian1012/nedo-research/main/research/reports/logstackfilm01/stack.mp4) · [复核方法](REPRODUCE.md)

五层布从同一高度落到球上，两种接触势产生的褶皱看起来很接近。把画面停在第 113 步，左侧的力残差是 **0.7168 N**，右侧是 **0.5708 N**。往前看几十步，排序多次反转。另一轮求解甚至在第 48 步中断了。

[![五层布落球第 113 步，左为 NeDO 原版，右为 log 势垒。下方对齐单步迭代与整段轨迹的力残差](research/reports/logspherehd01/preview.jpg)](research/reports/logspherehd01/compare.mp4)

*每层 101 × 101，共 51,005 个顶点。视频使用两种方法首轮的实际步末网格。右侧只替换法向接触势及相应载荷，保留原有网络与 DAT 限步。[逐轮统计和中断分析](research/reports/logspherehd01/README.md)*

这是基于 [Neural Deformable Optimizer](https://zhoujingyu.com/nedo/)（Zhou 等）的[官方实现](https://github.com/zhojyu/nedo/tree/8124a20d8c7964363c15894e8ec17691702f2ab3) 开展的独立研究。我们固定网络权重，分别检查几何可行性、接触力、优化收敛与完整物理步成本。现有结果尚未证明神经优化器在相同精度下能降低总成本。

## 加密网格后，多做迭代能解决问题吗？

在无接触的悬挂膜上，固定每步 20 次更新，从 32² 加密到 512²，首步位置误差从 **0.117 µm** 增至 **235.91 µm**。在 512² 上改为 80 次更新，误差反而达到约 **110 mm**。[六档网格与尺度消融](research/reports/study/README.md)

![无接触首步的自由度相对残差和完整物理步耗时，虚线为 1% 和 3.33 毫秒](research/reports/study/overview.png)

加入接触后，我们固定落球轨迹中 16 个状态的输入和历史，每个状态重复求解三次。从 15 次增加到 120 次更新，15 个状态的残差中位数下降。**151 × 151 的第 92 步是反例**，中位数从 12.99% 升到 27.04%。

| 每步网络更新数 | 15 | 30 | 60 | 120 |
|---|---:|---:|---:|---:|
| 三次相对残差均 ≤ 1% 的状态 | 8/16 | 9/16 | 10/16 | 11/16 |

[查看三次重复的曲线](research/reports/resk01/repeats.png) · [阅读频带分解、几何检查与完整步计时](research/reports/resk01/README.md)

## 换接触势何时有用？

0.4 mm 的板缝中，布片以 3 m/s 撞向下板。保持正间隙时，原版势的净支撑力上界为 **58.32 N**，首步平衡至少需要 **203.21 N**。这时单靠增加迭代次数无法补足支撑力。降到 0.5 m/s 后，两种势的残差排序反转。

| 初速 | 原版首步残差 | log 势垒首步残差 |
|---|---:|---:|
| 3 m/s | 17.890 N | 0.05341 N |
| 0.5 m/s | 0.00368 N | 0.04407 N |

[力上界推导、堆叠与尖端接触](research/reports/logstress01/README.md) · [独立 FP64 求解器](research/log_stress/plate_ref.py) · [七次中断记录](research/reports/logstress01/failed.csv)

## 粗层修正能省下多少时间？

128² 悬挂膜连续推进 50 ms，每步须同时满足相对残差 ≤ 1% 和质量加权位置 RMS ≤ 1 µm。单线程 CPU 上，9² 粗层修正让普通 PCG 从 2 步达标提高到 6 步，含设置和收尾的总时间也随之增加。

| 120 Hz，同一载荷 | 达标步数 | 峰值位置 RMS | 总时间中位数 |
|---|---:|---:|---:|
| PCG | 2/6 | 1.540 µm | 1,539.9 ms |
| 粗修正 → PCG | 6/6 | 0.975 µm | 2,028.1 ms |
| 直接 Newton-CG | 6/6 | 0.189 µm | 1,916.8 ms |
| 粗修正 → 限幅网络 20 次 | 6/6 | 0.542 µm | 10,561.7 ms |
| 限幅网络 20 次 → 粗修正 | 0/6 | 2.224 µm | 11,686.7 ms |

所有方法均允许 Newton-CG 收尾。两档网格、五种限幅网络配置的 60 个逐步候选全部触发收尾。这里比较相同验收门槛，各方法实际达到的误差仍有差别。

[25 组完整成本图](research/reports/orderplot01/README.md) · [方法、重复与计时边界](research/reports/ordertrack01/README.md) · [附录 · IPC 历史反馈与 Progressive Dynamics 指标](appendix/README.md)

## 在本地复核

下载仓库后，在根目录用 Python 3.11 运行以下命令。核心复核只用标准库，无需 GPU、权重或网络连接。

```sh
python -B verify.py
python -B appendix/check.py
```

[数据索引与图表重建](REPRODUCE.md)说明各列、实验版本和复核边界。逐步回放双板与堆叠时，请在本地浏览器中打开 [index.html](research/reports/logstress01/index.html)。仓库收录研究报告、筛选后的记录、可视化与离线分析代码。完整仿真环境、权重和第三方场景资产未随仓分发。
