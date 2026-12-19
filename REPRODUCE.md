# 数据与复核方法

[中文首页](README.md) · [English](README.en.md)

本仓支持从归档测量值复算统计量、重绘主要图表，并独立求解理想双板的首步问题。各表保留原始实验编号。仿真权重、第三方资产、完整状态向量和仿真后端未随仓发布，因此无法仅从本仓重跑全部 GPU 轨迹。

## 1　核对核心结论

用 Python 3.11 在仓库根目录运行，无需安装依赖。

```sh
python -B verify.py
python -B appendix/check.py
```

[主脚本](verify.py)读取试验记录，核对重复数、残差与达标条件、分组时段、失败记录、支撑力上界和含设置的总成本。[附录脚本](appendix/check.py)核对平面 IPC、原生 C-IPC 与 Progressive Dynamics 的数字。脚本出错时返回非零退出码。几何部分核对已存交叉标志和距离值，未从网格重新做碰撞检测。

| 实验 | 输入与单位 | 可重算的结果 |
|---|---|---|
| [无接触扫描](research/results/study/steady/) | `steady_raw.csv` 每组五轮，`error_m` 单位为 m，`ms` 为每步毫秒数 | 六档分辨率 × 七档更新预算的中位数。另有[五种尺度与搜索规则](research/results/study/probes/)的三次重复 |
| [固定状态](research/results/resk01/) | 每档的 `start.csv` 标识起点，`trace.csv` 记录第 0–120 次残差，`metrics.csv` 含五个采样点 | 5,808 条逐次诊断、240 个诊断端点。预热 64 次与 192 次正式计时另表存放 |
| [落球首批](research/results/logspherehd01/)与[追加批](research/results/logspherehd02/) | `runs.json` 中 0 为预热，1–3 为正式轮次。`steps_*.csv` 保存步末量，`grad_*.csv` 保存逐次范数，`geometry_*.csv` 保存几何检查 | 全部 18 条轨迹共同完成的接触段为第 42–47 步。长时段统计另标注是否只含完整轨迹 |
| [接触压力测试](research/reports/logstress01/) | `plates.csv` 有 36 条首步记录，`trials.csv` 有 90 条逐轮记录，`failed.csv` 有 7 次中断 | 0.4 mm 板缝的净力与残差可追溯至[轻载、重载逐步表](research/results/logstress01/) |
| [120 Hz](research/results/ordertrack01/) 和 [300 Hz](research/results/ordertrack02/) | `steps.csv`、`runs.csv`、`reference.csv` 与 `summary.csv`。位置以 µm 计，时间以 ms 计 | 25 组 50 ms 轨迹，每组预热一次、正式三次。总成本含设置、初始化、求解、失败重试及收尾 |

## 2　重建主要图表与双板参考解

下列命令在单独的分析环境中运行。测试使用 Python 3.11.8，包版本见 [requirements.txt](requirements.txt)。

```sh
python -m pip install -r requirements.txt
python -B rebuild.py
```

[重建脚本](rebuild.py)顺序执行 CPU 双板导数与力平衡测试、合成频带检查、固定状态统计、落球比较、压力测试绘图和轨迹成本分析。输出写入 `build/`，再次运行会刷新此目录。请保留 Python 断言。中文图默认使用 Microsoft YaHei，其他平台可将环境变量 `CJK_FONT` 设为本机已安装的中文字体。字体与绘图库版本可能改变渲染结果。

- [双板 FP64 参考解](research/log_stress/plate_ref.py)可单独运行。脚本重建规则网格，检查膜能梯度、Hessian、法向力和正间隙可行性。原版势的重载无约束驻点允许越界，不能当作可行解。
- [落球图](research/reports/logspherehd01/)和[固定状态图](research/reports/resk01/)从逐次表重建。[双板与堆叠图](research/reports/logstress01/plot.py)从已汇总的三张 CSV 重画。[轨迹成本图](research/reports/orderplot01/plot.py)从原表重建。无接触概览、附录图片和两段视频使用原归档成品。
- 下载本仓后可直接打开[双板与堆叠播放器](research/reports/logstress01/index.html)。每条线表示每层布中央一排材料点，几何相交仍以三角形检查为准。

## 3　版本与适用范围

- 主实验使用 [NeDO 8124a20](https://github.com/zhojyu/nedo/tree/8124a20d8c7964363c15894e8ec17691702f2ab3)，冻结 `2026-12-05.pt`。权重 SHA-256 为 `2be06733c735120e89ad008b1a79e216290a3026db9b83d5cb6389e06b3c498f`。附录的 IPC 主实验使用 12-08 权重，Progressive Dynamics 验证未接入网络。
- RTX 3060 Ti 8 GiB，PyTorch 2.14.1+cu126，Warp 1.18.0。GPU 预热、串行、同步计时。无接触首步使用 CUDA Graph，落球使用 eager 路径。计时与诊断分开时，不把某条残差曲线归给某次计时。CPU 对照使用单线程，跨设备与跨协议不做耗时排名。
- 归档中的 `meta.json`、`manifest.json` 记录原实验版本、参数或文件指纹。公开副本去除了本机解释器路径并统一相对路径分隔符。`memory.csv` 提取自 151² 基础轨迹日志的空闲显存读数。归档清单可能列出未分发的上游文件，发布版脚本比较记录的版本指纹，无法重新读取未分发文件。
- 所有阈值用于本研究的数值比较。几何端点检查、步间直线扫掠、接触力一致性与优化收敛分别报告。只替换 IPC 标量势的实验仍使用 NeDO 的迭代与限步。IPC 单步探针见[独立附录](appendix/README.md)。
