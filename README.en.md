# When does a frozen neural optimizer fail in cloth simulation?

[中文首页](README.md) · [Five layers over a sphere · 12 s](https://raw.githubusercontent.com/zuotian1012/nedo-research/main/research/reports/logspherehd01/compare.mp4) · [Stacks of up to 32 layers · 18 s](https://raw.githubusercontent.com/zuotian1012/nedo-research/main/research/reports/logstackfilm01/stack.mp4)

An independent study of [Neural Deformable Optimizer](https://zhoujingyu.com/nedo/) by Zhou et al., using [NeDO at revision 8124a20](https://github.com/zhojyu/nedo/tree/8124a20d8c7964363c15894e8ec17691702f2ab3). We freeze the network and measure how resolution, contact forces and the order of coarse corrections affect convergence and total cost. The experiments do not establish a speedup at matched accuracy.

[![Five layers with 51,005 vertices at step 113. Original contact law on the left and a log barrier on the right.](research/reports/logspherehd01/preview.jpg)](research/reports/logspherehd01/compare.mp4)

The video shows the first measured run of each method. Both use the same learned optimizer and DAT step control. We replace only the normal contact potential and its load. This experiment does not use the full IPC solver.

## Findings

| Question | Evidence | Report and data |
|---|---|---|
| Does a fixed budget scale to finer meshes? | At 300 Hz and 20 updates, the first-step position RMS rose from 0.117 µm on a 32² membrane to 235.91 µm on 512². At 80 updates, 512² reached about 110 mm. | [Contact-free refinement](research/reports/study/README.md) |
| Do more updates always help? | For 15 of 16 fixed states, the median relative residual decreased between 15 and 120 updates. On 151² at step 92 it rose from 12.99% to 27.04%. Only one of three repeats reached 1% there. | [Repeated solves](research/reports/resk01/README.md) |
| Can the contact law supply enough force? | At 3 m/s in a 0.4 mm channel, the required support was at least 203.21 N. The original law could supply at most 58.32 N at positive gaps. A log barrier reduced the median residual from 17.890 to 0.05341 N. At 0.5 m/s the original law had a smaller residual. | [Force bound and stress tests](research/reports/logstress01/README.md) |
| What does an interrupted trajectory mean? | All six original 101² runs finished. Five of six log runs finished. At step 48, one candidate crossed the frozen plane by 1.274 µm while the triangle meshes were still 20.15 µm apart. | [Matched time windows](research/reports/logspherehd01/README.md) |
| Does coarse correction save time? | On a 128² membrane at 120 Hz, adding a 9² correction before PCG raised the number of passing steps from 2/6 to 6/6 under the joint accuracy criteria. Median CPU cost rose from 1,539.9 to 2,028.1 ms over 50 ms of motion. | [Cost and error](research/reports/orderplot01/README.md) |

![Total CPU cost, peak position error, steps meeting both thresholds and extra Newton refinement](research/reports/orderplot01/figure.png)

Each step in the CPU study must meet both a relative residual threshold of 1% and a mass-weighted position RMS threshold of 1 µm. Every one of the 60 capped neural candidates needed additional Newton-CG iterations. The results cover one loading trajectory at each resolution and time step. Repeated timings do not measure the probability of success on new motions.

The [appendix](appendix/README.md) covers line-search feedback on a plane and a counterexample in native C-IPC. It also separates the numerator and denominator of a Progressive Dynamics metric in a small, independent CPU experiment.

## Verify locally

Run these commands at the repository root with Python 3.11. They use the standard library and the released measurements.

```sh
python -B verify.py
python -B appendix/check.py
```

To rebuild the main tables and plots and run the independent FP64 plate test, install the optional [analysis dependencies](requirements.txt) in a separate environment and run `python -B rebuild.py`. Set `CJK_FONT` to an installed Chinese font if Microsoft YaHei is unavailable. Outputs go to `build/`. Open the [offline player](research/reports/logstress01/index.html) locally to inspect all three trials of the plates and stacks.

The [data guide](REPRODUCE.md) and detailed reports are in Chinese. The release contains selected measurements, analysis code, and visualizations. Simulation checkpoints, full trajectories, upstream sources and third-party scene assets are excluded.
