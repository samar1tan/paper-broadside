# 新主张 · https://arxiv.org/abs/2110.13309v2

## 一句话标题

HAMT 测导航效率，走了 8 米该跟哪条路比？

## 一分钟读懂

假设机器人从门口到窗边，最短走 6 米，按指令经过桌边要走 8 米。它照做并到达。HAMT 论文说，导航效率分要跟最短路比。在这张假设的地图上实测，HAMT 给 RxR 导航任务打分的代码却拿参考路线的长度来比。你可以只换参考路线，算算同一次行走的分数会不会变。按指令绕路可能值得鼓励，但两种分数回答的问题不同。没有原模型逐条轨迹，无法判断论文表里的分数会变多少。

## 原说法

HAMT 第 4.1 节用 SPL 衡量能否到达、走得是否高效。按所引公式，失败得零，成功时用最短路长除以它与实际行程中较大的数。补充材料表 4 列出 RxR 验证集的 SPL，B.2 给往返任务另定了规则。

## 动手核对

假设 A 到 C 可直走 6 米，经 B 两段各 4 米。机器人始终走 A→B→C，停在 C。第一轮参考路线是 A→C，第二轮改成 A→B→C。每轮算两遍，分别用最短路长和参考路线长作基准。用基准除以它和实际行程中的较大值，比较两轮。

## 核对结果

在合成路网上实测原评分函数。两轮都成功，行程都是 8 米。按最短路复算，两轮均为 6/8＝0.75。HAMT 本地程序第一轮给 0.75，第二轮给 8/8＝1。第一轮的参考路线恰好最短，所以同分。

## 证据边界

RxR 指令可能要求绕行，用参考长度可以免去这部分扣分。演示中的 0.25 只是一条合成路线的差值。未复现模型预测、历史验证配置或测试服务器，不能用它改写论文分数或排名。

## 来源定位

https://arxiv.org/pdf/2110.13309v2 HAMT v2 第 7 页 §4.1、第 16 页 B.2、第 17 页表 13（会议补充材料表 4）。 https://arxiv.org/pdf/1807.06757 第 3 页式（1）。 https://github.com/cshizhe/VLN-HAMT/blob/c8b9ee12125f9fe36c51d2ab928fde38f7d846bd/finetune_src/r2r/env.py#L332-L386 RxR 本地验证计分与平均。

## 调查记录

### 待核对的指标

2026-12-30 核对 Chen 等的 [History Aware Multimodal Transformer for Vision-and-Language Navigation](https://proceedings.neurips.cc/paper/2021/hash/2e5c2cb8d13e8fba78d95211440ba326-Abstract.html)。[会议正文第 7 页](https://proceedings.neurips.cc/paper/2021/file/2e5c2cb8d13e8fba78d95211440ba326-Paper.pdf#page=7)第 4.1 节把 SPL 的基准说成最短路。[补充材料第 4 页表 4](https://proceedings.neurips.cc/paper/2021/file/2e5c2cb8d13e8fba78d95211440ba326-Supplemental.pdf#page=4)中，Multilingual HAMT 在 RxR 已见、未见环境验证集的 SPL 分别为 58.9、56.0。这里只查本地验证代码能否按该定义打分，不从印刷值倒推单条预测。

看实现前的预期是，保持地图、起点、目标、实际走法不变，只改参考路线的中途停靠点，标准 SPL 不变。如果上游把参考路线转为起终点最短路、下游重新计算了 SPL，或作者另给出了 RxR 的专门定义，就应撤回或缩小质疑。

### 先推公式

根据 HAMT 引用的 [Anderson 等第 3 页式（1）](https://arxiv.org/pdf/1807.06757#page=3)，令 D 为图上起终点的最短距离，P 为实际行程，S 为到达标记。逐条得分是 S×D/max(D,P)，对 N 条预测等权平均。HAMT 验证代码最后再乘 100。下列推导取 D≥0.01 米。主表中的成功例都停在目标，失败例离目标 4 米，避开 3 米边界。

对参考点序列 g₀,…,gₘ，记 R＝d(g₀,g₁)＋…＋d(gₘ₋₁,gₘ)，其中 d 是图上的最短距离。把相邻点的最短路接起来能从起点走到终点，所以 R≥D。若用 R 取代 D，单条变成 S×R/max(R,P)。成功时有三种情况。

| 条件 | 用最短路 | 用参考长度 |
|---|---:|---:|
| P≤D | 1 | 1 |
| D＜P≤R | D/P | 1 |
| P＞R | D/P | R/P |

因此只有在成功、R＞D 且 P＞D 时才会严格变大。若失败或参考路本就最短，两种算法同分。照着绕行参考路线走完时 P＝R，能最直接地区分两种算法。

### 代码从哪里取长度

固定 [VLN-HAMT 提交 c8b9ee1](https://github.com/cshizhe/VLN-HAMT/tree/c8b9ee12125f9fe36c51d2ab928fde38f7d846bd)。以下是静态调用关系，实跑的范围另列。

1. [run_rxr.sh 第 10–51 行](https://github.com/cshizhe/VLN-HAMT/blob/c8b9ee12125f9fe36c51d2ab928fde38f7d846bd/finetune_src/scripts/run_rxr.sh#L10-L51) 推理部分用 rxr、单进程、最长 20 步、test 和 submit 两个开关。[main.py 第 26–86 行](https://github.com/cshizhe/VLN-HAMT/blob/c8b9ee12125f9fe36c51d2ab928fde38f7d846bd/finetune_src/r2r/main.py#L26-L86) 只有 r2r_back 选往返专用类，rxr 走 R2RBatch，包含 val_seen 和 val_unseen。
2. [data_utils.py 第 42–66 行](https://github.com/cshizhe/VLN-HAMT/blob/c8b9ee12125f9fe36c51d2ab928fde38f7d846bd/finetune_src/r2r/data_utils.py#L42-L66) 加载已编码的 guide 记录，保留 path。[env.py 第 125–147 行](https://github.com/cshizhe/VLN-HAMT/blob/c8b9ee12125f9fe36c51d2ab928fde38f7d846bd/finetune_src/r2r/env.py#L125-L147) 按指令号保存原序列，同时计算图上两两最短距离。存在最短距离表并不代表直接取起终点距离。
3. [main.py 第 241–269 行](https://github.com/cshizhe/VLN-HAMT/blob/c8b9ee12125f9fe36c51d2ab928fde38f7d846bd/finetune_src/r2r/main.py#L241-L269) 对没有现成提交文件的划分生成预测，非测试划分调用本地 eval_metrics。它不在本地给名称含 test 的划分打分。[env.py 第 332–386 行](https://github.com/cshizhe/VLN-HAMT/blob/c8b9ee12125f9fe36c51d2ab928fde38f7d846bd/finetune_src/r2r/env.py#L332-L386) 取出预测点序列，逐条调用 _eval_item。第 344、346 行分别沿预测和参考序列求和，第 348–349 行检查末点距离小于 3 米，用参考总长除以实际行程、参考总长和 0.01 三者最大值，再乘成功标记。第 381 行平均放大到百分制，没有再改基准。

### 实测与独立验算

自造平面三点 A＝(0,0)、B＝(3,√7)、C＝(6,0)，两两连通，边权为欧氏距离。A 到 C 直达 6 米，经 B 是 4＋4＝8 米。没有场景图片、真实坐标或模型参与。把本地脚本的推理选项交给原解析器，给原加载函数输入合成的 RxR 格式记录。原图加载及 Dijkstra 距离、参考序列提取、_eval_item 和 eval_metrics 均实际运行。跳过模拟器初始化和策略推理，给未使用的 MatterSim、h5py、torch 导入名放空模块，未改评分代码。另用附件的简化调用传同一距离表复测。

| 参考 | 实走 | D / R / P（米） | 最短路公式复算 | 参考长度复算 | HAMT 原函数实测 |
|---|---|---|---:|---:|---:|
| AC | ABC | 6 / 6 / 8 | 0.75 | 0.75 | 0.75 |
| ABC | ABC | 6 / 8 / 8 | 0.75 | 1 | 1 |
| ABC | AC | 6 / 8 / 6 | 1 | 1 | 1 |
| ABC | AB | 6 / 8 / 4 | 0 | 0 | 0 |
| ABC | ABABC | 6 / 8 / 16 | 0.375 | 0.5 | 0.5 |

只汇总前两项，原函数返回 87.5，按最短路算为 75。五项一起跑为 65，按最短路算为 57.5。它们是为检验公式挑的例子，不能估计实际模型的平均偏差。把边长同比缩到 60%，前两例仍得 0.75、1。此时第四例距目标 2.4 米，由失败变为成功，符合阈值规则。

主环境为 Python 3.8.20、NumPy 1.21.4、NetworkX 2.5.1、jsonlines 2.0.0。在 Python 3.12.16、NumPy 1.26.4 下复测，NetworkX 和 jsonlines 版本不变。两次结果一致，单项与均值绝对容差均为 10⁻¹⁰。

### 现实中参考路线会绕行吗

[Ku 等的 RxR 论文第 3–4 页](https://arxiv.org/pdf/2010.07954#page=3)说明，路线可在指定的房间顺序下最短，却在整张图上绕路。原文报告 44.5% 的路径并非全图最短。这个比例不能套到 HAMT 成功的回合。

另查 [RxR 公开标注](https://github.com/google-research-datasets/RxR/blob/d22df5940a0486a42b703cd445937210ce21e9f5/README.md#L121-L197)，在每个验证集内按 instruction_id 一对一配对 guide 和真人 follower，选出两条 path 的节点和顺序完全相同的记录。它们的末点误差均为 0，成功标记和路线匹配分 nDTW 均为 1。下表只数数据中已有的 metrics.spl，没有把真人轨迹当成 HAMT 预测，也没有用真实地图重跑。

| 验证集 | 全部配对 | 逐点相同 | 其中 SPL 低于满分 | 其中能确认至少走了 1 米 |
|---|---:|---:|---:|---:|
| 已见环境 | 8813 | 1161 | 207 | 145 |
| 未见环境 | 13652 | 2679 | 447 | 433 |

低于满分按 SPL＜1−10⁻⁶ 统计，改为 1−10⁻³ 数量不变。多条指令可共用路线，按场景和 path_id 去重，已见为 116/483，未见为 222/854。不能将 654/3840 外推为所有路线中绕路的比例。

最后一列排查 0.01 米分母下限。若同场景另一条公开记录的两个终点都在这条路上，且所记终点间最短距离 ne 至少 1 米，则按相同图距，这条路的总长也至少 1 米。654 条低于满分的记录中，578 条有这种旁证。对这些记录，若直接用相同序列、相同图距代入本地规则，P＝R≥1，**推算**会得 1。余下 76 条没有用这个办法确认长度。未建立官方历史服务器、公开标注和 HAMT 当时的运行环境的逐项等同性。

### 反证与待补材料

- [补充材料 B.2](https://proceedings.neurips.cc/paper/2021/file/2e5c2cb8d13e8fba78d95211440ba326-Supplemental.pdf#page=2) 明说 R2R-Back 往返任务改用全程，避免起终点重合。实测该专用类，原地不动、停错中点、只到中点都失败，正确往返成功。这个例外有依据，未见同一段把它延伸到 RxR。
- 对必须经过指定房间的指令，把参考长度当预算有其合理性。这能衡量是否多走了指令以外的路。若程序使用者想与按全图最短路计算的结果横比，则需要先统一定义。指令约束下的最短路也不保证总等于标注长度。
- [预印本 v1](https://arxiv.org/pdf/2110.13309v1#page=7)、[v2](https://arxiv.org/pdf/2110.13309v2#page=7) 与会议版关于最短路的表述一致。核对[初始实现](https://github.com/cshizhe/VLN-HAMT/commit/e52c45fa818fb75ef4bb4599249c67a266e976d8)至固定版的评分、数据加载和推理入口，未见上述路径的相关改动。[公开讨论](https://github.com/cshizhe/VLN-HAMT/issues?q=is%3Aissue)及项目页中未查到针对该口径的更正。OpenReview 页面有访问验证，未核完评审讨论。
- 未取得与表 4 逐条对应的预测、编码后的历史输入和运行日志。不能断言 58.9 或 56.0 有多少变化，也不把本地实现推及测试榜单。若原实验确实预先把参考路线替换为全图最短路，或用另一套评分程序，表格影响的推断就应撤回。最能解决疑问的是对原验证预测同时按 D 和 R 重算，并报告成功且 R＞D、P＞D 的数量。

### 复核和公开范围

在 evidence 目录执行以下命令。默认只用标准库进行合成样例复算，recorded 列来自已记录的原函数实测，默认运行不会调用作者代码。

```sh
python3 -I check.py > rerun.tsv
diff -u cases.tsv rerun.tsv
```

如已有固定版 HAMT 可导入环境，将其 finetune_src 放在模块搜索路径，在 evidence 目录执行以下命令。只向原类传合成最短距离表和轨迹，不需要训练。应先见两项均值 87.5，再见五项均值 65。

```sh
python3 - <<'PY'
import check
from r2r.env import R2RBatch
check.replay(R2RBatch)
PY
```

真人标注可选。下列四个压缩文件最后修改于 2020-10-08（UTC）。原样保存在本地 rxr 目录后运行 `python3 -I check.py rxr`。版本由程序中四个 SHA-256 值核对。输出依次为划分、配对数、逐点相同数、其中低于满分数、有一米旁证数、去重后的逐点相同及低于满分路线数。

- 已见环境的 [guide](https://storage.googleapis.com/rxr-data/rxr_val_seen_guide.jsonl.gz) 和 [follower](https://storage.googleapis.com/rxr-data/rxr_val_seen_follower.jsonl.gz)
- 未见环境的 [guide](https://storage.googleapis.com/rxr-data/rxr_val_unseen_guide.jsonl.gz) 和 [follower](https://storage.googleapis.com/rxr-data/rxr_val_unseen_follower.jsonl.gz)

[check.py](evidence/check.py) 是本次编写的离线复算程序，含可选原类调用接口和公开标注统计。[cases.tsv](evidence/cases.tsv) 仅含自造路网的五组输入、公式值和实测结果。两份均可公开。文档和代码按 MITNC-1.0、原创数据按 CC BY 4.0 授权。

真人对照仅汇报分组统计，来源为 Ku 等 [RxR 团队的 CC BY 4.0 标注](https://github.com/google-research-datasets/RxR/blob/d22df5940a0486a42b703cd445937210ce21e9f5/LICENSE)，经配对、筛选和计数。第三方材料保留原权利，另见 [Matterport3D 数据条款](https://kaldir.vc.in.tum.de/matterport/MP_TOS.pdf)。没有使用原始扫描文件，不附路线、指令、标注者信息、论文图或第三方代码。

OpenAI Codex（GPT-6）参与选题、读文、推导、运行、交叉检查、写稿与互动自查。HAMT 论文和代码同源，RxR 真人标注仅作外部对照。自查不算独立人工复核。操作者未另行声明利益关系。
