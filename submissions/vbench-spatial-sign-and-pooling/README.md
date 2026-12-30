# 新主张 · https://arxiv.org/abs/2311.17982v1

## 一句话标题

VBench 空间关系评测忽略位移正负号且混装两类目标框

## 一分钟读懂

VBench 用来评估文生视频模型是否按提示词生成正确画面。空间关系维度检查两类物体的相对位置，例如自行车在汽车左边。但官方代码算完横向和纵向中心距后只取绝对值，不看正负号，因此左右颠倒、上下颠倒都算满分。同时它把两类物体的检测框放进同一个不区分标签的列表，画面里有两辆自行车、没有汽车也给满分。这说明该子项无法真正区分位置方向和目标是否齐全。

## 原说法

论文 arXiv:2311.17982v1 第 3.1 节声称，空间关系维度参考 T2I-CompBench 对四类主要空间关系做规则评测，判断生成视频是否符合提示词。表 1 报告了该维度的百分比分数。需注意论文附录表述较宽松，只写指定轴向距离应大于另一轴向距离，未明示方向正负号，也未授权混装同类目标框。

## 动手核对

取提示词 bicycle on the left of car（两框无重叠，交并比 IoU 为 0）。先看反例一：自行车框在 [20,0,30,10]，汽车框在 [0,0,10,10]，实际自行车在汽车右边。先判断横向绝对距离是否大于纵向距离。再看反例二：画面只有两辆自行车 [0,0,10,10] 和 [20,0,30,10]，没有汽车。先猜评测函数对这两例给几分，再点击揭晓。

## 核对结果

实测（AST 加载运行原函数，未重跑 GRiT 检测器）：5 个对照与预期一致（正确方向得 1.0，轴向错配得 0.0）；4 个方向颠倒反例全得 1.0；两辆自行车配零辆汽车也得 1.0；反向且 IoU 为 1/9 的样例得 0.9；空关系串直接传底层函数亦得 1.0。

## 证据边界

已知议题 Vchitect/VBench#214 已报此缺陷，至 fd18b3d0 未修复。附录未写正负号，但混装同类框连附录也未授权。84 条默认词无非规范关系名，空串缺陷不触发。该项占语义分 11.11%、总分 2.22%；未重跑 GRiT，表 1 与排名影响未知。VBench-2.0 已改用 VLM 判分，长视频仍复用旧码。非不端证据。

## 来源定位

https://arxiv.org/abs/2311.17982v1 2023-11-29 v1（第 3.1 节、表 1、附录 Spatial Relationship 与图 A20）；官方代码 https://github.com/Vchitect/VBench 提交 fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490 的 vbench/spatial_relationship.py:25-83,98-115、vbench2_beta_long/spatial_relationship.py:1-9、vbench/VBench_full_info.json、scripts/constant.py:39,77,94-95,112；既有讨论 https://github.com/Vchitect/VBench/issues/214

## 调查记录

### 版本与固定来源

- 论文：Huang et al., *VBench: Comprehensive Benchmark Suite for Video Generative Models*, `arXiv:2311.17982v1`（2023-11-29，截至访问日为 arXiv 唯一版本；访问日期 2026-12-30）。
- 主文第 3.1 节（Semantics - Spatial Relationship）：*"Other than classes and attributes of synthesized objects, we also evaluate whether their spatial relationship follows what is specified by the text prompt. We focus on four primary types of spatial relationships, and perform rule-based evaluation similar to [44]."*（其中 `[44]` 为 T2I-CompBench，`arXiv:2307.06350`，其 2D 空间规则在两类不同物体之间检查有符号坐标顺序，如 `left` 要求 $x_1 < x_2$）。
- 表 1 空间关系分数：LaVie `34.09%`、ModelScope `33.68%`、VideoCrafter `36.74%`、CogVideo `18.24%`。
- 附录 *Spatial Relationship*（图 A20 后正文）：*"During evaluation, distances on the designated axis (e.g., left-right) are expected to be greater than those on the other orientation (e.g., top-bottom). Under this condition, we observe the intersection over the union metric (IoU) of two objects to obtain the final score, where IoU values that fall below a specified threshold result in a score of 100%, and the values exceeding the threshold are multiplied by a coefficient based on the IoU to determine the final score."*
- 代码仓库：`https://github.com/Vchitect/VBench`，固定提交 `fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490`（通过 `codeload.github.com` 拉取 `master` 压缩包并由 `git get-tar-commit-id` 确认提交哈希）。

### 缺陷机制与代码调用路径

1. **位移符号缺失（`vbench/spatial_relationship.py:25-83`，`get_position_score`）**
   - 第 50–51 行计算了带符号中心差：`x_distance = box2_center[0] - box1_center[0]`，`y_distance = box2_center[1] - box1_center[1]`。
   - 第 68–74 行将 `'on the right of'` 与 `'on the left of'` 合并到同一分支，仅检查 `abs(x_distance) > abs(y_distance)` 与 `iou < iou_threshold`（默认 `0.1`），从未检查 `x_distance` 的正负号。
   - 第 75–81 行将 `'on the bottom of'` 与 `'on the top of'` 合并到同一分支，仅检查 `abs(y_distance) > abs(x_distance)` 与 `iou < iou_threshold`，从未检查 `y_distance` 的正负号。
   - 附带观察：使用子串判断 `locality in 'on the right of'` 而非精确相等 `==`，因此空串 `""` 等非规范字符串也会命中水平分支。
2. **两类目标框混装且丢失标签（`vbench/spatial_relationship.py:98-115`，`check_generate`）**
   - 第 105–109 行将命中 `key_a` 或 `key_b` 的检测框全部追加到同一个无标签列表 `frame_obj_locats`。
   - 第 110–113 行对无序下标对 `(c_obj1, c_obj2)` 调用 `get_position_score` 并取 `max(cur_score)`。
   - 从未要求 `key_a` 与 `key_b` 同时存在，也未确保 `obj1` 对应 `object_a`、`obj2` 对应 `object_b`。因此即使画面只有两辆自行车、零辆汽车，也会得到 `1.0`。
3. **生效路径与权重**
   - 注册与调用：`vbench/__init__.py:19,23`、`vbench/utils.py:338`。检测器输出格式由 `vbench/third_party/grit_src/image_dense_captions.py:57-65`（`dense_pred_to_caption_tuple`）确认：`item[0]` 为类别描述文本，`item[1]` 为 `[x0, y0, x1, y1]` 整数边框。
   - 长视频复用：`vbench2_beta_long/spatial_relationship.py:1-9` 直接调用 `vbench.spatial_relationship.compute_spatial_relationship`。
   - `VBench-2.0` 对照：`VBench-2.0/vbench2/dynamic_spatial_relationship.py` 已改用视觉语言模型（`LLaVA-Video-7B-Qwen2`）判分，不再调用本模块。
   - 总分权重（`scripts/cal_final_score.py:42-67`、`scripts/constant.py:39,77,94-95,112`）：`spatial relationship` 的 `DIM_WEIGHT=1`，`Min=0.0, Max=1.0`，占 9 项语义维度的 `1/9 = 11.11%`；总分按 `QUALITY_WEIGHT=4, SEMANTIC_WEIGHT=1` 加权，因此占总分的 `(1/9) * (1/5) = 2.22%`。

### 默认提示词元数据统计（`vbench/VBench_full_info.json`）

- 总条目数：`946`；`spatial_relationship` 条目数：`84`。
- 关系分布：`'on the left of'` `27` 条、`'on the right of'` `23` 条、`'on the top of'` `17` 条、`'on the bottom of'` `17` 条。
- `object_a == object_b`：`0 / 84`（全部要求两类不同物体）。
- 非规范关系字符串：`0 / 84`（因此子串匹配问题不会在默认提示集上触发）。

### 最小对照与反例复算结果

复算脚本：[evidence/verify_vbench_spatial.py](evidence/verify_vbench_spatial.py)（纯 Python 3.9+ 标准库，离线可跑；加 `--repo-path` 可直接用 AST 加载仓库原函数执行并核对 `VBench_full_info.json`）。以下数值来自对该提交原函数的直接执行（实测）：

| 用例 | 输入关系与检测框（图像坐标 y 向下） | VBench 原函数 | 有符号且配对参考规则 |
|---|---|---:|---:|
| CONTROL-1 | `bicycle` `[0,0,10,10]` 在 `car` `[20,0,30,10]` 左侧，`on the left of` | `1.0000` | `1.0000` |
| CONTROL-2 | `car` `[20,0,30,10]` 在 `bicycle` `[0,0,10,10]` 右侧，`on the right of` | `1.0000` | `1.0000` |
| CONTROL-3 | `oven` `[0,0,10,10]` 在 `toaster` `[0,20,10,30]` 上方，`on the top of` | `1.0000` | `1.0000` |
| CONTROL-4 | `toaster` `[0,20,10,30]` 在 `oven` `[0,0,10,10]` 下方，`on the bottom of` | `1.0000` | `1.0000` |
| CONTROL-5 | 垂直摆放，提示 `on the left of`（轴向错配） | `0.0000` | `0.0000` |
| CE-1a | `bicycle` `[20,0,30,10]` 在 `car` `[0,0,10,10]` **右侧**，`on the left of` | **`1.0000`** | `0.0000` |
| CE-1b | `car` `[0,0,10,10]` 在 `bicycle` `[20,0,30,10]` **左侧**，`on the right of` | **`1.0000`** | `0.0000` |
| CE-1c | `oven` `[0,20,10,30]` 在 `toaster` `[0,0,10,10]` **下方**，`on the top of` | **`1.0000`** | `0.0000` |
| CE-1d | `toaster` `[0,0,10,10]` 在 `oven` `[0,20,10,30]` **上方**，`on the bottom of` | **`1.0000`** | `0.0000` |
| CE-2 | 2× `bicycle`（`[0,0,10,10]` 与 `[20,0,30,10]`），**0× `car`**，`bicycle on the left of car` | **`1.0000`** | `0.0000` |
| CE-3 | `bicycle` `[8,0,18,10]`、`car` `[0,0,10,10]`（反向且 `IoU=1/9`），`on the left of` | **`0.9000`** | `0.0000` |
| BONUS | 直接调用 `get_position_score("", [0,0,10,10], [20,0,30,10])` | **`1.0000`** | `0.0000` |

对称性断言通过：`left(A,B) == left(B,A) == 1` 且 `top(A,B) == top(B,A) == 1`。

### 反证检查与未做项

- **已查证的反对证据/既有记录**：
  1. 网页检索确认官方仓库已存在开放议题 `Vchitect/VBench#214`（报告相同的正负号缺失与同类框混装问题），截至提交 `fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490` 仍未修复。因匿名 `api.github.com` 触发 403 限流，未能抓取完整 issue/PR 列表与维护者回复记录。
  2. 论文附录对轴向距离的文字描述确实未指定正负号，因此“不判正负”在某种程度上与附录宽松表述一致；但主文第 3.1 节声称按提示词评测四类空间关系且参考 T2I-CompBench `[44]`，同时无论主文还是附录均未允许将“两辆自行车、零辆汽车”判为满分。
  3. `VBench_full_info.json` 全部 84 条均使用规范关系字符串，故 `locality in '...'` 子串缺陷仅在自定义调用方传入异常串时触发。
  4. `VBench-2.0` 的 `dynamic_spatial_relationship.py` 已改用 VLM 判分，不影响新版动态空间关系维度。
- **未做项**：未在 LaVie、ModelScope、VideoCrafter、CogVideo 的原始生成视频上重跑 GRiT 检测器并重算 `spatial_relationship`，因此无法定量给出论文表 1 各模型分数虚高幅度或排名是否改变。
- **结论边界**：本记录仅证实评测代码存在逻辑缺陷（方向不区分与类别混装），不主张作者存在主观造假或学术不端，也不声称论文主排名必然翻转。

### 附件清单、许可与 AI 参与披露

- 附件：[evidence/verify_vbench_spatial.py](evidence/verify_vbench_spatial.py) — 来源：本次调查自编；用途：零依赖离线/AST 复现实验脚本；许可：按仓库 `MITNC-1.0` 授权，允许公开。
- 本文档按 `MITNC-1.0` 授权，内含的表格数据按 `CC BY 4.0` 授权，均允许公开。
- AI 参与披露：本次代码定位、文献比对、最小脚本编写与交叉自查均在 Google Antigravity 中由 Gemini 模型协同完成（未使用 Claude；AI 交叉自查不计作人工独立复核）。无已知利益冲突。
