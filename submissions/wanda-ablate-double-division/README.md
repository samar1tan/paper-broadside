# 新主张 · https://arxiv.org/abs/2306.11695v3

## 一句话标题

Wanda 表 8 消融代码重复除以样本数，首样本权重放大 128 倍

## 一分钟读懂

Wanda 剪枝用权重绝对值乘以输入激活范数来决定删掉哪些连接。范数应由 128 条校准文本等权平均得出。就好比看一个人 128 天的表现，却误把第 t 天的分数按 1/t 加权，结果第 1 天说话的分量是第 128 天的 128 倍，有效样本数掉到约 18 条。主结果表 1 至表 3 用的类没有这个问题；但表 8 里给 Wanda 加权重更新的消融代码多除了一次样本数，使对照基准与消融组估计口径不同。该差异是否改变表 8 困惑度尚无 GPU 实测。

## 原说法

论文 arXiv:2306.11695v3（ICLR 2024）以权重绝对值乘输入 L2 范数评估重要性，使用 128 条 C4 校准文本。第 5 节表 8 中，LLaMA-7B 无更新为 7.26/8.57/11.53，顺序更新 7.32/8.59/10.89，迭代更新 7.26/8.68/11.43，并称权重更新几乎无改善。

## 动手核对

假设只有 2 个输入通道、2 条校准样本，权重均为 1，需删掉得分更小的 1 个通道。样本 1 平方激活为 [4, 1]，样本 2 为 [0, 5]。请先按等权平均算 [（第1条+第2条）/2]；再模拟消融代码：第 1 条先乘 2 再除以 1、第 2 条先乘 2 再除以 2，最后整体除以 2。猜一猜两种算法各会删掉哪个通道？

## 核对结果

离线纯 Python 复算显示：等权平均得 [2.0, 3.0]，删第 0 列；消融代码得 [4.0, 3.5]，改删第 1 列。样本对调后等权仍删第 0 列，消融代码改删第 0 列。在 N=128 单样本批次下，有效样本数仅 18.03/128，首样本占总权重 18.41%，是第 128 条的 128 倍。

## 证据边界

表 1–3 主结果（WrappedGPT）及表 8 幅度行均不受影响，仅表 8 的 Wanda 更新消融行受影响。附录表 17 显示无结构 50% 在 16–32 与 128 条样本间仅差 0.01–0.02，影响可能很小；未在 GPU 重跑 LLaMA-7B，表 8 各列（含 4:8、2:4、70%）实际变化未知。不构成不当行为指控。

## 来源定位

https://arxiv.org/abs/2306.11695v3 v3（2024-05-06，ICLR 2024）表 8（main.tex:566-604）及附录表 17（appendix.tex:296-318）；locuslab/wanda@8e8fc87b4a2f9955baa7e76e64d5fce7fa8724a6 的 lib/ablate.py:36-47,118-137、lib/layerwrapper.py:25-35、lib/prune.py:359,370-386、lib/prune_opt.py:332,343-358、main.py:66-78 与 scripts/ablate_weight_update.sh:1-32

## 调查记录

### 1. 版本与范围核查

- 论文：*A Simple and Effective Pruning Approach for Large Language Models*（Wanda），`https://arxiv.org/abs/2306.11695v3`（2024-05-06 修订，ICLR 2024），访问日期 `2026-12-30`。
- 代码：`https://github.com/locuslab/wanda` 提交 `8e8fc87b4a2f9955baa7e76e64d5fce7fa8724a6`（tarball 文件修改时间 2023-11-03，早于 v3）。
- 已确认 `arXiv:2306.11695v3` HTML 渲染的正式表号：主表 1–3 为 `tab:property`、`tab:zero_shot_results`、`tab:ppl_results`；第 5 节权重更新消融表 `tab:ablate_update` 为 **表 8**；附录校准样本量表 `appendix:tab:calibration-size` 为 **表 17**。
- 查重：本机核对 `paper-broadside` 参考仓 `main`（`858f5a9`）、`submissions/` 与公开 PR 列表，未见 Wanda 相关登记或开放 PR。

### 2. 代码路径与数学推导

官方消融脚本 `scripts/ablate_weight_update.sh:1-32` 以 `--nsamples 128 --sparsity_ratio 0.5 --sparsity_type {unstructured,4:8,2:4} --prune_method {ablate_mag_seq,ablate_wanda_seq,ablate_mag_iter,ablate_wanda_iter}` 调用 `main.py:74-75`，进入 `prune_ablate`（`lib/prune.py:359,370-386`；OPT 版本同见 `lib/prune_opt.py:332,343-358`）。每次前向钩子传入 `inps[j].unsqueeze(0)`，故每次调用 `tmp = 1`，累计 `t = 1, 2, ..., 128`。

- **洁净对照实现 `WrappedGPT.add_batch`**（`lib/layerwrapper.py:31-35`，供主表 `prune_wanda` 使用）：
  - 先 `scaler_row *= nsamples / (nsamples + tmp)`，再 `nsamples += tmp`，然后 `scaler_row += norm(inp, p=2, dim=1) ** 2 / nsamples`。
  - 对 `tmp = 1` 递推展开，精确得到等权均值：$S_N^{\text{Wrapped}} = \frac{1}{N} \sum_{t=1}^{N} \|X_{t,j}\|_2^2$。
- **消融实现 `AblateGPT.add_batch`**（`lib/ablate.py:36-43`，供 `ablate_wanda_seq` 在 L45-47、`ablate_wanda_iter` 在 L118-123 与 L133-137 使用）：
  - 第 38 行：`self.scaler_row *= self.nsamples / (self.nsamples+tmp)`
  - 第 40 行：`self.nsamples += tmp`
  - 第 41 行：`inp = math.sqrt(2 / self.nsamples) * inp.float()`（源自 SparseGPT Hessian 预缩放）
  - 第 43 行：`self.scaler_row += torch.norm(inp, p=2, dim=1) ** 2  / self.nsamples`
  - 因第 41 行已将 `inp` 乘以 $\sqrt{2/t}$，第 43 行平方后再除以 $t$，等价于每次贡献 $\frac{2}{t^2} \|X_{t,j}\|_2^2$。递推展开（对 $t \cdot S_t$ 裂项求和）精确得到：
    $$S_N^{\text{Ablate}} = \frac{1}{N} \sum_{t=1}^{N} \frac{2}{t} \|X_{t,j}\|_2^2$$
  - 常数因子 $2$ 不改变剪枝排序，但随步骤递减的权重 $1/t$ 破坏了等权性及样本顺序不变性。
  - 若每次批大小为 `tmp_m`、累计样本数为 `cum_m`，通式为 $\frac{1}{N} \sum_m \frac{2 \cdot \text{tmp}_m}{\text{cum}_m} \|X_{m,j}\|_2^2$。

### 3. 复算结果与对照样例（离线纯 Python 复算）

脚本 [evidence/verify_wanda_ablate.py](evidence/verify_wanda_ablate.py)（仅用 Python 3.9+ 标准库）执行上述递推公式与闭式表达式对照，**未执行 PyTorch 或 GPU 模型推理**：

| 用例 | 条件 | `WrappedGPT` 输出 | `AblateGPT` 输出 | 结论 |
| --- | --- | --- | --- | --- |
| 正常对照 | `N=2, tmp=1`, 两条相同样本 `[2, 1]` | `scaler_row=[4.0, 1.0]`, 比值 `2.000000`, 删第 1 列 | `scaler_row=[6.0, 1.5]`, 比值 `2.000000`, 删第 1 列 | 恒定范数下整体缩放 `2*H_N/N` 不改掩码 |
| 最小反例 | `N=2, tmp=1`, `x1=[2, 1]`, `x2=[0, sqrt(5)]`, `W=[1, 1]` | `scaler_row=[2.0, 3.0]`, 得分 `[1.414214, 1.732051]`, 删第 0 列 | `scaler_row=[4.0, 3.5]`, 得分 `[2.000000, 1.870829]`, 删第 1 列 | 掩码翻转（闭式误差 `8.88e-16`） |
| 顺序反转 | 反例样本顺序对调 `x2, x1` | `scaler_row=[2.0, 3.0]`, 删第 0 列 | `scaler_row=[2.0, 5.5]`, 删第 0 列 | `WrappedGPT` 不变，`AblateGPT` 依赖顺序 |
| 活跃配置权重 | `N=128, tmp=1`（表 8 设置） | 等权，`N_eff=128.00`, 首样本占 `0.78%` | `H_128=5.433147`, `N_eff=18.03/128 (14.09%)`, 首样本占 `18.41%`（`23.56x`），前 10 条占 `53.91%`, `w_1/w_128=128.0x` | 有效样本数降至约 1/7 |
| 合成递推核对 | `N=128, d_in=8`, seed=0, 64×8 高斯 `W` 50% 行剪枝 | — | 递推与闭式最大误差 `2.78e-16`；行掩码对称差 `20/512 (3.91%)` | 仅校验递推式，非真实 LLM 激活 |

表注：全部数值均来自纯 Python 标准库对 `lib/layerwrapper.py:31-35` 与 `lib/ablate.py:36-43` 递推式的离线复算；未运行 PyTorch/CUDA 或 LLaMA-7B。

### 4. 反证、替代解释与限制

- **主结果未受影响**：`main.py:68-69` 调用的 `prune_wanda` 使用 `WrappedGPT`（无 `sqrt(2/nsamples)` 预缩放），因此表 1–3 主结果及表 8 的无更新基准行、幅度剪枝行（`ablate_mag_*` 不读取 `scaler_row`）均不受此缺陷影响。
- **可能的缓解证据（关键反证）**：附录表 17（`appendix:tab:calibration-size`）报告 LLaMA-7B 无结构 50% 剪枝在 `N=1, 16, 32, 64, 128` 下的 WikiText 困惑度分别为 `7.46, 7.27, 7.28, 7.28, 7.26`。`AblateGPT` 的有效样本数 `18.03` 落在 `16–32` 区间附近，提示无结构 50% 下的困惑度偏移可能很小。但在 `4:8`、`2:4` 及 `70%` 极端稀疏度下未见对应样本量敏感性表，且因首样本权重高达 18.41%，具体结果受校准样本排列影响，未在 GPU 重跑前对表 8 的实际影响为**未知**。
- **上游检索受限**：匿名 `api.github.com` 触发 403 限流，本次通过网页检索与仓内 `README.md` 检查社区反馈；检出 LLaMA-2 钩子零值相关 issue（`locuslab/wanda#23`、`locuslab/wanda#38`），未见提及 `lib/ablate.py` 双重除法问题的 issue/PR/勘误。
- **替代解释**：从代码结构看，第 41 行 `math.sqrt(2 / self.nsamples)` 是 SparseGPT 构造 Hessian $H = \frac{2}{N} X X^\top$ 所需的预缩放，将其直接放在 `scaler_row` 更新之前大概率属于代码拼接疏漏而非刻意加权设计；论文与 README 均未声明对校准样本做 `1/t` 衰减加权。
- **推翻条件**：若作者证实表 8 数据并非由 `locuslab/wanda` 的 `AblateGPT`（或同构脚本）生成，或者在修复该行后重跑 LLaMA-7B `ablate_wanda_seq` / `ablate_wanda_iter` 所得表 8 数值与原文几乎无差，则关于“表 8 数值受此实现影响”的担忧随之收窄或消除（但仓库 `lib/ablate.py:41,43` 的算术缺陷本身仍客观存在）。

### 5. 未做项与下一步

- 未下载 LLaMA-7B 权重或在 GPU 上重跑 `scripts/ablate_weight_update.sh`（无本地权重与 CUDA 环境）。
- 下一步：在具备 GPU 与 C4 校准集的环境下，将 `lib/ablate.py:41` 预缩放移至 `scaler_row` 更新之后（或改用未缩放张量累加 `scaler_row`），重跑表 8 的 `50%`、`4:8`、`2:4` 与 `70%` 两组消融并对比困惑度与样本顺序稳定性。

### 6. 附件、许可、AI 参与与利益关系

- 附件：[evidence/verify_wanda_ablate.py](evidence/verify_wanda_ablate.py)（原创零依赖复算脚本，离线运行，无外部网络或绝对路径，可公开，按 MITNC-1.0（No Claude）授权）。
- 正文与派生说明按 CC BY 4.0 授权（原创代码与脚本按 MITNC-1.0（No Claude）授权）。
- AI 参与披露：本次代码定位、公式推导、复算脚本与草稿撰写使用 Google Antigravity + Gemini（未使用 Claude；AI 交叉自查不计作人工独立复核）。
- 利益关系：无利益冲突，未向第三方举报或推送远程分支。
