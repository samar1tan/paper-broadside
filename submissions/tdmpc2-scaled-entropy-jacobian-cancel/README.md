# 新主张 · https://arxiv.org/abs/2310.16828v2

## 一句话标题

TD-MPC2 策略熵计算先除后乘消去 tanh 修正项，并在零点附近产生极点

## 一分钟读懂

TD-MPC2 用一个随机策略先验辅助规划，并加最大熵奖励防动作分布过早塌缩。高斯动作经双曲正切 tanh 压缩到区间后，真实对数概率要减去边界压缩修正项，即雅可比项。但官方实现先用压缩前对数概率乘以动作维度，再除以压缩后的对数概率并乘回负值，且未阻断梯度。结果修正项被近似消掉：动作接近边界时均值梯度几乎归零，压缩后对数概率接近零时还会出现极大梯度极点。该项系数较小且有梯度裁剪，对论文主表分数的影响尚未重训验证。

## 原说法

TD-MPC2 论文第 3.1 节将策略先验描述为随机最大熵策略，附录第 6 表给出默认熵系数 1e-4、对数标准差范围负 10 到 2；官方仓库日志也记录带 tanh 雅可比修正的 entropy。按常规定义，策略目标实际优化的那项按动作维度缩放的熵应保留 tanh 压缩修正项，避免动作贴近边界时熵估计失真。

## 动手核对

取 6 维动作、对数标准差全为 0、采样噪声全为 0。先看正常对照均值全为 0，此时 tanh 修正项近似为 0。再把均值改为全为 2，压缩前对数概率 lp0 约为 -5.51，经 tanh 修正后 lp1 约为 +10.39。请按公式 -lp1 乘以 (6 乘以 lp0) 再除以 (lp1 + 1e-8) 手算一步，并判断是否接近真实缩放熵 6 乘以 (-lp1)。

## 核对结果

纯 Python 复算（PyTorch 核对一致）：均值 0 时代码与 6×(-lp1) 均约 +33.08；均值 2 时 6×(-lp1) 为 -62.32、均值导数 -11.57，代码得 +33.08、均值导数仅 +5.9e-9。lp1 趋 0（均值约 1.0334）时，均值与对数标准差导数飙至 +5.13e9、-3.31e9。未重训 RL。

## 证据边界

熵系数 1e-4 相对归一化价值较小，-d*lp0 仍约束对数标准差；梯度裁剪 20 限范数不改方向。未重跑完整 RL，主表分数与排名影响未知。仓库已有未合并修复 PR nicklashansen/tdmpc2#95。匿名 GitHub API 受 403 限流，议题查自网页搜索。不涉及不端指控。

## 来源定位

https://arxiv.org/abs/2310.16828v2 arXiv v2 (2024-03-21, ICLR 2024) 第 3.1 节式 (4)、附录第 6 表；https://github.com/nicklashansen/tdmpc2/blob/332f19e4aba4bffe2dc736f45ea7f7bdc585903a/tdmpc2/common/world_model.py commit 332f19e4 第 168-185 行；同提交 math.py 第 16-29 行、tdmpc2.py 第 219-227 行、config.yaml 第 45-47 行。

## 调查记录

### 1. 版本、入口与复核范围

- 论文：*TD-MPC2: Scalable, Robust World Models for Continuous Control*，`arXiv:2310.16828v2`（提交 `2023-10-25`，修订 `2024-03-21`，ICLR 2024），访问日期 `2026-12-30`。
- 代码：`https://github.com/nicklashansen/tdmpc2`，固定提交 `332f19e4aba4bffe2dc736f45ea7f7bdc585903a`（推送时间 `2026-10-20T23:34:54Z`）。
- 生效配置与调用链（静态追踪）：`tdmpc2/config.yaml:45-47` 默认 `log_std_min: -10`、`log_std_max: 2`、`entropy_coef: 1e-4`。训练入口 `tdmpc2/trainer/online_trainer.py:122` 与 `tdmpc2/trainer/offline_trainer.py:78` 调用 `self.agent.update(self.buffer)` → `tdmpc2/tdmpc2.py:313` `self.update_pi(zs.detach(), task)` → `tdmpc2/tdmpc2.py:219` `self.model.pi(zs, task)` → `tdmpc2/tdmpc2.py:226`：
  `pi_loss = (-(self.cfg.entropy_coef * info["scaled_entropy"] + qs).mean(dim=(1,2)) * rho).mean()`
  注意：`world_model.py:183` 记录的 `"entropy": -log_prob` 保留了雅可比修正项，但 `update_pi` 实际优化的是 `info["scaled_entropy"]`（`world_model.py:184`）。

### 2. 数学推导与代码对照

`tdmpc2/common/world_model.py:168-185`（配合 `tdmpc2/common/math.py:16-29`）：

1. 压缩前：`lp0 = math.gaussian_logprob(eps, log_std)`（对各维求和，常数项为 `0.9189385175704956`）。
2. 乘以动作维度：`scaled_log_prob = lp0 * size`（`size` 为动作维度 `d` 或多任务有效维度）。
3. 重参数化与 `tanh` 压缩：`action = mean + eps * log_std.exp()`，随后 `mean, action, lp1 = math.squash(mean, action, lp0)`，其中 `lp1 = lp0 - sum_i log(relu(1 - tanh(u_i)^2) + 1e-6)`。
4. 先除后乘（未 `.detach()`）：`entropy_scale = scaled_log_prob / (lp1 + 1e-8)`，`scaled_entropy = -lp1 * entropy_scale`。

合并得到精确恒等式：

$$
\text{scaled\_entropy} = -d \cdot \text{lp}_0 \cdot \frac{\text{lp}_1}{\text{lp}_1 + 10^{-8}}.
$$

由此直接推出两项后果：
- 当 $|\text{lp}_1| \gg 10^{-8}$ 时，$\text{lp}_1$ 被分子分母抵消，$\text{scaled\_entropy} \approx -d \cdot \text{lp}_0$，完全丢弃 `tanh` 雅可比修正项；因为 `lp0` 不依赖 `mean`，对 `mean` 的导数 $\partial\,\text{scaled\_entropy}/\partial \mu = -d \cdot \text{lp}_0 \cdot \frac{10^{-8}}{(\text{lp}_1 + 10^{-8})^2} \cdot \frac{\partial \text{lp}_1}{\partial \mu}$ 被压到 $O(10^{-8})$。
- 当 $\text{lp}_1$ 穿过 $0$（例如标准差不大而动作进入中等饱和区）时，分母 $\text{lp}_1 + 10^{-8}$ 逼近零，导致前向值在 $0$ 与 $-d \cdot \text{lp}_0$ 之间跳变，且对 $\mu$ 和 $\log\sigma$ 的导数按 $(\text{lp}_1 + 10^{-8})^{-2}$ 发散。

### 3. 最小对照与复算结果（离线脚本 + PyTorch 复核）

使用零依赖 Python 3.9+ 标准库脚本 [evidence/verify_tdmpc2_scaled_entropy.py](evidence/verify_tdmpc2_scaled_entropy.py) 在 `python3 -I` 隔离模式下复算（仅复算公式，未运行完整 `torchrl`/MuJoCo 训练），并用本地 PyTorch 2.5.1 自动微分交叉核对（关键数值一致至 7 位有效数字）：

| 样例 | 参数 | `lp0` / `lp1` | `-lp1` | `d * (-lp1)` | 代码 `scaled_entropy` | `∂/∂μ[0]` (真 / `d*真` / 代码) | `∂/∂log_std[0]` (真 / `d*真` / 代码) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 正常对照 | `d=6, μ=0, log_std=0, ε=0` | `-5.513631 / -5.513637` | `+5.513637` | `+33.081823` | `+33.081787` | `0 / 0 / 0` | `+1.0 / +6.0 / +6.0` |
| 饱和反例 | `d=6, μ=2.0, log_std=0, ε=0` (`tanh=0.9640`) | `-5.513631 / +10.386317` | `-10.386317` | `-62.317902` | `+33.081787` | `-1.928028 / -11.568167 / +5.912608e-09` | `+1.0 / +6.0 / +6.0` |
| 高维反例 | `d=38, μ=1.5, log_std=0.5, ε=0` (`tanh=0.9051`) | `-53.919664 / +11.093579` | `-11.093579` | `-421.556004` | `+2048.947218` | `-1.810286 / -68.790887 / +3.013941e-07` | `+1.0 / +38.0 / +38.0` |
| 精确极点 | `d=6, μ≈1.033429, log_std=0, ε=0` (`tanh=0.7753`) | `-5.513631 / 0.000000` | `0.000000` | `0.000000` | `+0.000003` | `-1.550556 / -9.303334 / +5.129514e+09` | `+1.0 / +6.0 / -3.308178e+09` |
| 极点偏移 `1e-4` | `d=6, μ≈1.033529, log_std=0, ε=0` | `-5.513631 / +0.000930` | `-0.000930` | `-0.005582` | `+33.081431` | `-1.550635 / -9.303813 / +5.926384e-01` | `+1.0 / +6.0 / +5.617745` |

- 恒等式误差：在 `d ∈ {1, 4, 6, 21, 38}` 的 50 组随机样例上，`|code_se - (-d*lp0*lp1/(lp1+1e-8))|` 最大为 `1.137e-13`。
- 采样统计（标准库 Box-Muller，`d=6, μ~N(0, 1.5²), log_std=0, N=4096`）：`sign(scaled_entropy) != sign(-lp1)` 占 `2802/4096 (68.4%)`；`|lp1| < 0.1` 占 `66/4096 (1.61%)`，`|lp1| < 0.01` 占 `8/4096 (0.20%)`；均值 `-lp1 = -2.3559`，`d*(-lp1) = -14.1357`，代码 `scaled_entropy = +51.2186`。
- 中心差分校验：精确极点（`h=1e-10`）给出 `∂/∂μ[0] = +5.130746e+09`、`∂/∂log_std[0] = -3.308509e+09`，与解析值及 PyTorch 2.5.1 自动微分一致。

### 4. 反证、独立排除项与局限

- **已知上游讨论**：网页检索确认外部提交了未合并 PR `nicklashansen/tdmpc2#95`（*"Preserve the tanh Jacobian in the dimension-scaled policy entropy"*），在本文固定的 HEAD 提交 `332f19e4` 中仍未修复。因匿名 `api.github.com` 触发 403 限流，未能遍历仓库全部议题列表。
- **不纳入主主张的同区块观察**：(a) 论文 `iclr2024_conference.tex:198` 式 (4) 在最大化目标下写成 `-βH(p)`（符号笔误），而代码 `tdmpc2.py:226` 实际最大化 `qs + entropy_coef * scaled_entropy`；(b) `world_model.py:160-168` 在多任务掩码后仍对被置零的填充维累加 `-0.5*ln(2π)`（例如 `A_valid=1` 填充至 `A_max=6` 会带来 `+4.594698` 的常数偏移），与论文第 3.3 节和附录 `:393` 描述不完全一致。两者仅作为背景备注，不与主主张混并。
- **最有力的替代/缓释解释**：(1) `entropy_coef = 1e-4` 相对经 `RunningScale` 归一化的 `qs`（量级约 `O(1)`）较小；(2) `-d*lp0` 仍能作为未压缩高斯熵正则项约束 `log_std` 不塌缩；(3) `tdmpc2.py:228` 的 `grad_clip_norm = 20` 会截断极点处梯度范数（但不能修正被单一极点样本主导后的梯度方向）。因此，不能仅凭该代数错误断言论文主表分数必然显著改变。
- **什么结果会推翻本判断**：若官方发布说明或后续实验明确表示该 `entropy_scale` 写法是刻意设计的无雅可比正则项，或固定提交后的代码已通过测试证明 `scaled_entropy` 保留了雅可比项。
- **未做项**：未在 DMControl / Meta-World / ManiSkill2 / MyoSuite 环境上重训完整 TD-MPC2，因此主表与曲线的具体分数变化和排名影响均标记为未知。本记录仅陈述公式与代码路径差异，不作学术不端判断。

### 5. 附件清单、许可与 AI 披露

- 附件：[evidence/verify_tdmpc2_scaled_entropy.py](evidence/verify_tdmpc2_scaled_entropy.py) — 自研零依赖 Python 3.9+ 离线复算脚本（无本地路径、无网络下载、无密钥），用于重现上表对照、恒等式检验、采样统计及中心差分梯度校验。许可：`MITNC-1.0（No Claude）`。
- 本稿正文遵循 `MITNC-1.0（No Claude）`，复算结果数据遵循 `CC BY 4.0`。
- AI 参与与独立性披露：文献检索、代码追踪、脚本编写与交叉自查均在 Google Antigravity 中由 Gemini 模型协同完成（未使用 Claude；AI 交叉自查不计作人工独立复核）。作者与该论文无利益关系。
