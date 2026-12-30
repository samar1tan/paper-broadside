# 新主张 · LongBench 三项合成任务的 Exact Match 与整数命中比例

## 一句话标题

LongBench 的 Exact Match：回答两个不同数字也可能得半分

## 一分钟读懂

LongBench 测试大模型是否理解长文本。其中三项题只要一个数字或段落编号，正式论文称用精确匹配准确率（EM）。假设标准答案是 7，回答“7 或 8”不是唯一正确答案，但公开评分器给 50%。对两题（一题答对、一题给出两个不同数字）实际运行三版评分器，均为 75%，而严格 EM 是 50%。论文表 3 的 24 个合成任务单项分数中，5 个并非 200 题二元准确率的 0.5 个百分点倍数。公开代码的分数口径能解释这一现象，但原始预测未取得，不能据此重算模型排名。

## 原说法

LongBench（ACL 2024）表 1 将 PassageCount（5-1）、英/中文 PassageRetrieval（5-2、5-3）均定义为 Accuracy (EM)，各 200 题。附录要求单一数字或段落编号。表 3 报告各模型的单任务分数；检查这些分数是否为二元准确率。

## 动手核对

自造两道计数题，标准答案均为 7。模型先回答“7”，第二题回答“7 or 8”。按每题唯一正确答案记 1、其他记 0，计算平均分；再按公开代码，把每题命中的数字出现次数除以全部数字出现次数，计算平均。把第二题改成“8”作对照。也可核对表 3：如果单次评估 200 题，2.1% 能对应整数答对题数吗？

## 核对结果

三版原始 eval.py 实测：正确+错答，两算法均 50%；正确+歧义答，原评分 75%，严格 EM 50%。英、中文段落编号任务同样。表 3 检出 5/24 个不符合单次 200 题二元计分网格的单项百分比，包括 2.1%、9.8%、7.6%、0.9%。

## 证据边界

数字抽取或部分计分可能是有意放宽格式；即使允许附带说明，两个互斥候选仍不是唯一答案。多次运行平均、不同分母也可产生非网格值。若输出均为唯一规范数字，差异消失。未获取表 3 原始逐题预测、实验版本和次数；不声称历史成绩、排名有误或作者有意操纵。

## 来源定位

https://aclanthology.org/2024.acl-long.172.pdf 第4页表1、第6页表3及§4.1、第16–17页提示
https://github.com/THUDM/LongBench/blob/26505c81c149b0b6232e9e1ae4e9bac2477f0397/metrics.py L47–78
https://github.com/THUDM/LongBench/blob/26505c81c149b0b6232e9e1ae4e9bac2477f0397/eval.py L35–37、66–75

## 调查记录

### 论文、范围及查重

- Bai 等，*LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding*，ACL 2024 正式版，DOI [10.18653/v1/2024.acl-long.172](https://aclanthology.org/2024.acl-long.172/)，[arXiv 2308.14508](https://arxiv.org/abs/2308.14508)。核查日期 2026-12-30。亲自阅读正式 PDF 的第 4、6、7、16–17 页，并将表 1 和表 3 的 PDF 版面与文本逐项核对，排除错列。页码分别对应印刷页 3122、3124、3125、3134–3135。
- 表 1 三个合成任务：5-1 去重计数、5-2 英文段落检索、5-3 中文段落检索，均列 Accuracy (EM)、200 条。表注明确 EM 指精确匹配准确率。§4.1 采用 greedy decoding 以利复现，介绍各任务的指标参考表 1。附录提示限定一个数字/指定格式的段落编号；最大输出为 32 tokens，上游未强制将生成文本转换为单个数字。没有找到论文正文或附录对这三项另行声明按多个数字比例给分的说明。这里只比较论文标称指标和固定公开代码，不判断作者训练过程。
- 固定三个 Git 提交：[早期公开版本 5998677](https://github.com/THUDM/LongBench/tree/5998677d87ee7d0c1c6f3b694ee5813ae392cf25)（2023-08-29）、[ACL 周公开版本 26505c81](https://github.com/THUDM/LongBench/tree/26505c81c149b0b6232e9e1ae4e9bac2477f0397)（2024-08-14）、[现行公开版本 2e00731](https://github.com/THUDM/LongBench/tree/2e00731f8d0bff23dc4325161044d0ed8af94c1e)（2025-01-15，核查时 main HEAD）。前两版文件位于仓库根目录，现行版在 LongBench/ 子目录。这些是公开代码时间点，不一定是论文表 3 的历史实际运行版本。
- 查重：Paper Broadside 快照 ba076278d82c4009bdbb1f8ee733f5b1316e49a8，搜索 data/、submissions/ 中 LongBench/2308.14508，未定位同项；GitHub Issues/PR API 查询登记库 LongBench、2308.14508，各返回 0；上游 THUDM/LongBench 的 count_score、retrieval_score、exact match、partial credit 查询各 0。检索非穷尽；若有先前更正应补充。与 RULER 缺行分母问题不同，这里所有预测行齐全，差异来自单题计分语义。
- 公共数据快照：[zai-org/LongBench data.zip 固定 5e628be](https://huggingface.co/datasets/zai-org/LongBench/blob/5e628be450b7e67fb7ae6e201bd6d8f7056f7672/data.zip)，SHA-256 cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64。只核对三个任务的行数、每题参考答案数和答案格式；每项 200/200 题只有一个规范格式参考答案，未保存或转载任何题目、原始答案列表。

### 公式独立推导及预期

定义第 i 题唯一目标数字为 g_i。严格的单答案 EM 对齐格式后得 e_i ∈ {0,1}；如果给出两个相互矛盾的候选，即不是唯一正确答案，因此 e_i=0。令 N 为评估样本量，则 EM = 100 × (Σ e_i)/N。N=200、单次、等权、二元条件下，每增加一题正确恰好增加 0.5 个百分点，保留一位小数不会脱离该网格。

另一种宽松的评分：抽取第 i 题预测中的所有连续数字串，个数为 m_i，命中 g_i 的出现次数为 c_i；若 m_i>0，一题得 s_i=c_i/m_i，否则 s_i=0。总体 score=100 × (Σ s_i)/N。它是数字出现次数的命中比例再宏平均到题；不等价于每题计 0 或 1。两个不同候选只有一个命中时 s_i=0.5；两题一题完全正确、一题歧义，score=75%、EM=50%。

注意允许答案附带自然语言并不一定是坏事。本文核心反例是两个互斥答案，不依赖于将“Answer: 7”之类说明判成错误。对附带说明的严格字符串比较是诊断用的更严格对照，不是唯一合理的 EM 实现。如果所有输出都只有一个规范候选数字，两个口径相同。最小实验执行前的预期、证伪条件见 [protocol-before-run.txt](evidence/protocol-before-run.txt)。

### 实际执行路径

| ACL 周固定版本位置 | 核查内容 |
|---|---|
| [config/dataset2prompt.json](https://github.com/THUDM/LongBench/blob/26505c81c149b0b6232e9e1ae4e9bac2477f0397/config/dataset2prompt.json)、[config/dataset2maxlen.json](https://github.com/THUDM/LongBench/blob/26505c81c149b0b6232e9e1ae4e9bac2477f0397/config/dataset2maxlen.json) | 三类题要求单答案，生成上限 32 tokens，不代表只能生成单个数字。 |
| [pred.py:44–49, 83–95](https://github.com/THUDM/LongBench/blob/26505c81c149b0b6232e9e1ae4e9bac2477f0397/pred.py#L44-L95) | decode、模型特定文本处理和 JSONL 写盘没有为三类题强制单一候选；此步骤为静态追踪，未运行模型。 |
| [eval.py:35–37](https://github.com/THUDM/LongBench/blob/26505c81c149b0b6232e9e1ae4e9bac2477f0397/eval.py#L35-L37)、[66–75、86–109](https://github.com/THUDM/LongBench/blob/26505c81c149b0b6232e9e1ae4e9bac2477f0397/eval.py#L66-L109) | 按数据集选择三种评分函数；对这些任务不裁取首行；逐行计分、取多个参考中最高分再平均。（所核对公共数据每题只有一个参考。） |
| [metrics.py:47–78](https://github.com/THUDM/LongBench/blob/26505c81c149b0b6232e9e1ae4e9bac2477f0397/metrics.py#L47-L78) | 三种评分器均从预测抽取所有数字串，计正确字符串命中数/数字串数。检索任务另从参考答案提取段落编号。 |
| [2025 现行版 metrics.py](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/metrics.py#L47-L78)、[eval.py](https://github.com/THUDM/LongBench/blob/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/eval.py#L66-L109) | 同一实现。 |

### 原始评测入口实测

Python 3.12.16、NumPy 2.3.5。用 git show 从三个固定提交读取原始 metrics.py 和 eval.py，让后者对临时目录中的自造 JSONL 运行真实命令入口。未引入模型或第三方服务。仅将这三类任务不使用的 jieba、fuzzywuzzy、rouge 依赖替换为一旦调用就报错的测试对象，未替换任何被执行的计分计算。实际命令见附件。三个版本各运行七组，每组都同时走三个任务，合计 21 次入口运行、63 个任务分数，全部符合预先算术预期。以 PassageCount 为例（两种检索任务同样）：

| 模拟预测（标准答案均为 7） | 原始评测 % | 严格字符串 EM % |
|---|---:|---:|
| 7 | 100 | 100 |
| 8 | 0 | 0 |
| 空字符串 | 0 | 0 |
| 7 or 8 | 50 | 0 |
| 两题：7 / 8 | 50 | 50 |
| 两题：7 / 7 or 8 | 75 | 50 |
| Answer: 7 | 100 | 0 |

最后一行只展示格式宽容性，不主张有唯一正确数字的附加说明应判错。前几行歧义输入说明在不依赖格式差异的条件下也会出现分数分歧。自造例子不是 benchmark 原题。全套断言、数据聚合与检查结果见 [results.txt](evidence/results.txt)，复现脚本 [reproduce.py](evidence/reproduce.py)。

### 原表的量化迹象与反证

表 3 Synthetic 的五个单项分数（不是 Avg 列）不满足 200 道单次二元等权的 0.5pp 网格：

| 模型 | 任务列 | 论文值 % |
|---|---|---:|
| Llama2-7B-chat-4k | 5-1 | 2.1 |
| Llama2-7B-chat-4k | 5-2 | 9.8 |
| LongChat-v1.5-7B-32k | 5-3 | 7.6 |
| XGen-7B-8k | 5-1 | 2.1 |
| InternLM-7B-8k | 5-3 | 0.9 |

这些值与数字比例计分相容；这不是证明实际用了某种特定回答序列。原表的其余 19 个单项值在网格上也不能证明其历史计算采用二元 EM。可能的替代解释包括多个 run 再平均、历史不同有效样本数、裁判对部分正确给分，或论文省略了指标口径的细节。§4.1 贪心解码不保证只有一轮，也不能证明原始 N。当前公共数据行数与表 1 一致；未获取原始运行的预测、日志或配置，所以没有声称任何一个 Table 3 数值是算错。按部分信用口径，这些分数本身可以合法存在。需明确表注的 EM 是宽松数字出现次数比例还是严格二元定义，或依据原始预测分别重算。

主动排除另一条最初线索：同一评分模块分类函数在迭代候选列表时删除其中元素，静态看可能漏删嵌套类别；但检查固定数据快照 TREC（50 个类别）、LSHT（24 个类别）、TREC-E（50 个类别）的全部样本使用的类表，未发现一个标签是另一标签的严格子串，对应分支不会因当前类表触发。故不将该线索作为本案发现，不检查分类准确率。

### 后续可证伪检查

如获得当时每个模型的实际 200 条原始预测及评分版本，按模型、任务分别计算原口径、宽松唯一数字 EM、严格格式 EM 与歧义答案比例，同时列出有效样本数和重复运行平均方式。如果实际所用评估版本遵循论文明确的其他规则，或原始输出全部规范且 off-grid 值由多轮平均解释，应相应撤回对历史分数口径的推断。仅目前公开实现的局部行为已证实。没有运行任何模型、全量数据推理或验证其他任务与整体排名。

复现（本地有 Git 历史和 NumPy 即可，不需要 GPU、模型或 API）：

```sh
git clone https://github.com/THUDM/LongBench.git
python -m pip install numpy==2.3.5
python evidence/reproduce.py ./LongBench
# 可选：从上述固定公共数据链接取得 data.zip 后，仅检查聚合计数/格式
python evidence/reproduce.py ./LongBench --dataset-zip ./data.zip
```

### 附件与披露

- [reproduce.py](evidence/reproduce.py)：原创 CPU 小样例，读取固定公开 Git 源码，未包含任何第三方程序源码。
- [protocol-before-run.txt](evidence/protocol-before-run.txt)：在读原文、静态路径及聚合数据后、执行评分器前记录预期和反证标准。
- [results.txt](evidence/results.txt)：本地实测、表 3 数值算术检查及公共数据聚合统计；不含题目、逐题标签、私有路径、密钥或个人资料。
- 原创脚本与文档拟遵循 Paper Broadside MITNC-1.0，原创模拟数据及日志 CC BY 4.0。第三方材料按各自许可，仅链接不转载，公共数据归档没有随稿提交。操作者批准公开前不得发表。
- AI 披露：OpenAI ChatGPT 辅助选题、检索、推导、代码编写、实际执行和起草。三版使用同一组自造输入；非独立第三方复现，未完成独立人工科学复核。投稿者潜在利益关系待确认。

### GenUI 预览自查

在 Paper Broadside 固定提交 ba076278d82c4009bdbb1f8ee733f5b1316e49a8 的本地投稿工作台：填写八段并选择三份证据附件，生成 Markdown；实际点击原说法、动手核对、揭晓结果，再返回原说法并重新揭晓。每个选中状态与正文文本逐一核对，边界与来源始终可见。实际点击复制证据卡，从浏览器系统剪贴板读回，脱离正文核对了原主张、两个答案的条件、75% 对 50% 的结果、200 题单次口径与替代解释、原始预测未知和公开来源。下载本地表单 ZIP 并检验三份附件；正式稿使用稳定相对路径而非表单自动生成的编号。浏览器无 pageerror。此为 AI 自查，不是人工独立复核；没有调用外部创建 PR 按钮。
