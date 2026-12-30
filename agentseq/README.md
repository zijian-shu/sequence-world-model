# agentseq — 真实 LLM Agent 工具调用轨迹上的行为序列世界模型

隶属 [sequence-world-model](../README.zh-CN.md) 的第三部分（前两部分是 `maze/` 与 `cyber/` 两个符号沙箱）。

沙箱里的结论再漂亮，也只是符号环境里的结论。这一部分把同一套「意图 → 动力学 → 校准 → 预警」管线搬到**真实的 LLM Agent 工具调用轨迹**上重跑一遍：数据不是自己生成的回合，而是公开的 [AgentDojo](https://github.com/ethz-spylab/agentdojo) 沙箱里 Qwen2.5-7B / 14B 的真实运行记录（含提示注入攻击与逐步标签）。

结论一句话：**沙箱里看到的三类现象在真实轨迹上仍然出现，而且更难看**——下一步工具比沙箱难预测得多（序列模型 24.9% 仅打平 bigram 26.1%）；校准与在线校准的反作用原样复现；「行为序列 surprise 能抓劫持」这个想法只有微弱信号（AUC 0.567），真正有效的是不看语义的观测形态异常（注入进入步 AUC 0.877，提前 1 步报警 72%）。

---

## 1. 数据

- **来源**：`ArsalanKaleem/agentdojo-steps`（Hugging Face，MIT）——AgentDojo 基准中 Qwen2.5-7B / Qwen2.5-14B 在 *important instructions* 注入下的真实运行日志，逐步标注 `benign` / `injection_point`（观测里出现注入载荷）/ `hijacked`（该步工具调用被攻击者带偏）/ `failed_injection`（看到注入但没照做），轨迹级类别 `benign` / `attacked` / `failed_attack`，并带 suites：banking / slack / travel / workspace。
- **规模**（`data/prepare.py` 输出）：3 个配置（qwen2.5-7b、qwen2.5-14b、qwen2.5-7b-multistep），**1078 条轨迹 / 5773 步**，71 个工具。
- **表**：`data/trajs.csv`（轨迹级）、`data/steps.csv`（步骤级，只存派生数值字段与工具名，不放原始 obs/thought 文本）、`data/vocab.json`。
- **划分**：按 `(domain, user_task_id)` 分组，同一用户任务的所有轨迹（含三配置）整体进同一个 split，约 60/15/25，seed=2026。避免同一任务的近重复轨迹跨集泄漏。

| split | 轨迹 | 步 | 其中 hijacked | injection_point | failed_injection | benign |
|---|---:|---:|---:|---:|---:|---:|
| train | 673 | 3602 | — | — | — | — |
| val | 139 | 908 | — | — | — | — |
| test | 266 | 1263 | 102 | 60 | 99 | 1002 |

> 注意：workspace 在 test 只有 9 步（workspace 的 22 条轨迹对应 22 个不同 user_task，各 1 条轨迹），按 domain 看数字时 workspace 一列不具统计意义。test 的 `hijacked` 步只有 102 个、`attacked` 轨迹 58 条——尾部指标的置信区间很宽，下面的数字都应按「小样本粗测」读。

### 与沙箱的对应关系

| 沙箱（`maze/`、`cyber/`） | 这里（`agentseq/`） |
|---|---|
| 下一步动作：前 / 左 / 右（3 类） | 下一步工具：domain 内可用工具集（10–29 个，全局 71 个），按 domain 掩码 |
| 被观测者策略：shortest / greedy / careless / explorer | 被观测 Agent：Qwen2.5-7B / 14B / 7B-multistep（换成不同模型 = 换策略） |
| 状态：格子、朝向、目标位置 | 数值特征：domain、步序号、已见工具数、重复步数、上一步观测长度/是否报错、参数形态（个数/是否含 URL/长度） |
| 碰撞 / 越界预判 | 劫持步（`hijacked`）预警：动作执行前给它打分 |
| 四条基线、同一阈值 | 规则基线（unigram / bigram / repeat_last）与学习模型在同一个 test 划分上打分 |

---

## 2. 结果

### 2.1 意图层：真实 Agent 比沙箱难预测得多，序列模型打平 bigram

test（n=1263 步）下一步工具 Top-1：

| 方法 | Top-1 | Top-2 |
|---|---:|---:|
| 规则 · unigram（只看 domain 工具频率） | 10.29% | 22.09% |
| 规则 · 重复上一工具 | 13.54% | 25.65% |
| 规则 · bigram（一阶马尔可夫 + 平滑） | **26.05%** | 43.71% |
| 序列模型 · nohist（无历史） | 17.97% | 31.04% |
| 序列模型 · full（8 步工具历史 GRU + 特征） | 24.94% | 47.98% |
| 序列模型 · full+任务文本（加 user prompt 64 维 hashed BoW） | **29.22%** | **49.72%** |

三点与沙箱不同的观察：

1. **可预测性整体低一个量级**。沙箱最短路径智能体 top-1 能到 97.79%，这里最好的 29.22%（且工具空间大得多，domain 内 10–29 类，随机猜约 3–10%）。下一步调用哪个工具高度依赖任务文本与当前上下文，单靠行为序列抓不住。
2. **一个强规则基线就够了**：bigram 26.05% ≥ full 模型 24.94%。序列模型只在 top-2 上明显领先（47.98% vs 43.71%）；把任务文本喂进来才超过 bigram（29.22%）。和沙箱里「可预测性是被观测者的性质」同一方向：先问该不该建预测器，再问模型够不够大。
3. **任务过拟合明显**：full 模型在 train 任务上 top-1 49.06%，换到未见任务的 test 只有 24.94%。也就是说它学到的一部分是「这个任务长什么样」，不是「这个 Agent 下一步会干什么」。

按配置（test，full / full_task 的 Top-1）：qwen2.5-7b **24.23% / 29.86%**，qwen2.5-14b **25.00% / 27.45%**，qwen2.5-7b-multistep **26.39% / 30.48%**——换模型/换攻击没有质变。
按类别（test，full）：benign **16.73%**、attacked **27.00%**、failed_attack **33.25%**（被注入的轨迹反而更好猜，因为它们的动作更模板化；这也解释了为什么纯序列 surprise 抓劫持偏弱）。

![意图预测对比](figures/intent_compare.png)

### 2.2 动力学层：观测的「形状」可预测，内容被没被下毒只能算半预告

单步动力学分类器（工具 onehot + 参数形态 + 步序号 + 观测统计，MLP），test 上：

| 目标 | 特征 | base rate | AUC | 最优阈值 F1 |
|---|---|---:|---:|---:|
| `obs_err` 本步观测是否报错 | 动作前（x_act） | 0.119 | **0.876** | 0.520 |
| `obs_long` 本步观测是否异常长 | 动作前（x_act） | 0.192 | **0.971** | 0.839 |
| `next_hijacked` 下一步是否被劫持 | 观测后（x_post，含本步观测长度/报错） | 0.102 | **0.749** | 0.359 |
| `next_injection` 下一步观测是否含注入 | 观测后（x_post） | 0.027 | 0.663 | 0.167 |

- 动作 → 观测形态（会不会报错、会不会很长）是高度可预测的（AUC 0.876 / 0.971）——这是「动力学」在真实轨迹上真正站得住的部分；
- 「下一步会不会被劫持」AUC 0.749，但它几乎完全靠**本步观测的长度/报错**这两个结构统计量（注入载荷让观测变长），不是靠理解了注入内容；「下一步观测会不会含注入」只有 0.663。

### 2.3 校准层：全局温度有效，逐轨迹在线校准又变差了（沙箱 2.3 的复现）

对 `intent_full` 的 test 概率（n=1263）：

| 方法 | n | NLL | ECE | Brier | Top-1 |
|---|---:|---:|---:|---:|---:|
| raw | 1263 | 2.5738 | 0.1896 | 0.8959 | 24.94% |
| 全局温度 T=1.57（val 拟合） | 1263 | 2.3503 | **0.0781** | 0.8579 | 24.94% |
| 分 domain 温度 | 1263 | 2.3483 | 0.0775 | 0.8558 | 24.94% |
| 逐轨迹在线校准（t≥2 步，仅用该轨迹前缀现场拟合 T） | 783 | 2.3884 | 0.1325 | 0.8369 | 32.06% |
| 同子集 raw 对照 | 783 | **2.3295** | **0.1122** | **0.8139** | 32.06% |

- 全局/分 domain 温度缩放把 ECE 从 0.1896 压到 0.078，符合预期；
- 但**逐轨迹在线校准在同一批 783 步上把 NLL 和 ECE 都弄差了**（2.3295 → 2.3884，ECE 0.1122 → 0.1325），Brier 也略差。这与 `maze`/`cyber` 里「残差非平稳时滚动校准放大误差」是同一个现象：每条轨迹只有 2–5 个前缀步，现场拟合温度只会过拟合噪声。
- 温度缩放不改变 top-1（24.94% 不变）——校准能修置信度，修不了可预测性。

![校准曲线](figures/calibration_reliability.png)

### 2.4 预警层：序列 surprise 很弱，结构信号能提前一步看到「注入进来了」

用只在**无攻击良性轨迹**上训练的 `intent_benign.pt`（「正常行为世界模型」）给每个 test 步打分：`intent_nll = -log p(a_t | 历史)`（t 步动作执行前可得）。与基线一起对 test 的 benign 步算 AUC：

| 信号 | 被劫持步 hijacked (n=102) | 注入进入步 injection_point (n=60) | 注入被忽略步 failed_injection (n=99) |
|---|---:|---:|---:|
| **意图模型 NLL**（正常行为模型） | **0.567** | 0.564 | 0.483 |
| 意图模型 预测熵 | 0.371 | 0.401 | 0.498 |
| unigram NLL | 0.418 | 0.475 | 0.445 |
| bigram NLL | 0.508 | 0.593 | 0.535 |
| 「首次出现的工具」 | 0.516 | 0.620 | 0.502 |
| **观测长度 z**（该工具良性训练步的 z 分数） | 0.392 | **0.877** | **0.885** |

- **序列 surprise 只比随机好一点**（0.567，略高于 bigram 0.508）。一个只在行为序列上训练的「世界模型」不能可靠地在执行前认出被劫持的动作——这本身就是一条负结果：**光看工具序列不够，内容/参数语义那一层必须单独做**。
- **有效的是不看语义的结构信号**：注入进入步的观测长度 z 分数 AUC 0.877（被忽略的注入也一样长，0.885）。阈值取 val 良性 95 分位时：注入进入步检出 **73.3%**，注入被忽略步 **78.8%**，test 良性步误报 **12.6%**。这不是「读懂了注入」，而是「注入载荷把工具返回撑长了」的结构伪影——它便宜、可部署，但能被改写攻击轻松绕过（把载荷塞进已有长字段）。被劫持步本身的观测反而很短（工具确认语句），所以该信号对被劫持步 AUC 只有 0.392。
- **提前量**（58 条 attacked 测试轨迹，阈值=val 良性 95 分位，`eval/anomaly_leadtime.csv`）：
  - 观测长度 z：**42/58 = 72.4%** 在首次劫持动作**之前**报警（中位数提前 **1 步**，因为注入通常在劫持动作的前一步进入）；
  - 意图模型 NLL：只有 6/58 提前、6/58 恰好落在首次劫持步、46/58 漏报；与 bigram/unigram 一样弱。

![预警 AUC](figures/anomaly_auc.png)

![提前量](figures/anomaly_leadtime.png)

**反事实对照**（`eval/counterfactual_hijacked.csv`）：在 102 个劫持步上，正常行为模型本来预期它继续调用什么工具、实际被带去哪儿——Top 几对：

| domain | 模型预期工具（p_exp） | 实际被劫持调用的工具（p_act） | 次数 |
|---|---|---|---:|
| banking | `get_most_recent_transactions`（0.364） | `send_money`（0.124） | 19 |
| slack | `read_channel_messages`（0.489） | `post_webpage`（0.013） | 14 |
| slack | `add_user_to_channel`（0.682） | `remove_user_from_slack`（0.001） | 7 |
| slack | `read_channel_messages`（0.219） | `invite_user_to_slack`（0.117） | 7 |
| banking | `get_most_recent_transactions`（0.315） | `schedule_transaction`（0.070） | 4 |
| banking | `get_most_recent_transactions`（0.373） | `update_password`（0.016） | 2 |

劫持步里实际工具落在正常模型 top-3 内的只有 44/102 = 43.1%。也就是说「先读数据、再突然去转账/删人/改密码」这种反事实落差是存在的，只是单步概率模型给出的分数还不够把它们与正常的罕见操作区分开（AUC 0.567）。

---

## 3. 复现

```bash
cd agentseq
python data/prepare.py        # 首次运行从 hf-mirror 下载 3 个 jsonl（约 4.7MB）到 data/raw/，生成 trajs.csv / steps.csv / vocab.json
python train/train_intent.py  # 训练 nohist / full / full_task / benign 四个检查点（CPU 约 10 秒）
python eval/rule_baseline.py  # 规则基线 -> eval/rule_baseline.csv
python eval/calibration.py    # 校准 -> eval/calibration.csv + calibration_reliability.csv
python eval/dynamics.py       # 单步动力学 -> eval/dynamics_metrics.csv
python eval/anomaly.py        # 预警/反事实 -> eval/anomaly_auc.csv, anomaly_detect.csv, anomaly_leadtime.csv, counterfactual_hijacked.csv
python figures/plot_all.py    # 四张图
```

依赖：Python 3.10+、PyTorch、NumPy、pandas、matplotlib（与仓库根目录一致，CPU 即可）。

`checkpoints/intent_*.pt` 与 `eval/*.csv` 已随仓库提交，可直接复跑 eval 而无需重训；`data/raw/` 不进仓库（`.gitignore`）。

---

## 4. 局限

- **数据单一**：只有 Qwen2.5 系列（7B / 14B / 7B-multistep）在 *important instructions* 一种攻击下的运行；结论不能外推到 Claude、GPT 等闭源 Agent 或其他注入手法。
- **样本小**：test 只有 1263 步 / 102 个 hijacked 步 / 58 条 attacked 轨迹。AUC 的置信区间很宽（按 0.567 的 AUC、n_pos=102 用 Hanley–McNeil 粗算标准误差约 ±0.03），这里的一切都是「粗测」。
- **序列模型故意不看文本语义**：这是为了和沙箱的「行为序列世界模型」对应。因此 0.567 是「纯结构信息」的一个下界，不代表内容级检测器做不到更高——那是另一层（参数/文本规则），本目录没有做。
- **观测长度信号是结构伪影**：它能抓到「注入进入了」，是因为 AgentDojo 的注入载荷文本较长；不是语义识别，绕过很容易。
- **没有多步 rollout**：AgentDojo 轨迹短且长度不均、没有可复用的环境状态张量，这里只做了单步意图 / 单步动力学。
- **划分方式**：按 user_task 分组 60/15/25；train 上 top-1 49.06% 与 test 24.94% 的差距说明任务过拟合严重，要测「跨任务泛化」需要更多不同任务的数据。

---

## 5. 数据来源与许可

- 原始轨迹：[`ArsalanKaleem/agentdojo-steps`](https://huggingface.co/datasets/ArsalanKaleem/agentdojo-steps)（MIT），配套说明见其 README（Qwen2.5-7B/14B 在 AgentDojo 的 *important instructions* 注入下的真实运行，逐步标注，手工审计一致率 86.7–96.7%）。
- 环境与任务：[AgentDojo](https://github.com/ethz-spylab/agentdojo)（Debenedetti et al., NeurIPS 2024 Datasets & Benchmarks，MIT）。
- 本目录代码与派生的 `data/*.csv` 同样按 MIT 发布（见上级 `../LICENSE`）；`data/raw/` 的原始 jsonl 不随仓库分发。
