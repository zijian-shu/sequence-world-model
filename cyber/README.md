# cyber-wm · 网安世界模型（独立研究项目）

> 本目录是 [sequence-world-model](../README.zh-CN.md) 仓库的网络部分。

观测一个**外部**网络攻防智能体的历史动作与部分可观测网络状态，预测其战术级意图分布，
用动力学世界模型推演"它照自己意图走会怎样"，并以反事实替换动作对比不同未来的后果差异。

**定位护栏**：只为第三方回答"它要干什么、干了会怎样"，不做自主规划、不控制被观测者。
**独立性硬护栏**：不依赖、不服务任何上层产品（含 Venus）；与迷宫世界模型（`../maze`）同属本仓库的两个子目录，只共享方法论，代码零依赖。
**安全硬红线**：全合成符号沙箱；动作只到 ATT&CK tactic 级抽象（recon/scan/exploit/lateral/privesc/exfil/wait）；
不生成真实 exploit/payload/工具命令/可操作入侵步骤；不触碰真实网络；仅防御侧研究。

## 目录

```
envs/net.py            符号沙箱（Gym 约定接口；v0 确定性 / v2 随机流 seed+999983）
features.py            尺寸无关观测特征(35维) + 免训练规则基线 + 历史一致率
data/rollout.py        四风格轨迹生成（scripted/greedy/careless/noisy）
models/intent.py       意图网络（full / nohist 消融）
models/dynamics.py     动力学世界模型（特征空间增量 + 检测/成功事件 + 下一战术）
train/                 训练脚本（v0→模型v0，v2→模型v2）
eval/run_eval.py       冻结口径全指标，csv 落盘
figures/plot_all.py    csv→fig，不手抄数字
docs/000-问题定义.md    开工前冻结的 8 条规范
docs/001-技术报告.md    结果与局限（含负结果）
```

## 复跑

```bash
python3 data/rollout.py --split train --episodes 200 --out data/train_v0
python3 data/rollout.py --split train --episodes 200 --out data/train_v2 --v2
# val/test 同理（60 回合）；test 用 N=11 独立种子区间
python3 train/train_intent.py --version 0 && python3 train/train_intent.py --version 2
python3 train/train_dynamics.py --version 0 && python3 train/train_dynamics.py --version 2
python3 eval/run_eval.py && python3 figures/plot_all.py
```

## 关键结果（test_v2，权威见 eval/*.csv）

- 意图 top1：scripted .978 / greedy .817 / careless .765 / noisy .410，ALL .692；top2 ALL .799。
  去历史消融 ALL .586（历史贡献 +10.6pt）。免训练规则基线 ALL .586/.515 → 学习模型 +10.6pt。
- 动力学单步：特征增量 L2 .788、检测 acc .833、成功 acc .998、下一战术 acc .564。
  多步 H2/4/6 漂移 .888/1.142/1.320，落状态率 .886/.812/.780。
- 事件预判四层（同阈 .05）：L1 .693 / L2 .718 / L3 .718 / L4(MC) .491；
  逐层最优阈：L2 .735@.2、L4 .710@.02。**本环境 MC 不优于确定性 max-over-H**（稀有事件被 MC 平均稀释），
  与迷宫结论相反 → "MC 更优"不是普适定律，取决于事件基率与概率尺度。
- 滚动残差校准为**负结果**：mean L2 1.320→1.383、peak 1.845→2.015（残差均值跨步非平稳）。如实保留。
- 反事实（n=241）：终态偏离 .487、目标距离差 .048、检测概率差 .038。
- v0（确定性）被检测事件恒 0 → 四层 F1 全 0，证明 v2 随机性是"事件预判/校准"有对象可证的前提。

## 借鉴清单（只借鉴思路/布局，不搬代码）

| 来源 | 借鉴内容 | 许可证 | 兼容性 |
|---|---|---|---|
| 迷宫世界模型（本作者另一独立仓库） | 观测者范式、四风格难度梯度、四层事件分解、csv→fig 纪律 | 自有 | 方法论共享，代码零依赖 |
| Dreamer / PlaNet 论文 | "世界模型推演未来"思路（本项目改为观测第三方而非自我规划） | 论文思想 | 不适用代码许可 |
| MITRE ATT&CK | tactic 级动作抽象命名 | 公开知识 | 仅抽象层级，不含技术细节 |
| Gymnasium | reset/step 调用约定 | MIT | 仅接口约定，未引入依赖 |

## 版本纪律

v0=确定性沙箱数据与模型，v2=随机性变体；文件名带版本号，全保留。v1 编号在本仓库预留未用。

## License

MIT。见上级目录 `../LICENSE`。