# World-Model Observer · 智能体意图预测与反事实世界模型仿真

> 本目录是 [sequence-world-model](../README.zh-CN.md) 仓库的迷宫部分。

观测一个**外部**导航智能体 → 预测它下一步的意图（动作概率分布）→ 用动力学世界模型推演"它照自己意图走会怎样" → 强行替换动作做**反事实**对比两条未来。

**定位护栏（独立性检验）**：本仓库是一个独立研究装置，不依赖、不服务任何上层产品。把任何外部项目删掉，本仓库的问题、数据、模型、指标、演示依然完整成立。模型不为"我"做规划，只为"第三方"回答"它要干什么、干了会怎样"——与 Dreamer 式自主规划、MPC 式自选动作均不同。

---

## 快速开始

环境：Python 3.12 + numpy + torch(CPU) + matplotlib（无需 GPU、无需 gymnasium）。

```bash
# 1. 数据（v2 为主实验；v0/v1 保留为确定性上界对照）
python3 data/rollout.py --split train --episodes 600 --out data/train_v2 --slip-forward 0.10 --slip-turn 0.05
python3 data/rollout.py --split val   --episodes 60  --out data/val_v2   --slip-forward 0.10 --slip-turn 0.05
python3 data/rollout.py --split test  --episodes 80  --out data/test_v2  --slip-forward 0.10 --slip-turn 0.05
# 2. 训练
python3 train/train_intent.py           # 意图模型（full / nohist 两变体）
python3 train/train_dynamics.py         # 动力学世界模型
# 3. 评估（全部 csv 落盘，图由 csv 自动生成）
python3 eval/rule_baseline.py --version v2
python3 eval/calibration.py
python3 eval/counterfactual.py
python3 eval/collision_analysis.py
python3 eval/baselines.py
python3 eval/threshold_sweep.py
# 4. 出图
python3 figures/plot_intent_v2.py  figures/plot_dynamics_v2.py  figures/plot_collision.py  figures/plot_baselines.py
# 5. 现场预测演示
python3 predict_once.py                 # 单点完整链路 + 图
python3 predict_batch.py --n 10         # 批量 N 组 + 十联图 + csv
# 6. 可视化壳
python3 export_demo.py                  # 生成 demo/demo.json 与 demo/世界模型演示.html
```

演示：本目录带一个单文件离线 HTML 演示 `demo/世界模型演示.html`（数据内联，浏览器直接打开），由 `export_demo.py` 生成；早期本地的 Tauri 桌面壳未随仓库发布。

---

## 目录结构

```
envs/maze.py            网格环境（v2 失滑参数，slip=0 与 v0 逐数值一致）
data/rollout.py         四风格策略 rollout 采样
models/intent.py        IntentNet（70 维特征 + 8 步历史窗 + 历史一致率 hstat）
models/dynamics.py      DynamicsNet（65 维 → 位移 / 碰撞概率 / 下一朝向）
train/                  训练脚本
eval/                   指标脚本 + 全部 csv（权威数据源）
figures/                出图脚本 + png（一律由 csv 生成，不手抄数字）
checkpoints/            intent_v{0,1,2}_{full,nohist}.pt / dynamics_v{1,2}.pt
demo/                   demo.json + 单文件 HTML 壳（五视图）
docs/000-问题定义.md     冻结口径
docs/001-技术报告.md     完整技术报告
predict_once.py / predict_batch.py   现场预测演示
```

---

## 核心结果速览（test_v2，11×11 / 障碍 0.20，权威 csv 见 eval/）

**意图预测 top-1（%）**

| 风格 | 本模型 full | 去历史 nohist | 规则基线 |
|---|---|---|---|
| shortest | 97.79 | 90.77 | 98.89 |
| greedy | 83.91 | 81.88 | 51.42 |
| careless | 83.55 | 79.11 | 86.68 |
| explorer | 50.19 | 48.79 | 51.12 |
| ALL | 71.91 | 69.29 | — |

**动力学世界模型**：单步 位置 95.80% / 碰撞 99.74% / 朝向 97.09%；多步平均绝对误差 H2/4/6 = 0.0967 / 0.1888 / 0.2728 格，落格率 91.59 / 82.40 / 73.92%。

**滚动校准**（抑制多步漂移）：平均误差 0.2853 → 0.0950（−66.7%），峰值 0.5123 → 0.1422（−72.2%）。

**碰撞预判四层分解（ALL, H=6, F1）**：L1 单步检测 **0.94** → L2 真动作推演 0.57 → L3 意图 argmax 0.12 → L4 随机蒙特卡洛 **0.31**（th=0.3）。argmax 抹掉导致碰撞的随机性是方法错误而非模型错误；改分布采样后召回 0.08 → 0.43。

**四基线对照（ALL, H=6）**：碰撞 F1 = 0 / 0 / 0 / **0.31**（reactive_rule / intent_only / dreamer_selfplan / full_observer）；6 步落格率 = 0.088 / — / 0.087 / **0.357**。

**反事实链路（n=1200, H=6）**：平均终点偏离 0.5914 格；平均到目标步数差 0.4325。

---

## 借鉴清单（只借鉴思路/布局，不搬代码）

| 来源 | 许可证 | 借鉴内容 | 是否搬代码 |
|---|---|---|---|
| BabyAI / 网格世界范式 | 学术参考 | 离散网格 + 朝向 + 部分可观测的特征化思路 | 否 |
| Dreamer（自主规划） | 学术参考 | 仅作**对照基线**（dreamer_selfplan），凸显观测者范式差异 | 否 |
| agmmnn/tauri-ui、create-tauri-react | MIT | Tauri2+React+shadcn 脚手架思路 | 否（本仓库用静态前端） |
| RapidRAW | AGPL-3.0 | 仅参考"左导航+中央画布+右面板+底条"布局 | **否（AGPL 不兼容）** |
| GitButler | NOASSERTION | 仅参考浅色美学/留白 | 否 |
| Yaak / dbx | MIT / Apache-2.0 | 仅参考双栏信息架构 | 否 |

本仓库所有模型、特征、指标、壳代码均为自研；HTML 壳为 vanilla JS + canvas，无第三方运行时依赖。

---

## 局限（诚实边界）

1. 碰撞预判本质是**概率性**的，上限受被观测者可预测性约束：explorer 近乎随机，单步 top-1 仅 ~50%。
2. 守规矩的智能体（shortest/greedy）几乎不撞墙，碰撞信号只来自 careless/explorer，样本稀疏。
3. 纯 shortest 风格上"假设最优"的 reactive_rule 基线落格率（0.444）反超 full_observer（0.356）——观测者范式在"对方完全理性"时不占优，已如实报告。
4. 小样本现场抽检（n=10）的碰撞判定弱于大样本冻结指标，阈值选择应以大样本扫描为准（默认 th=0.3；召回优先 th=0.2）。
5. 符号网格环境，无视觉输入、无真实机器人动力学；结论不外推到连续控制。

## 版本纪律

v0/v1/v2 数据与产物全部保留、文件名带版本号；所有数字 csv→fig 自动生成；指标表注明所用版本。

## License

MIT。见上级目录 `../LICENSE`。