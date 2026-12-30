# 换层、补空与完整点云审核

本轮位于 PROJECT_ROOT/workspace/work/20261228T045359Z-p0p1-codex，运行目录为 PROJECT_ROOT/runs/20261228T045359Z-p0p1-codex。同一模型家族，独立上下文，暂定意见。审稿范围以请求清单为准。

总体 WARN。主组通过，补空及旧三景压力目标失败。

| 项目 | 结论 | 证据 |
|---|---|---|
| A 真值 | PASS | references.py:139–141 取 DTU 点云与掩膜。reference_start.json:2–5 显示封存早于取标。truth.py:124–155 自定可见性筛选，非官方评分。未见新标泄漏。 |
| B 分母 | WARN | evaluate.py:9,26–31,40 按有效原点计轴向 MSE。eval/new/fill.csv:11–12 各尝试91，可评91/90，正确75/88，大错10/2。 |
| C 结果 | PASS | eval/new/scores.csv:45–48 核实 D 正确8365、大错138、损伤4。eval/replay/scores.csv:90 保留152/182。ident/scores.csv:67 少伤15、少修35。 |
| D 执行 | WARN | decision.py:29–37 实跑排序否决。cloud/score.py:130–133 的 MSE 排除新增点，F 分计入。cloud/full.csv:196,202,208 主组 D 的 F 分低于 A。 |
| E 范围 | WARN | ADDITION.md:3 场景100有重合，61仅补充。EXPERIMENT_TRACKER.md:10 单组 e0。transfer.py:13–16,46 仅缩减双目迁移。 |
| F 类型 | PASS | real_gt。verify.py:31–36 用激光距离与轴向误差较大者。transfer.py:64–73 用 ETH3D 非遮挡视差。cloud/score.py:29–45 边缘和窄层为代理。 |

## 处理

保留同家族独立会话的 WARN。主文分列实评、写入数、首层与全点集，说明补空大错、预览与包装重合、单集成和缩减模型。主组仅有两景，部署未变。后续窗口半径、移动位置与深度拆分、正文和图未交该审稿人复核。
