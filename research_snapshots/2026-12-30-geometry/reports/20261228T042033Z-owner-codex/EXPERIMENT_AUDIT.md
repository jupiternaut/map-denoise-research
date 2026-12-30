# 表面归属预测实验审核

本轮位于 PROJECT_ROOT/workspace/work/20261228T042033Z-owner-codex，运行目录为 PROJECT_ROOT/runs/20261228T042033Z-owner-codex。同一模型家族，独立上下文，暂定意见。审稿范围以请求清单为准。

| 项目 | 判定 | 证据 |
|---|---|---|
| A 真值 | PASS | DTU 实测点云和 ObsMask 推得首层，项目自定义，非官方指标。truth.py:72-110,124-155。开发集定阈值，预测禁读标签，owners.py:47-63,86-104。 |
| B 分母 | PASS | 9861 条有效非空射线，旧门 616 次中 489 次可评。按射线加权，模型分数只筛动作。grade.py:7-22,69-75，scores.csv:402。 |
| C 结果 | PASS | 90 项哈希及 1976 条事件核对通过。修复 182 不变，损伤 76→74，与 EXPERIMENT_TRACKER.md:5、scores.csv:402,417 一致。 |
| D 执行 | PASS | 实评调用几何误差，grade.py:51,74。真值选阈值仅用于事后诊断，order_stat.py:37-42。下界 40→35，summary.csv:112,117。 |
| E 范围 | WARN | 六景均已看，e1/e2 仅上游敏感性，训练种子仅 17。EXPERIMENT_PLAN.md:9，owners.py:45。两例减损之一无留出视角，events.csv:597,1239。 |
| F 类型 | PASS | real_gt。geometry_metric.py:27-31 取轴向误差与三维最近点误差较大值。 |

总体 WARN。主验收失败，74 未低于 40，receipt.json:3-9。融合下界置换尾比 0.637，随机分数下界 32，perm.csv:6-7，不能据此归因于留出机位。

## 处理

正文限定在已见回放，保留 WARN 与主验收失败。事后相机替换、分组与阈值诊断不在该审稿人审核范围。另一次独立检查直接从 NPZ 重算六景 e0 两臂及两组汇总 16 行。
