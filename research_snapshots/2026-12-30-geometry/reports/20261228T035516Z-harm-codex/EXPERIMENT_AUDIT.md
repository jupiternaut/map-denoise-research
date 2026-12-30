# 换层损伤实验审核

本轮位于 PROJECT_ROOT/workspace/work/20261228T035516Z-harm-codex，运行目录为 PROJECT_ROOT/runs/20261228T035516Z-harm-codex。同一模型家族，独立上下文。以下保留原始意见。

**总体 PASS，主假设未通过。** 本次为同系列模型独立只读复核，结论暂定。已核对 `原实验机`、指定工作目录及原有 `runs` 链接，未改文件、重跑预测或访问外网。下文 `X`、`A`、`S`、`M` 分别指指定源码目录、运行目录、上游 switch 目录和 risk 的 `metric.py`。

| 检查 | 结论 | 证据与判读 |
|---|---|---|
| A 真值来源 | PASS | `X/labels/references.py:126–135,175–193`、`A/exam/reference_manifest.json:3–66` 记录 DTU 三份 STL 点云和三份 ObsMask，已核对六个文件哈希。`X/labels/truth.py:98–158` 从可见前层生成射线参照，单光与多光深度只附加支持度，不决定有效性。`A/pred/seal.json:2–7`、`A/exam/reference_start.json:2–9`、`A/truth/exam.json:3–8` 显示先封存预测，再接入参照。`X/fit_harm.py:7–20`、`A/fit/fit.json:77–114` 训练仅用旧八景，未发现新景标签泄漏。 |
| B 归一化 | PASS | `M:4–31` 判定用轴向误差与最近可见点三维距离的最大值。`X/score.py:6–28,53–67` 统一按真值有效且原深度为正筛选，直接计数，MAE/RMSE 仅为轴向误差并按有效点合并。`A/result/scores.csv:26–33` 统一分母 9,861，含 187 个越界正值。`X/diagnose.py:35–43` 仅在等预算随机期望中使用旧门接受数，无用自身预测最大值等归一化主分数。 |
| C 结果与记录 | PASS | 已核对 430 个不同路径的清单哈希、重训 4 文件、重放 24 数组包和复评 3 CSV。独立从封存数组复算主测和历史回放，每批 288 行主表、288 行配对、180 行同数排序、72 个判据一致，另核对 90 行可分性及 504 行预算诊断。`X/refine-logs/EXPERIMENT_TRACKER.md:7–16`、`A/verify/audit.json:54–58,202–225`、`A/verify/paired.json:2–11`、`A/result/scores.csv:26–33`、`A/result/paired.csv:26–33` 与记录一致。 |
| D 代码执行 | PASS | `X/score.py:49–88` 实际调用误差、计数、配对、汇总和同数排序，`X/independent.py:313–380,384–415` 另行复核。`X/diagnose.py:22–43,52–62` 产出诊断。`A/diagnostics/separation.csv:17–31` 回放景 54 无损伤，损伤 AUC 留空符合代码；修复 AUC 为 1 时仅有 1 个修复正例。主方案补选分支因所选参数关闭，不能声称补选有效。 |
| E 范围 | PASS | `A/exam/selection.json:149–164`、`X/acquisition/README.md:3,11,33` 明示三景均预览过且定向选取，85 曾因亮度筛选被拒。`A/design.json:43–73`、`S/measures.py:28–45`、`X/fit_harm.py:26–28` 为 7 方案加原状、3 种处理、9 个上游种子分成 3 组，损伤模型固定种子 17。三组共享射线，重复训练只证明复现性。旧 52/54/101 仅回放。现有记录未夸大为独立重复、随机盲测或跨数据集结果。 |
| F 评估类型 | PASS | `real_gt`。`X/labels/truth.py:44–51,98–150`、`M:4–31`、`X/score.py:6–17` 表明使用真实 DTU 参考数据和项目自定义的单视角射线指标，未使用官方完整点云评测。`X/diagnose.py:25–34` 的可避免损伤上界使用测试标签，只能解释为事后诊断。 |

**影响结论的限定**

- `A/design.json:73–80`、`X/harm.py:8–11`、`X/independent.py:173–181` 显示 `minheal=2` 高于修复概率上限 1，故 `protect` 实为旧门加 `risk≤0.45`。`A/fit/oof.csv:2,1752` 显示开发集也仅少接受两次。
- 主测保留 182/182 个原修复，损伤 76→76，新增大错 84→82，少两例均在 49，50、85 无变化。`A/result/paired.csv:3,7,11,15,19,23,27,31`、`A/result/verified.json:35–40`。`veto` 少损伤 14 但失去原修复 9 个，`balance` 少损伤 38 但失去 14 个，均不满足主判据。
- `A/verify/paired.json:6–11` 显示仅 e1 通过，且 e1 的三种处理都通过。建议将记录第 14 行写明为「只换层的三组中仅 e1 通过；其余两类处理也仅 e1 通过」。此结果无法替代预定 e0。

## 处理

主报告写明 e1 在三个处理方式下均过，e0 和 e2 均未过。主方案补选关闭。上述审查范围以请求清单为准，事后的反例和单调下界在 诊断说明 单列。第二位复核者从事件表独立枚举可放弃修复的集合，主结果一致。可用 verify_bound.py 复算。
