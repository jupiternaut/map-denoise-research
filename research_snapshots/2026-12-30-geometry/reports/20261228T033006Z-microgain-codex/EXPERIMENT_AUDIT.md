# 微调实验完整性核验

同模型家族、独立上下文审阅。X 指本目录，A 为 PROJECT_ROOT/runs/20261228T033006Z-microgain-codex。原答如下。后续微调可达性和随机分布探索另列，未包括在初审清单。

**总体 PASS，实验验收未通过。** 同模型家族只读审计，`review_independence: same-family`，`acceptance_status: provisional`。下文 X、A 沿用任务定义。

- **A PASS**　六份 DTU 实测点云及 ObsMask 的 SHA-256、CRC、大小和封存时序均通过。预测结束 03:45:10，03:45:41 接入参照，未见新标签参与决策。首簇、可评性由实测数据和预设几何规则决定，图像深度投票只作附加统计。使用项目 `common` 射线指标，无 Plane，不能作为 DTU 官方全云成绩。`A/exam/reference_manifest.json:2–67`、`A/exam/reference_start.json:2–9`、`X/labels/truth.py:98–159`、`X/learn_gain.py:10–30`。
- **B PASS**　13,237 条请求中 5,155 条无有效参照，8,082 条有效，其中 3,499 条原为空，4,583 条已有深度进入共同分母，含 38 条超范围不修改点。无自身分数归一化。同预算匹配的是动作数，880 个动作中各法可评数为 627–702，选择性微调为 682。`X/score.py:6–36,65–81,95–101`、`A/result/scores.csv:62–65`、`A/result/matched.csv:107–113`。
- **C PASS**　我从封存深度及首簇独立复算了主表 96 行各 20 个指标，并核对 432 行旧景留组统计。`confirm.py` 和 `labels/truth.py verify` 均通过。主集成三臂正确数 3273／3285／3283，大错 524／525／525，损伤 21／53／27，符合已完成记录。`X/refine-logs/EXPERIMENT_TRACKER.md:3–8`、`A/fit/fit.json:79–119`、`A/result/scores.csv:62–65`、`A/result/verified.json:4–46`。审计时工作台 `check.py` 唯一差异为本轮运行尚未登记，登记后应复查。
- **D PASS**　评分、转移、同数对照、分层及敏感性均有执行路径和落盘结果。复核记录分别覆盖 96／168／72／48 行。`X/score.py:71–110`、`X/independent.py:378–416`、`A/verify/audit.json:2,43–47,156–164`。`X/labels/truth.py:178` 的 `checked=0` 是常量，不能用作核验次数。
- **E PASS，限三景**　八景分七组开发，旧换层器已见其中四景。39 个候选筛出 52、54、101，三组各三个上游种子，共用同一个固定种子训练的收益预测器。101 与旧 102 共用部分背景。剔除 101 后主集成选择性微调比原微调多对 3 个，完整三景少对 2 个，不能声称稳定跨主体优势。`X/refine-logs/EXPERIMENT_PLAN.md:7–15`、`X/learn_gain.py:38`、`A/exam/selection.json:129–180`、`A/verify/audit.json:4–20`、`A/result/sensitivity.csv:27–33`。
- **F PASS，`real_gt`**　新景评分与旧景开发都以 DTU 实测几何为参照。人工参与筛景，评价值来自几何误差。`X/labels/references.py:126–135`、`X/labels/truth.py:70–111`、`A/result/verified.json:50–55`。

**结论边界**　主口径相对原微调少伤 26 个，同时少修 28 个，大错相同。相对只换层多对 10 个、多 1 个大错。两口径共六次判决均未通过大错约束。三组额外大错均来自 scan101 的同一位置 `(152, 314)`，不能按三个独立事件计。`A/posthoc/gross.csv:4–7`、`A/result/verified.json:4–46`。保留 `identity` 的决定与证据一致。

## 收尾复查

登记后工作台 check.py --replay 通过。labels/truth.py 的 checked 字段未用于复核计数。事后可达性另以连续区间和数值网格检查，未据此修订原判据。
