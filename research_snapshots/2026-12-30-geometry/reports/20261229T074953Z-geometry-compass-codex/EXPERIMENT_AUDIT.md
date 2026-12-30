# 六景开发实验独立审计

**总体 WARN · same-family · provisional**

六景中桥接总补对更多，历史新增更少。两项既有深度修正均损伤旧成果。

2026-12-29T07:58:50.823273+00:00，原实验机，Codex GPT-6。工作目录 `PROJECT_ROOT/workspace/work/20261229T074953Z-geometry-compass-codex`。表格路径相对 `PROJECT_ROOT/runs/20261229T074953Z-geometry-compass-codex`，上游 work 路径相对工作台。仅审六景主路径。

## A. 参照来源 · PASS

旧 DTU 扫描点云与可观测掩码产生首簇参照。33 项预测封存哈希匹配，07:54:37 UTC 封存早于 07:55:36 评分入口记录。三个分支读取观测与旧预测，见 holes/bridge.py:35–97、stereo/predict.py:139–176、field/field.py:103–136。历史正确性只在评分阶段计算。已见开发景不能据此视为盲测。

证据见 lock.py:23–50,65–79，score.py:5–12,34–40,113–115，sealed.json:2，score_start.json:1，work/20261228T061750Z-final-p0-codex/fresh/reference_recount.py:113–169。

## B. 评分分母 · PASS

误差取轴向绝对误差与至可见簇最近三维距离的较大值。正确 ≤1 mm，大错 >5 mm。16,439 个请求中 C 有参照且有深度 11,078 个、有参照空位 2,231 个、无参照 3,130 个。MSE 固定以 11,078 为分母，不评价补空质量。无自归一化。

证据见 score.py:41–71,103，work/20261228T042033Z-owner-codex/geometry_metric.py:10–31，summary.csv:2,6。

## C. 文件与复算 · PASS

由 lock.inputs 恢复旧预测，独立用 NumPy 从封存深度、参考点和射线重算误差，合并 61 路旧预测、TALLY 的 21 列及 paired 的 20 路动作重建历史最小误差，允许重复。82 法 × 6 景的核心指标与 MSE、汇总计数、1,374 次变更的输出和误差均吻合。初版 strict_signal 曾返回计数，现为 0/1，三张旧表除此布尔化外无变化。工作台 check.py 在核查时只报告本轮目录待登记。

证据见 summary.csv:1–83，scenes.csv:1–493，changes.csv:1–1375，score.v1.txt:47，score.py:46–47，v1/summary.csv:75。

## D. 评分调用 · PASS

evaluate 经 material、hist、errors、count、totals、emit 写入逐景、汇总与逐点表。未发现未调用的正式评分函数。

证据见 score.py:15–25,73–115，score.log:8–29。

## E. 适用范围 · WARN

旧六景，每个配置一份输出，无独立重复。never_fill 限于所列历史并集，1,786 个有参照空位未曾达标。桥接新增 6 处中 5 处来自 89，1 处来自 42。简单法新增 18 处中 14 处来自 89。无参照的写入质量未知。

证据见 TASK.md:3–8，score.py:15–25,38–39,62–64，scenes.csv:75,77,157,159,239,241,321,323,403,405,485,487。

## F. 评价类型 · PASS

real_gt，项目自定义的 DTU 可见首簇逐请求评价。仅核对已存参照及其生成逻辑，未重建原始点云，未重新运行预测。

证据见 score.py:34–40，work/20261228T061750Z-final-p0-codex/fresh/reference_recount.py:119–169。

## 结论边界

- **C1 · supported** ho_bridge 与 ho_simple 每景同额，共各 68 次。桥接补对 58、中间 8、大错 0、未知 2，简单法为 52、13、0、3。两法均逐点保留 C 的 8,111 个正确点、180 个解除大错和其中 119 个直修，已有深度 MSE 维持 233.787257 mm²。C 本身相对 h 已损伤 37 个原正确点。见 summary.csv:6,75,77。
- **C2 · unsupported** 桥接在历史未补对位置胜过简单法的说法不成立。两法同写 15 处，同对 14 处，各自独有的补对为 44 和 38。历史新增分别 6 和 18，交集为空。两法的新增并集 24 仅是事后统计。见 changes.csv:2–1375、summary.csv:75–77。
- **C3 · unsupported** 两种改写主臂均未保护旧成果。st_guard 的 30 次尝试中 17 次可评，直修 1、损伤 7、新增大错 9，唯一的直修在历史上已正确过。fd_ring 的 8 次尝试中 6 次可评，直修 0、损伤 3、新增大错 4。分别只保留 171、176 个既有大错解除。见 summary.csv:63,74。
- **C4 · needs_qualifier** 仅六个补空臂通过开发条件，既有深度受程序保护。此条件未要求历史新增，无法证明零风险或支持部署。见 summary.csv:75–80、score.py:46–47。

## 后续核查

核查登记后重新运行工作台校验。另用未参与选择的扫描，冻结等额比较并分开报告补对总数、历史新增及未知数，保留原部署。
