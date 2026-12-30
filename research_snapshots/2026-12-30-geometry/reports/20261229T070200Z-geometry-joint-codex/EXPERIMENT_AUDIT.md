# 地图几何联合排序审计 · WARN

2026-12-29T07:09:42.829767+00:00 · 原实验机 · team/joint_check · same-family / provisional

主法未达预定联合条件。C 直修 28，高于 white 26 和 general 22，但 MSE 2252.3087 高于 general 2237.1432，且损伤 1、新增大错 3。 见 TASK.md:5、summary.csv:23,25,29。维持原部署。后续按物体隔离新数据，冻结规则并复验损伤及尾部风险。

工作目录为 PROJECT_ROOT/workspace/work/20261229T070200Z-geometry-joint-codex。Y 为 PROJECT_ROOT/runs/20261229T070200Z-geometry-joint-codex。上游 M、G、T 分别指同级 20261229T061141Z-geometry-metric-codex、20261228T042033Z-owner-codex、20261229T034532Z-geometry-contrast-codex。限定写入两份审计文件，复核记录和输入摘要内嵌 JSON。

## A　真值与泄漏 · PASS

C 参照由激光点云和 ObsMask 形成，固定中心网格不依赖预测深度。模型只用旧批标签。预测封存 07:06:13 UTC，参照启动 07:06:33，首条下载完成 07:06:38。封存摘要吻合，所查流程未见 C 标签参与动作选择。时间记录不能排除流程外访问。

依据　download.py:47–53，joint.py:13–28,56–83，M/study.py:43–54，M/labels.py:34–89,92–103，Y/pred.json:9877，Y/reference_start.json:2–3，Y/gt.log:1–12

## B　计分与分母 · PASS

以轴向误差与首层最近点三维距离的较大者计分。平方和除以全部可评原位数，训练中的步长归一化未用于评价。C 的 10800 请求分为无参照 5379、可评空位 1082、可评原位 4339。全空位 4914 与无参照有交集。机会数未限定至少四视图。

依据　G/geometry_metric.py:10–31，T/grade.py:25–35，decision/kernel.py:25–35，results.csv:369，post.py:6–11

## C　复算 · PASS

独立从 C 四份 truth 与 metric 重建两候选误差，核对 80 行平方和、正确和大错，重排 18 种优先级各四景。16 景共 1163 个动作并集位置与封存一致。按点核对 320 行动作计数与平方和差、60 行批汇总、40 行总表、192 行配对和 128 行等可评诊断的核心数值。封存清单范围内 39 项摘要相符。旧批只核增量，未从原始点云复原。未审主报告、分支独有表、外部登记或原始下载字节。

依据　grading.py:10–39，results.csv:2–381，summary.csv:2–41，pairs.py:5–14，match.py:6–22，Y/replay.log:86–87

## D　指标路径 · PASS

主流程逐方法调用 tally、stats 和误差函数。独立序列化预测实现替代分支 score，删项与打乱对照均有结果。回放日志有 VERIFIED。诊断与汇总须另核 post.py、pairs.py、match.py。

依据　joint.py:29–37,66–78，grading.py:13–39，replay.sh:13–20，summary.csv:29–39

## E　范围和消融 · WARN

A/B 为 12 个开发扫描。C 仅 4 个按预览筛选的同源扫描，每景每种主动方法尝试 30 次，主法可评 27、23、26、16 次。单次置乱种子 702，不能推断显著性。expanded 直修 30，损伤 2，新增大错 5。stereo 直修 28，损伤 1，新增大错 3。等可评截断用到参照，只能事后诊断。

依据　select.py:8–28，Y/selection.log:1–6,22，joint.py:68–72，results.csv:289,309,329,349，summary.csv:37–39，match.py:11–21

## F　评价类别 · PASS

real_gt。以实测参照构建的自定义首层评分，不能等同官方全图成绩。旧批按真值挑错的界只用于解释。

依据　M/labels.py:60–89，G/geometry_metric.py:4–31，ambiguity/RESULT.md:23–33
