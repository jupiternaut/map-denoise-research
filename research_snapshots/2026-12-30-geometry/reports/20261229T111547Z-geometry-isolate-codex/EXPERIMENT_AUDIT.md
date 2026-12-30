# 像素隔离与选机审计

**WARN · same-family · provisional**  2026-12-29T11:23:27.267174+00:00
原实验机 · Codex team/isolate_audit
工作目录 PROJECT_ROOT/workspace/work/20261229T111547Z-geometry-isolate-codex
输出目录 PROJECT_ROOT/runs/20261229T111547Z-geometry-isolate-codex

七景开发回放及条件模拟数值可复现，证据不足以支持部署或新增真实修复。 主报告、登记和索引不在范围内。审计时 check.py 提示本轮尚待登记。采用 pathnet-v5 单核 Python -B，命令与脚本见 .aris/traces/experiment-audit/2026-12-29_run01。

## A 参照来源 · PASS

score.py:23–38 核验预测清单与坐标后读既有全域激光标签。上游 geometry-range/laser.py:18–50 从点云、掩膜和相机构造项目参照。七份标签哈希符合其 laser.json。geometry-conflict/setup_conflict.py:8–18、photo/photo.py:17–25 按参照选择冲突与合格组。real.py:6–17 的 h 与 SGBM 原生配对只依赖既有预测。

## B 分母与误差 · PASS

real.py:18–35 的能量归一化用于照片打分。score.py:11–21 以共同有效位置算误差，未按输出峰值调分。correct、gross 记录初始 C，best 为逐点真值择优。verify.py 独立按轴向和最近可见点距离之大者复核全部 2,617 对。

## C 结果复算 · PASS

本轮 3 份封存共 18 个条目通过。27 张 CSV 全部解析。用内存比较替换文件写入，22 张正式表逐字节相同。旧 tolerance 两表与旧 phase、counts、plan 三表仅留档。summary.csv:18–49 的 gate 在 h 的 439 处可评中直修 17、损伤 35、新增大错 49，在 SGBM 的 938 处为 9、48、67，均未满足保护条件。control_summary.csv:2–7 另按位移大于 6 mm 筛选。见复算轨迹 recompute.log 和 verify.log。

## D 执行路径 · PASS

real.py:76–88、mirror.py:43–62、control.py:30–50、bridge_eval.py:15–33、design/phase.py:90–127、tolerance.py:81–98、resilient.py:52–66、measure/strip.py:63–105、measure/subset.py:35–53 均实际复算。未发现闲置的计分路径。

## E 适用范围 · WARN

TASK.md:14、PLAN.md:3。已见七景，每种配置一次确定性回放，73 无 h 配对。两个原生对照不能合并。设计表 2,832 行仅 1,904 个不同位置。冲突组上选择机位偏移，未独立验证。design/NOTE.md:20–32 的连续上限仅适用于规定单像素判据。未测真实硬件或独立首面。

## F 评价类型 · PASS

real_gt 为实拍与项目激光参照，非官方整图评测。shift 是人工扰动。simulation_only 包括 measure/NOTE.md:7–30、design/NOTE.md:3–18、tolerance.py:29–47、resilient.py:21–51 的合成积分与选机。

## 结论与建议

- measure/subset.csv:7,18 的临界误差为 3.982383 与 4.079331。作者已补正 measure/NOTE.md:30 的粗像素外开孔描述，哈希对应修订稿。
- design/counts2.csv:2 确认 75、121、161、193、636。逐机方案新增 118 处中 55 处间隔至少 1，最小约 0.002579。resilient_summary.csv:5–7 在深度 ±0.25 mm、误差 ±4 时固定对准 17，重新选择 101。上述数值只计模型下可分位置。
- 保留原部署。应独立采集标定开关误差、错位与首面，按未见场景验证。原始标签和照片没有重新采集。
