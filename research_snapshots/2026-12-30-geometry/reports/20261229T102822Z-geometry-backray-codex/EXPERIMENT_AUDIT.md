# 反向射线实验审计

**WARN · 同模型家族独立复核 · provisional**
2026-12-29T10:36:59.502429+00:00，原实验机，team/back_audit。H 为 PROJECT_ROOT/workspace/work/20261229T102822Z-geometry-backray-codex，G 为 PROJECT_ROOT/runs/20261229T102822Z-geometry-backray-codex，下文日志位于 轨迹。审计截至该批脚本与三份 NOTE，后续总报告、索引及部署不在范围内。

## A 参照来源 · PASS

bridge.py:9–15 从旧 C 取近点。上游 geometry-conflict 的 setup_conflict.py:8–18 按激光有效、参考深度超过 758、参考比 C 远逾 5 mm 选冲突，photo/photo.py:17–25 从合格处按深度段抽取对照。独立重建七景冲突名单吻合。shape/extract.py:25–28 校验 PLY 与掩膜，transfer.py:16–21 将样本轴深移至中心线上，得到激光引导假设。融合点无原始测距路径，缺样不能证明无遮挡。shape/NOTE.md:3、light/NOTE.md:7、cone/NOTE.md:3 已说明局限。

## B 分数 · PASS

validate.py:8–10,59–67 与 light/sweep.py:26–34,76–81 用照片标准差算相关，后者扣均值差除以 80。原始计数按位置或路径累加，无预测分布自归一。cone/audit.py:13–31 的全通过来自设定亮度和误差界。

## C 复算 · PASS

replay.log:1,9–26,67–85,102–106,137–138,175–177,194–196,225–226 核验 506 项封存，从七份 NPZ 重算并对 42 个侧盘直接投影抽查。与 primary.log:9–10、repeat.log:22 合计 21 张表逐字节相同。另比对 light 四张重放表、核验 16,262 条射线，未重新提取全云或执行完整实拍扫深。独立组合核算见 independent.py 和 independent.log:1–5。G/summary.csv:2,10,18 与 G/validation.csv:2,10,18 给出冲突、合格、人工前移的源深度双路 3、0、259，严格 0、0、188。冲突中三例在 101，实拍唯一双远在 82/733 且同时双近，内窗双远归零。

## D 调用链 · PASS

validate.py:87–102、transfer.py:49–73、distance.py:9–28、joint.py:7–53、paths.py:5–18 及 primary.py:47–58 均有产物。shape/measure.py:77–88、cone/interval.py:69–73、light/sweep.py:105–123、light/core.py:33–38 可追至逐位置表。light/v1.py 与 joint.v1.txt 为历史版本。

## E 范围 · WARN

TASK.md:14 与 G/summary.csv:2–25 仅支持七个已见扫描的确定性机制回放。976 冲突中 453 来自 101。928 合格点与其前移版本共用样本。G/paths_summary.csv:2–3 中 684 处有无挑战双锚，225 处有两条可检且投影后分离的路径，14 处单路背景通过，双路为零。两种分离分别以实测点和投影点计。primary.py:27–45 的七机无交仍共用主图，错位中心条件基于原投影。repeatlight.py:15–29 沿用初始入选机对，仅重测主图匹配。冲突中心 15 处有 2 处在另六光照全部通过，七机无交起始 2 处均未全部通过，见 repeat.log:10–13。

## F 评估类型 · PASS

shape 与 transfer 属实测参考条件诊断（real_gt 仅指数据源），照片和源深度属 self_supervised_proxy，人工前移为合成干预，cone 为 simulation_only。cone/NOTE.md:7–13 与 replay.log:85 的 229 处仅指 ±1 mm 下的模拟可分条件。

## 结论与建议

可引用各组配对数量及指定模型下反例。不得据此标注真实首面、估算修复收益或授予删除权限。后续需独立测距或可控遮挡实测。
