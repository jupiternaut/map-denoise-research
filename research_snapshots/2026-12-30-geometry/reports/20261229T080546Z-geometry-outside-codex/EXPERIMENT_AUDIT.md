# 实验审计报告

**WARN · provisional · same-family**
2026-12-29T08:18:53.887426+00:00 · Codex 独立复核 · 原实验机

实测参照和评分复算通过。最佳六景结果来自事后探索，九景对照未支持同方向增益。宽量程激光复核确认原掩码掩盖了损伤。

工作目录为 `PROJECT_ROOT/workspace/work/20261229T080546Z-geometry-outside-codex`。本轮 CSV、清单位于 `PROJECT_ROOT/runs/20261229T080546Z-geometry-outside-codex`。账本编号相对 `PROJECT_ROOT/workspace/index/geometry-ledger`。上轮指 `20261229T074953Z-geometry-compass-codex`。完整文件路径和哈希见同目录 JSON。

## A–F 检查

### A · 真值来源 · PASS

grade.py:7–10、上轮 score.py:5–12,34–40 校验已有 truth 包。final-p0 的 fresh/reference_recount.py:70–96,113–172 由激光 PLY、观测掩膜、相机及首层聚类生成或核对参照。15 景 PLY、掩膜和标签哈希均通过。origin/origin.py:71–87、choice/evidence.py:18–59、choice/select_depth.py:19–40、other/alt.py:38–107、split.py:26–53 使用预测、影像、相机和源深度，未见把标签作为预测输入。网格可达性限制了可评范围。

### B · 分母与阈值 · PASS

owner 的 geometry_metric.py:4–31 取轴向误差和可见层最近三维距离较大者，单位 mm。grade.py:19–38、all_score.py:26–40、order_score.py:9–20 固定参照有效且 C 正深度，在同一掩码上计算总平方误差除以点数。totals.csv:2,25 给出六景 11078、九景 25476，空位 2231、4987，无参照 3130、11400。正确 ≤1，大错 >5。新动作的未知数单列。保护和 MSE 条件见上轮 score.py:41–72，账本用六位小数，本轮关键结论不受舍入影响。

### C · 文件与复算 · PASS

核对九份预测清单及三分支 SHA256SUMS。按只读方式重放评分并逐字节比较 17 份运行 CSV 和两笔账本各三份评分 CSV，含 aperture、attribution、paired、order。账本 000002/event.json:2–5、000003/event.json:2–10 的来源与六景封存预测逐文件一致，哈希链和进度页重建通过。未见独立 DONE 跟踪表，完成依据是落盘结果及账本。未重建上游模型或全部原始深度图。

### D · 评分调用 · PASS

grade.py:11–40 调用上轮 score.py:73–106。ext_score.py:7–24、gate_score.py:7–24、all_score.py:18–43、decomposition.py:8–21、order_score.py:8–22、compare.py:7–28 均落表。aperture.py:6–44 只对原场改写中可评的 73 点做 9 种扰动。aperture.csv:254–262 的 89/2109 在 −0.5 像素对角平移时超过 1 mm，不能外推到所有估深器。

### E · 范围与确认程度 · WARN

TASK.md:3–5 已声明六景与九景均已见。frozen.json:2 在 score_start:1 前，原始 22/20 臂只支持本轮冻结的开发对照。all_metrics.csv:302–323 未见通过全部门槛的原始六景臂。extension.md:1–2、extension.json:2、gates.json:2、merge.json:2 和 order.json:2 均属看过本轮结果后的探索。两组分别提交 50/48 臂及 5 个顺序对照，含重复输出。每配置每景一次确定性结果，复算和相机分半不能增加独立样本。零损伤限于可评点。

### F · 评估类型 · PASS

real_gt。自定义固定射线任务采用实测几何参照，非官方全模型重建指标。origin/describe.py:4–17 的相机支持与留一吻合属 self_supervised_proxy。上轮 score.py:15–40 和 grade.py:22–30 的历史最优、19 槽最优均为用真值回看的诊断。

## 结论边界

**C1 · supported**　在原始可评掩码下，六景 order_closest 保住 8111 个原正确、180 个既有修复及其中 119 个直修，解除 12 个大错，直修 6 个，正确净增 7，MSE 从 233.787257 降至 118.049672 mm²。70 次改写仅 35 次可评，6 个直修均来自 89。见 000003/summary.csv:6,66、order.csv:25,35。

**C2 · needs_qualifier**　独立重建 15 景 U 排序与交集替换并逐点核算 81 个可评动作。六景相对 mix_u30 多 2 个直修，89/1443 和 89/2312 的 19 槽最佳误差分别为 1.484 和 5.746 mm。与 order_field 共享 4 个直修，未恢复它修好的 89/2109。见 paired.csv:15,34–35、order.py:8–15、merge.py:9–27。历史库未直修与 19 槽无解是不同口径。

**C3 · unsupported**　不支持最近源样本普遍胜出或部署安全。九景 order_closest 120 次动作为 46 可评和 74 未知，直修 15 个全在 85，比 mix_u30 的 16 个多得 1 个、丢 2 个。九景优先保留场提议的 mix_30 只有 11 个直修。见 order.csv:50,85、all_metrics.csv:828–829、attribution.csv:50–52。

**C4 · supported**　宽量程复核已发现损伤。expand_ref.py:5–8,13–18,29–45 只复查选定方法改动中因原量程不可达而排除的位置，重投影激光，复验首层、稳定性与原网格不可达，再放宽 0.05 mm 网格的上下界。独立汇总并逐字节复现 extended_reference.csv:2–529，528 条方法记录涉及六景 26、九景 57 个不同坐标。order_closest 六景 35 个未知改写中 22 个可再评，损失 10 个原正确，新增 7 个大错。九景 74 个未知中 43 个可再评，损失 24 个原正确，新增 25 个大错。两组均无额外直修。九景 gate_field 新可评的 15 个动作全部由正确变成大错，例见第 165、170、174 行。损失与新大错可重叠。该子集不提供完整宽量程 MSE。

## 后续核验

报告时分开两组、未知动作、有效改写及场景集中度。上轮 ledger.py:61–100 逐项记历史最高，直修与补空不可相加。

gate.py:8–13、final-p0/infer.py:17–24,44–58 显示外包络前侧筛选在本批等价于原场改写且 h>758。该边界与参照可达网格共用量程，六景 38 个可评超界点中仍有 11 个原正确，九景为 150 中 7 个（gates.csv:80,210）。冻结规则后在未见扫描和更宽范围的独立参照上验证。
