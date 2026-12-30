# 几何对照实验审计

**WARN · 同系列独立会话复核 · provisional**  2026-12-29T03:54:03.849076+00:00

支持六景开发回放的计数与限定模型下的可分结论。暂不支持跨景泛化或替换部署。

主机 原实验机，工作目录 PROJECT_ROOT/workspace/work/20261229T034532Z-geometry-contrast-codex。文中 R 指 PROJECT_ROOT/runs/20261229T034532Z-geometry-contrast-codex。

## A. 参照与信息隔离 · PASS

grade.py:4–18,36–45 核对两层收据、逐景数组和坐标。上游 ../20261228T061750Z-final-p0-codex/fresh/reference_recount.py:114–173 用 DTU 的 stl*_total.ply、ObsMask*_10.mat 和标定生成可见首层的核验值。六份点云、六份掩模及六份真值数组均逐一核对 SHA。直接用数组中可见点坐标和轴深逐项重算所有有效正深度，和 ../20261228T042033Z-owner-codex/geometry_metric.py:10–31 的误差相差小于 10⁻⁹ mm。项目自定指标，未重做原始点云聚类。初选见 ../20261229T025157Z-geometry-limits-codex/views/predict.py:15–17,72–99，选机与选窗见 ../20261229T031742Z-geometry-camera-codex/design.py:67–103、../20261229T032826Z-geometry-evidence-codex/slope.py:2–47。measure.py:27–33,48–71 和 capture.py:36–52 先后封存。R/picks.json:2 早于 R/grade.log:1，R/ranking.json:2 早于 R/diag.log:1。未发现真值进入动作选择。lib.py:10–26 许可当前目录，审计钩子本身不能证明历史盲态。

## B. 分母和量纲 · PASS

grade.py:25–35,46–62,72–81 按原有可评深度汇总，≤1 mm 正确、>5 mm 大错。16,439 = 3,130 无效 + 6,568 可评空位 + 6,741 可评已有深度。capture.py:5–20 的相关归一化属于输入特征。2M/D² 带方向，只作相对于理想差异的描述，不能解读成成功率。direction.csv:3,13 中主读出方向命中 92/142 和 1,761/2,163，置乱 67/142 和 994/2,163。model.csv:2,8,14,20 的 n 按机位与锚窗累积，num 才是涉及请求数。check_fit.py:8–15 与 sensitivity.py:5–13 两类各要求一方误差≤1，真值无效时两方均为无穷大，已排除。

## C. 文件与数字 · PASS

逐一只读重放 replay.sh:4–7 十个模块并通过。actions.csv:122–123,127 的直修/重伤/新大错为 M 5/20/57、相关差 38/1/7、原排序 37/3/11。相关差相对原排序多修 26 又漏 25。extra_actions.csv:44–45,50 常规项 38/4/12、交叉项 11/17/39。mechanism.csv:3,9 与方向表相关差一致。model.csv:8,20 与 sensitivity.csv:5–6,17–18 的可分窗口中两者都不合者为 219/320、3,760/5,597。支线已核验 SHA，theory/results.txt:1–10、theory/extra.txt:1–3 与合成报告一致。robust/table.csv:344–345 同量 227 次，直修 36 对 39、重伤均 6，均余 2,052 大错。R/replay.log:172–179 记录完成。登记由主执行者另查。

## D. 执行链 · PASS

capture.py:45–52 调用评分和选点，grade.py:63–88 输出逐点、方向及动作。extra.py:16–38、rank.py:7–18、diagnose.py:8–33 串联拆分及 32 次置乱。fit.py:15–25 调用 theory/test.py:22–34。independent.py:23–71 用逆单应和区间法复算，独立线性规划只抽查每景 8 窗。R/independent2.log:1–18 最大相关差数值偏差约 8.49×10⁻⁶，可用请求方向与前列集合不变。辅助函数 lib.py:37–48 未用于主结果。robust/score.py:10–28 评分，theory/test.py:40–62 枚举。

## E. 适用范围 · WARN

PLAN.md:2–5、EXTRA.md:1–2、FIT.md:1–2。六个已见 DTU 开发景，一套固定输入和确定性排序。主读出在有两类样本的五景中四景两类均过半，73 无可直修样本，127 仅两例（direction.csv:92,182）。180 次尝试下，相关差和原排序可评改写 137 对 145，几何 MSE 为 2422.4818 对 2406.6732 mm²。方向与动作终点不同。拆分与模型检验均为追加，置乱和模拟像移不构成独立场景。robust/RESULT.md:7–9 已披露估计位移尺度另用邻机。

## F. 评价类型 · PASS

实拍采用 real_gt，项目自定可见层规则。robust/predict.py:20–40 是同一数据上的模拟扰动，仍以实拍参照评分。theory/test.py:9–19,55–62 为 simulation_only，96 道合成题的保证以 theory/RESULT.md:7–11 的模型为条件。

## 结论与后续

- 主读出有方向信息，但直接排序效果差。
- 相关差在该批定额下多直修 1、少重伤 2，同时均方误差上升。
- 合成可分性受增益区间限制，实拍稳定支持仍能改错。

后续用未参与选法的场景冻结再测，保留等尝试数、可评分母、重伤与均方误差。模型检验明确按窗计数。
