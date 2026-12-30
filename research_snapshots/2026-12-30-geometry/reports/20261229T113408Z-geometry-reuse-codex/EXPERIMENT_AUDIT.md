# 几何复用实验审计 · WARN

2026-12-29T11:41:16.708124+00:00 · 原实验机 · Codex team/audit_reuse · same-family · provisional

PROJECT_ROOT/workspace/work/20261229T113408Z-geometry-reuse-codex
PROJECT_ROOT/runs/20261229T113408Z-geometry-reuse-codex

已见样本可复现，按景加权改变结论方向。保留开发诊断限定，不据此更改部署。

## A 参照 · PASS

geometry-range/laser.py:18–50 从点云、观测掩膜及相机建立项目参照。assessment.py:4–16、view/evaluate.py:3–15、choice/evaluate.py:5–21 对齐坐标及深度，七份激光标签与原清单一致。channels.py:30 调用 geometry-isolate/real.py:6–17，加载旧参照派生对照后丢弃 shift。原生对仅凭正深度和差值产生，未发现用激光投票。geometry-backray/bridge.py:14–15 的扫描名单也来自旧表。

## B 分母 · PASS

owner/geometry_metric.py:10–31 取轴深与局部三维距离较大者。channels.py:68–77 和 choice/select_depth.py:29–38 的归一化只用于照片匹配。assessment.py:23–31 按可评点算 MSE，correct、gross 是初始 C，view/evaluate.py:21–34 同名列为选择后。未知和弃权分开核算。上版 view/evaluate-v0.py:31–32 的无限误差误计已修正。

## C 复算 · PASS

9 份清单 81 项通过。20 张 CSV 在内存中逐字节复现，七景人工候选数组逐项复现，独立重算 1689 对双端误差及 h 同投次数。见 recompute.log:1–60、strata.log:1。contrast.csv:8–9,16–17 主侧为 21/38 与 46/85，侧侧为 24/38 与 54/85。choice/summary.csv:65 双换误选 4022/33636，重排期望 2745.794。choice/winners.csv:65 多胜者中最强 2351/4631，均匀抽取期望 2142.651。view/summary.csv:2,8–9 联合 h 直修 24、损伤 56、新增大错 81，MSE 5752.64 高于保留 C 的 3768.36。审计时 check.py 仅报本轮待登记，主报告与登记不在范围内。

## D 调用 · PASS

assessment.py:38–42、crosscheck.py:19–38、contrast.py:6–21、stratify.py:5–16、view/paired.py:8–26、choice/winners.py:21–44 均实际产表。未见未调用的指标函数。

## E 范围 · WARN

TASK.md:14、PLAN.md:3、choice/NOTE.md:9–15、view/NOTE.md:7–9 仅覆盖七景已见开发回放，额外九机只覆盖 49、85、101。每配置一次确定性计算，四轮共享位置。strata.csv:12–16,27–31 主侧与侧侧的两组同投差值在按景等权后都反号，49 的 h 正例仅 3 处。不能推断跨景稳定性、独立测量或可部署修复。

## F 分类 · PASS

原生对和选机为 real_gt，使用项目自定义激光评价。choice/select_depth.py:9–17、choice/evaluate.py:16–22 与 assessment.py:33–37 的人工偏移和镜像属于 synthetic_proxy，位置资格来自真实激光，不能代替真实生成机制。

## 结论边界与建议

支持人工搜索的条件偏差和原生分歧处损伤计数。建议同时报逐景、汇总和等景权结果。独立确认需另取未见数据。复核在工作目录用 PROJECT_ROOT/envs/pathnet-v5/bin/python -B 单核执行 .aris/traces/experiment-audit/2026-12-29_run01/recompute.py 和同目录 check_strata.py。
