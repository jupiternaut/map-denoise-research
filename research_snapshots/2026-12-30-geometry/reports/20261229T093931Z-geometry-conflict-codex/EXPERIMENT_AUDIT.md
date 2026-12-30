# 几何冲突实验审计

2026-12-29 UTC · 原实验机 · team/conflict_audit · same-family · provisional

**PASS 仅适用于已见冲突上的条件诊断。无证据把任何一层确认为主图真实首面，不能计为新增修复。**

工作目录为 PROJECT_ROOT/workspace/work/20261229T093931Z-geometry-conflict-codex。V 为 PROJECT_ROOT/runs/20261229T093931Z-geometry-conflict-codex。上游简称依次指 geometry-range、final-p0、owner 对应的带日期工作目录，绝对路径及哈希见同名 JSON。

使用 pathnet-v5/bin/python -B、单线程 CPU。轨迹内 replay.py 将写入替换为字节或数组比对，匹配 25 项。checks.py 独立复核联结、计数和证书边界。结果见 replay.log 和 checks.log。

## A 参考来源 · PASS

setup_conflict.py:8–11 固定已封存 C 与全域激光。上游 geometry-range/laser.py:18–50 从实测 PLY、标定和 ObsMask 生成工程参照。final-p0/fresh/reference_recount.py:70–86 先选首个满足样本数和中心距的簇，再查掩膜。无模型自产真值。五份清单共 383 项逐一校验，含重复项。

## B 计分 · PASS

owner/geometry_metric.py:13–31 取光轴误差和到可见簇最近三维距离的较大值，单位 mm。pose/report.py:5–16 单列失评。photo/photo.py:44–50、photo/mutual.py:21–29、lights.py:18–32 的标准化只构造匹配特征。joint.py:24–46 用固定阈值统计票数。

## C 数字和证书 · PASS

V/joint_summary.csv:2 近独有 630、远独有 11、两层 243、均无 92。V/laser/summary.csv:2–5 中心近带 108，近配对 554，环带通过 24 对 302。photo/NOTE.md:16–23 主图三机近远 111/0，源机四元组近中远 118/4/131，主图近与源机远交集 15。V/rule_summary.csv:2–7 放宽到单点 1.5 px 后为 15/48/843/70，已按明细核 96 行。

pose/diagnose.py:13–28,56–85 的 3.5 px 查询覆盖 √2+2。分块扩大候选集保留原簇的深度连通性，所需中位样本在掩膜内，放宽判据仅可给出上界。七景数组复算一致，另验所有成功网格点均为每个相邻块收录。V/pose/summary.csv:30–33 每轴 ±1 px 时逐点 ≤5 mm 为 85–93，单一共享偏移为 46–52。pose/rigid.py:24–43 固定 C、掩膜和内参，已验无斜切。三角不等式给出的移动上界有效，1 mm、0.05°、每轴 1 px 排除 ≤5 mm 共 512。

## D 执行路径 · PASS

laser/trace.py:54,85–96 以 --annulus 调用，pose/report.py:25–39 从逐景矩阵汇总。normals.py:43–51、joint.py:47–65、evidence.py:12–24、lights.py:36–46 均有明细。三路 NOTE 和结果文件可交叉定位。

## E 适用范围 · PASS

TASK.md:14–15、V/joint_summary.csv:3–9 仅 15 个已见扫描中 7 景的 976 条条件射线，33 和 101 占 749 条。pose/diagnose.py:48–51 每景一次固定种子抽样。laser/NOTE.md:24 匹配对照有放回，554 对仅 149 个不同位置。照片与重建共用机位。

## F 评价类型 · PASS

real_gt 仅指数据集激光上的自定义参照。self_supervised_proxy 包括照片、六光照、深度图支持与环带外推。photo/photo.py:23–28 和 photo/shifted.py:12–21 的假层和平移为 synthetic_proxy。坐标压力测试为实测数据反事实。

## 结论边界与交接

主图近、源机近与源机远同时支持 4 条。101/1675 与 101/2116 的首个近远四机组存在共享相机，不能称为独立验证。额外检查 rule.py:31–63 的明细汇总，另核 censor.py:27–42 的人工删除汇总，9267 条同意近层的对照中删 ±5、±20 mm 分别失评 4790、4930，触发相同冲突条件 1949、1970。两项均仅核汇总，不能据此推断真实缺测率。审计时工作台 check.py 报本轮目录待登记，交接时应复查。未审计后续报告与变更。
