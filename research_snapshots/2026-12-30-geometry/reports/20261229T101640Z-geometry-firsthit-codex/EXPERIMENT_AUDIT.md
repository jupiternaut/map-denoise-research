# 首交辨识实验审计

2026-12-29T10:26:09.856562+00:00 · 原实验机 · team/firsthit_audit · same-family / provisional

**WARN**　21 张结果表原地复算一致。证据支持已见样本诊断和受控反例，实景成因仍待独立验证。

工作目录为 `PROJECT_ROOT/workspace/work/20261229T101640Z-geometry-firsthit-codex`，E 为 `PROJECT_ROOT/runs/20261229T101640Z-geometry-firsthit-codex`。依据 TASK、三篇 NOTE、脚本与结果表，未覆盖后续总报告或交互界面。CPU 单线程通过 `PROJECT_ROOT/envs/pathnet-v5/bin/python -B` 运行轨迹内 replay.py 和 checks.py，环境变量 A 指工作目录。复算将写表函数替换为只读字节比较，未重建上游模型。

## A 参照来源 · PASS

上游 geometry-range 的 laser.py:18–50 取 DTU 融合点云、掩码、标定及网格，以主簇、半径稳定性与可达性生成定制激光参照。geometry-conflict 的 setup_conflict.py:8–18 按有效、C>0、参照>758、差>5 mm 筛选，photo/photo.py:17–28 与 matched_censor.py:5–40 生成评分一致对照和定向删点。已由 15 份原封存预测及激光表逐键重建 976 个目标。该参照不能标注物理首面或冲突成因，未报告官方基准分。

## B 计量与归一化 · PASS

return/winding.py:42–46,69–73 以激光投影点距 d 和闭环尺度 b 构造几何比，tail 依赖均匀采样假设。opening/aperture.py:31–51 使用固定亮差及票数，phantom/probe.py:37–54 使用绝对毫米阈值与配对计数。未见以预测自身极值归一化的成绩。

## C 文件与数字 · PASS

21 个 CSV 全部在原路径逐字节复算一致，含三个分支的对照与核验。见轨迹 replay.log:1–221、checks.log:1–24。E/summary.csv:2–9 中 20 处围合、442 处成对支持、5 处穿过且无单机支持、2 处兼中心偏远。排除 30 处中心偏近且混合的案例后，245 处中心偏近且有成对支持无成对穿过，其中 213 处中心无近层激光样本。E/paired_summary.csv:2–3 的 1949 对检验中，前移 20 mm 后穿过且无单机支持从 0 到 1458，E/sweep_summary.csv:2–15 显示可比较观测数也在变。三篇 NOTE 的逐景表、合成计数与输出一致。审计时工作台 check.py 报新增本运行尚未登记，本次未写索引。

## D 指标调用 · PASS

ray.py:32–40 与 bundle.py:35–40 生成几何量，combine.py:8–24 逐键交叉。return/verify.py:45–60 重算 20 个阳性闭环，opening/verify.py:2–14 重解全部票，phantom/audit.py:26–48 改用线性求解和三组阈值。paired.py:13–28、depth_sweep.py:14–34 与 design.py:12–43 均有落盘结果。phantom/audit.py:35 的 triple 仅为未调用的格式化辅助函数。

## E 主张边界 · WARN

TASK.md:14–15 明确为已见冲突诊断。只有七个扫描出现目标，33 和 101 合计 749/976。928 个评分一致对照与 1949 个删除对照重合 172 个位置。phantom/NOTE.md:9–11 所述配置分离不能消除算法、照片和标定共因。return/winding.py:76–95 单种子 729 配对 200 组，opening/synth.py:9–30 单种子 837 共用 100 对相位。以上均不能外推自然错误率、物理首交、增益或部署安全。

## F 评价类型 · PASS

real_gt 仅对应实测激光参照。实拍亮差、源深度与围合对成因均为 self_supervised_proxy。删点与深度平移为实测条件下的人工干预。合成孔缝、理想复测及 design.py:6–43 为 simulation_only。E/design.csv:11,91,171 的 805/537/72 仅表示九种平移任选其一达到几何窗口，误差只扣上界。E/toggle.csv:3242–4321 的开缝在零位置抖动下按 360 个角度枚举，8、32、64 点检出 120、360、360，亮度界不涵盖定位误差。

## 结论与行动

保留描述性结果，分开报告复用对照与人工干预。完成运行登记并复查索引。判定成因需异源近面或逐束独立观测。

轨迹见 `.aris/traces/experiment-audit/2026-12-29_run01/`，输入 SHA-256 见工作目录下的 EXPERIMENT_AUDIT.json。
