# 几何分离实验审计

**WARN · 同系列复核 · 暂定**　Codex team/sep_audit　2026-12-29T05:37:21.318348+00:00
PROJECT_ROOT/workspace/work/20261229T053115Z-geometry-separate-codex
PROJECT_ROOT/runs/20261229T053115Z-geometry-separate-codex

开发回放中，直修 / 原正确损伤 / 新大错依次为 near 41/0/2，cut 36/0/2，cross 41/0/2，project 46/0/0，cosine 50/0/0。project 与 cosine 的 MSE 从 near 的 2408.48 升至 2422.60 和 2440.08 mm²。

行号中 042033、034532、041810、051738 依次指工作台内 owner、contrast、mismatch、layers 上游任务。绝对路径和 93 项 SHA-256 见 EXPERIMENT_AUDIT.json。复核范围为脚本及冻结数据，未审阅后续总报告或打包内容。

## A　真值和隔离 · PASS

按坐标核对六景 DTU 参考深度与可见点集，几何误差取轴深差和最近可见点三维距离的较大值。预测使用 H、G、五机取色和另八机实拍。共同背景是估计掩码。当前路径未见用真值挑动作。预测文件有散列，读取限制只覆盖部分路径。追加扰动在 guard 之前读指定残差表，锁文件不能证明历史上未看过成绩。

034532/grade.py:4–18，042033/geometry_metric.py:4–31，051738/render.py:12–54，041810/core.py:38–54，separate.py:43–61，contrast/project.py:30–60，views/cross.py:9–43，verify.py:38–50

## B　评分及投影 · PASS

标准化只用于排序。几何阈值固定在 ≤1 和 >5 mm，MSE 按全部可评非空请求计。按均值内积，等范数时 (g−h) 与 (h+g) 正交。令 P 消去和方向，则非退化时 project = near / ‖Py‖，cosine 再除以 ‖g−h‖。用实拍复核 97,072 个双单位范数、和与投影余量非零的窗口。100,580 个合格窗中两分数绝对值均大于 10⁻¹⁰ 时零反号。常量候选和微小残差需另论。该证据支持改变汇总权重，不能说明找到了真实背景。

contrast/project.py:9–29,41–52，contrast/verify.py:14–30，contrast/verification.txt:7，verify.py:11–29，034532/grade.py:25–35

## C　结果和样本对应 · PASS

核对上游 123 项、当前锁和四组六景数组散列。按评分入口重新读真值，从动作重算 371 行综合表和 5,544 行压力表的主要指标，复核 72 行汇总均值与过线次数。用场景、请求、机位、锚点四列对齐旧 atlas 与 5,917 窗。320 修复窗和 5,597 保护窗中，修复侧旧双拒冲突窗 157 个，对应 45 处，均有至少四机。每窗九条旧采样共 1,413 条。逐项复核 160 处的动作成员关系。45 处中 near、cut、project、cosine、cross 分别直修 16、12、18、20、16。检查时工作台索引尚待主线登记。

assess.py:18–46，review.py:4–34,40–52，views/score_cross.py:12–47，anchors.csv:2–5918，paired.csv:2–161，views/rays.csv:2–1414，combined.csv:320–372，stress_summary.csv:2–73

## D　调用和输出 · PASS

主排序、分支和压力测试均有调用和落盘结果。评分读取已封存动作。复算脚本仅凭缓存可检验计数，独立核算另读原评分输入。未重跑全部扰动的图像采样。

separate.py:23–62，assess.py:6–20，contrast/evaluate.py:8–35，views/score_cross.py:10–23,44–53，views/null_pred.py:19–31，views/null_score.py:3–20，verify.py:45–60，review.py:33–53，portable.py:6–29

## E　范围 · WARN

六个已见场景，16,439 请求中 3,130 无效、6,568 可评空位、6,741 可评非空。160 处有直修机会，其中 142 处满足四机门槛。180 次尝试中 near 可评 145，project 144，cosine 146。73 景 project 的 13 次均不可评。单次确定性开发回放，随机掩码各 16 次，跨机追加置乱 256 次。两档各 16 次扰动共享方向，仅变核验图采样，三档预算共享排名。追加 length、压力和置乱分析已知初次成绩。

PLAN.md:2–5，CHECK.md:2，views/NULL.md:1–5，verify.py:30–57，combined.csv:138,320,350–351，stress_summary.csv:26–49

## F　评价类型 · PASS

real_gt。原生深度用 DTU 实测参考的自定义指标评分。照片匹配及共同背景判断属于 self_supervised_proxy。压力测试为模拟像移后沿用同一实测真值评分。旧冲突子集依赖参考信息，只能作事后诊断。

034532/grade.py:4–18，separate.py:23–39，assess.py:20–39，verify.py:46–52，views/score_cross.py:29–43

## 论断范围

- supported　按预设门槛，主线 cut 和跨机 cross 未过线，投影主法 project 过线。cosine 为预设对照。见 combined.csv:320–321,350–353。
- needs_qualifier　排序收益伴随均方误差上升，零观测损伤仅限可评请求。不得外推到补空、未见场景或部署安全。
- unsupported　157 个独立样本或真实背景定位已获证实。

## 后续

冻结排序及预算后另用未曝光场景验证，同报无效、空缺、原正确损伤、MSE 和大错尾部变化。完成索引登记后复查工作台。
