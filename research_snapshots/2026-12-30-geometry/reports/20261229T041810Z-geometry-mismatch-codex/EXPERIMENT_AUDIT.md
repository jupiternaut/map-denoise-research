# 失配实验独立复核

**WARN · same-family · provisional**　2026-12-29T04:27:45.847179+00:00　Codex team/audit_mismatch

六景回放支持近源的计数改善。外推、因果解释与零损伤保证均缺乏依据。

主机 原实验机。工作目录 `PROJECT_ROOT/workspace/work/20261229T041810Z-geometry-mismatch-codex`，运行目录 `PROJECT_ROOT/runs/20261229T041810Z-geometry-mismatch-codex`。上游指 `PROJECT_ROOT/workspace/work/20261229T034532Z-geometry-contrast-codex`。证据路径、哈希及重算脚本见 审计记录。

## A. 参考来源 · PASS

上游 grade.py:4–18 对齐网格并按收据读取独立标签。逐景核对六份 DTU 点云、六份 ObsMask、六份标签与 truth/exam.json 的哈希，一致。reference_recount.py:113–174 从传感器坐标与观测掩膜复算首层。core.py:38–54 和 decision.py:34–41 隔开预测与评分。laser.py:39–55、69–78 已知正确候选并用参考重采，只能作事后诊断。

## B. 计分与分母 · PASS

geometry_metric.py:11–31 取轴深与可见点距离的较大者。上游 grade.py:25–35 按可评已有深度 6741 个计算平方误差均值，正确 ≤1 mm、大错 >5 mm。16439 请求另有 3130 无效、6568 可评空位，未补空。rank_new.py:11–13、24–37 的中心化和范数用于相关排序。评价保留原始计数和平方和。

## C. 产物与数字 · PASS

核对五份 LOCK 和两支 SHA256SUMS，重放 rank_eval.py、shake_score.py、regroup.py 逐表一致。另从封存动作及逐点误差重算 full_geometry.csv、ranking.csv、stress.csv 中所有逐景直接修复、损伤、重伤、新大错、正确、大错、平方和及汇总。ranking.csv:32–36 中主图与近源各尝试 180，可评 137 与 145，直修 38 与 41，重伤 1 与 0，新大错 7 与 2。shape/RESULT.md:23–28、imaging/RESULT.md:19–24 与 comparisons.csv 对应总数一致。仅审计本次快照，登记和终稿由主任务负责。

## D. 实现与回归 · WARN

主要计算均有产物。decision.py:34–37 断言上游可用集和通过判定一致，rank_new.py:37 与 shake.py:47 检查原排序及零扰动。audit_result.py:19–40 独立投影只断言近源入选集合。首版 decision.py 在 runs 同名目录 first/ 保留，现版第 14 行沿用上游主图像素。regroup.py:29–30 合并同名字段时按窗口表优先，atlas.csv 的 far 是远源支持编码，激光深度差大于 5 mm 的点数见 rays.csv:1 与 profile_laser.py:14。两个字段有 3092 行数值不同，冲突分组未用该字段。

## E. 外推范围 · WARN

PLAN.md:2–4、LOCAL.md:2、RANK.md:2、SHAKE.md:2 均在六个已见景回放。100580 机锚窗中，修复侧 2098 窗来自 142 个位置，可分 320 窗来自 75 个位置，双拒 219 窗来自 57 个位置（comparisons.csv:3–7）。九点方法可按锚与假说各选源，二十五点排序每机每位置共用来源（decision.py:18–28、rank_new.py:25–31）。新增 11 个直修中仅 2 个位置在双拒组有近源独占正确窗，丢失 8 个中也有 2 个（link.csv、audit_result.py:42–48）。无法由前者推断后者的成因。scan73 的近源 13 次均不可评（ranking.csv:13）。

## F. 评价类型 · PASS

几何为 real_gt，来自 DTU 实测点云的自定义首层评分，不是官方整件重建榜分。光度吻合为 self_supervised_proxy，用实拍窗口，分组才用几何标签。自由选源、选面、微移是看核验亮度的诊断（decision.py:32–33、shape/predict.py:70、imaging/evaluate.py:22）。压力检验用真实标签与模拟像移。shake.py:4–10、36–48 用单种子 296103 的 16 组配对方向，每个强度重用方向。近源 180 次时两档均 0/16 出现重伤，226 次时 P90 有 2/16 出现重伤，最多 2 个（stress.csv、shake_score.py:6–18）。

## 结论与处理

限定在已见六景、固定尝试预算下报告。几何主表的转移列相对旧二十五点排序，geometry.csv 则相对九点主图自然规则（regroup.py:16、examine.py:26）。引用激光远层数时使用 rays.csv。若做独立确认，先固定近源规则与预算，另报不可评尝试和新增大错。
