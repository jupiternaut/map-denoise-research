# 量程实验审计 · WARN

2026-12-29T08:31:47.485849+00:00 · 原实验机 · Codex 新审阅者 · same-family / provisional

PROJECT_ROOT/workspace/work/20261229T082422Z-geometry-range-codex

PROJECT_ROOT/runs/20261229T082422Z-geometry-range-codex

实测激光与结果复算一致。没有主规则同时通过两组保护与直修条件。

## A gt_provenance · PASS

laser.py:18–52 按 exam/refs.json 校验实测 PLY、ObsMask 和相机网格对应关系。laser.json:5–10 为首例。沿用 reference_recount.py:40–87 的首簇，旧式 457–758 mm 步长 0.05 的可达性（89–96 行）改为 laser.py:6–10 的连续线段。逐景用原始输入重建，15 份激光数组与现存值相同。evaluate.py:4–21,51–62 核对旧有效点的点集、射线、深度和误差。domain.csv:2–16 显示六景有效网格 13309→13902，九景 30463→32651，新增 2781 处均在旧区间外。

## B score_normalization · PASS

geometry_metric.py:10–31 取轴向误差与最近可见点三维距离的较大值。evaluate.py:53–55,67–80 用固定的可评且 C 有深度位置计算 SSE/n，六景 11567、九景 26625，空位 2335、6026 和未知 2537、9212 单列。正确 ≤1，大错 >5 mm。AUC 按过远与正确的配对数计分，同分半票（22–25 行）。未见按自身最高分归一。

## C result_existence · PASS

freeze.json:2–10 和 laser.json:2–4 的时间分别为 08:27:27、08:27:56 UTC，后者绑定前者。验证两份清单、投票与同位置旧槽，重放 13 份 CSV 字节相同，scene.csv:2–481 覆盖 15×32 行。evaluate.v1.txt:58 到 evaluate.py:58 只去掉 D_eq。没有独立 DONE 跟踪表，审计限于已列产物，不覆盖后续报告。

## D dead_code · PASS

space/space.py:32–68、light/light.py:44–81、free/ray.py:51–71 的证据来自深度图或照片，freeze.py:8–25 组装候选。evaluate.py:45–81 调用 errors、compare、state 和 breakdown→auc，输出六表。paired.py:9–40 计算同景 AUC、均匀抽取的期望和接受交集。controls.py:13–22 与 sensitivity.py:28–55 生成事后对照及两份偏移表。只重放评分和参照，未重算三个预测器。 bottleneck.py:12–23 对过远者求真值任选上界，未提议处 field 等于 C，不能据此断言候选场无解。fullbench.py:12–39 单列补空，默认只查前七批六景和两批九景。

## E scope · WARN

PROTOCOL.md:3–7 定义已见 6+9 景，每配置一次确定性回放。discrimination.csv:2–11 的六景 space 合并 AUC 0.9975，同景仅扫描 82 的 15 对，0.7333。within.csv:26–33 的全部提议只有 3 景 86 对可同景比较，space 为 0.4884。overlap.csv:18–25 的独占组合是事后发现。sensitivity.csv:671,711 的九景 order_field 损伤随半像素偏移由 24 变为 31。这个复核只覆盖提议位置，不能推算改坐标后的全域 MSE。

## F evaluation_type · PASS

real_gt。laser.py:18–50 与 sensitivity.py:7–27 使用 DTU 实测数据构建项目自定义参照。laser.py:11–17 仅为边界单测。评价范围是原请求网格，不是官方整图榜单。

## 结论与建议

totals.csv:2–5,16–27,34–37,48–59 支持以下开发回放结果。按直修、损伤、新大错排列，space 为 1/0/0 和 7/2/2，light 为 3/0/0 和 0/6/7，free 两组均为 0/0/0。space_no_near 消融为 5/0/0 和 14/3/4，另有 4、10 处未知。order_field 两组损伤 10、24，旧口径均为 0。旧槽隔离仅覆盖三主臂和三投票（freeze.py:23）。不得据此声称零风险、泛化或可部署。另用未接触扫描固定像素坐标约定 和候选掩码做确认。
