# 三路几何见证实验审计

2026-12-29 UTC，原实验机，team/witness_audit。同族独立会话，结论暂定 **WARN**。三景回放确有两处额外直修，来自同一块。现有证据无法区分共同机组和简单计数的作用。

代码以本目录为根，数据表以 PROJECT_ROOT/runs/20261229T134011Z-geometry-witness-codex 为根。单线程 CPU 使用项目 envs/pathnet-v5/bin/python -B 执行轨迹中的 replay.py 加相对脚本名及 check.py。主报告、登记和发布不在审计范围。

## A　参照来源 PASS

上游 geometry-reuse/assessment.py 第 7–16 行、geometry-counterray/evaluate_ray.py 第 4–10 行把激光误差接回原生 C 与 h。独立按坐标、深度和 geometry-range 的激光缓存重算轴向误差与局部三维最近距离的较大值，七景 504 对均吻合。主三景 389 对中 325 对可评，340 对机位合格，其中 284 对可评。cover.py 第 24–49 行的十五张光度深度图只提供遮挡线索。图像与上游重建有复用。

## B　指标 PASS

grade.py 第 14–20 行、combo_grade.py 第 12–26 行、graph/score.py 第 16–30 行、inverse/grade.py 第 19–29 行按 ≤1 mm 正确、>5 mm 大错，MSE 按所有有限参照求均值。损伤与新增大错可重合。未见按自身预测极值归一化。score_site.py 第 12–14 行的 moves 仅计新规则，误差项计并集。

## C　结果与哈希 PASS

核对本批 12 张清单及前两批收据各项 SHA-256。逐项复算结果见 check.log。下列三元组依次为直修、原正确损伤、新增大错。

- combine.py 第 19–36 行、combined_score.csv 第 22–23 行。五样点共享三机改六点，其中三点重叠旧七点，并集改十点，8/0/0，未知改动零。正确 119、大错 132。旧七点 MSE 2472.08，并集 2465.43 mm²。新增 101 的 3242、3243、3244 从 26.87、27.37、26.37 降至 1.61、0.58、0.65 mm，后两点直修。
- separate.py 第 15–28 行、detail.csv 第 12–14、23–25 行。三点 C 余机均零，h 余 10、6、10。去亮度使共同三机组合从 1 增至 4，合并旧规则后逐点相同。两侧均要求至少三机时并集退回原七点。count_score.csv 第 6、10 行的 noC 和 twice 也各自选中完全相同的新增三点。
- graph/graph.py 第 75–89 行、graph/score.csv 第 35–36 行。十八机整块混选 5/1/2，同标 8/30/42。逐点回退未保证全块有同一见证。inverse/ambiguity.csv 第 24–25 行的 123 个明确反向标签中，两边可行 98、可共用机组 92、共用纹理 87。inverse/scores.csv 第 41 行任改一机充分条件 7/22/36。排序稳定不能保证选对。

## D　执行路径 PASS

replay.log 记录 21 个脚本只读重放。CSV 比对原始字节，NPZ 比对各数组，封存核对文件摘要。graph/audit.py 第 30–46 行复验 9324 条块组合，inverse/check_inverse.py 第 16–26 行用 NetworkX 验证 3112 个最大团规模。未发现所报指标未调用。

## E　范围 WARN

COMBINE.md 与 CHECK.md 为事后开发。stress.py 第 43–51 行同序重排 128 次几何决策不变。shuffle_site.py 第 10–18 行逐点独立抽取后，3242 块通过 1022/4096，4891 块通过 717/4096，二者同时 177 次，合并后八修且零新大错 845 次。独立超几何递推得到 48929/195364 和 5/28，与 block_prob.csv 第 3–4 行相符。这些是给定机数的条件概率，不是独立场景成功率。

stress_score.csv 第 74–76 行改用旧九机，另四景 115 对中 114 可评，73 无分歧，区域共享改四处均从正确变大错。extra_scores.csv 第 3、12 行的 noC 改六处均从正确变大错，twice 无改动。机池和资格一起改变，不能视为十八机同条件复验。

## F　评估类型 PASS

上游激光评分为 real_gt 项目自定义指标。cover.py 第 42–48 行、inverse/inverse.py 第 50–57 行的遮挡与亮度可行性为 self_supervised_proxy。没有独立物理可见性标签。建议在新场景固定相同机池与资格，同时比较计数、共同机组和双侧可检验规则。当前不支持独立迁移、安全部署或固定六景成绩更新。
