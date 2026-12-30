# 两项 P0 实验完整性审计

2026-12-28T06:50:16.987841+00:00 · 原实验机 · Codex team/finalaudit · same-family · provisional

## 完整性 PASS

两项主试验的数值与预设判据一致。深度选择通过，许可稳定性与逐景主确认未通过。

复核者为本次会话派生的同系 Codex 子代理，模型与推理设置继承会话。PASS 表示证据与限定结论吻合。

- W 为 `PROJECT_ROOT/workspace`
- X 为 `PROJECT_ROOT/workspace/work/20261228T061750Z-final-p0-codex`
- A 为 `PROJECT_ROOT/runs/20261228T061750Z-final-p0-codex`

## 结论与预先约定

- 固定新许可时，C 相对 NO 多对 18、少 12 个大错、少 8 个损伤，四景正确增加，深度判据通过。
- 许可稳定改善的命题未通过。NO 相对 A 多 8 个大错，C 相对 ON 持平。
- C 相对 A 合计正确 +23、大错 −4、损伤 −54。仅 42、82、127 三景同时达标，低于预设四景。主确认未通过。
- 等权分解的许可与深度贡献为 +8、+15，交互 +6，仅限本批执行策略，不能推断训练机制的因果贡献。

依据为 X/refine-logs/EXPERIMENT_PLAN.md 第 6 至 7 行、X/criteria.py 第 13 至 23 行、A/analysis/new/verdict.json 第 2 至 37 行。

## A　参照与时序　PASS

六景使用 DTU 的 stl 总点云与 ObsMask。按相机 1 的投影邻域取首个合格簇，结合观测掩膜、半径一致性和深度网格可达性确定资格。未用 Plane。单光照和多光照支持票在筛选后计算，未进入主分数。独立从六对原件复算 16,439 个位置的有效性、原因及合格首簇，匹配。激光文件摘要、CRC、清单、写入时间与记录一致。UTC 06:22:20 锁定参照规则，06:25:52 锁定设计，06:40:26 与 06:40:29 两批预测封存，06:40:49 接入参照，06:42:18 产出标签，06:42:22 评分。由本地日志和文件可支持该顺序，无法排除日志外的访问。

证据　X/fresh/labels_v2/references.py:65–109,132–141,180–231；X/fresh/labels_v2/truth.py:70–112,123–160；X/fresh/check_pair_resumed.py:23–53；A/fresh/release.log:15；A/fresh/exam/reference_start.json:2–12；A/fresh/exam/labels_fetch.log:1–17；A/fresh/truth/exam.json:4–13；A/eval/new/receipt.json:2–15

## B　指标与分母　PASS

同一可评原位按轴向绝对差与到首簇的最近三维距离之较大者判定，≤1 mm 正确，>5 mm 大错。轴向 MAE 和 MSE 另算。16,439 = 11,078 原位 + 2,231 有参照空位 + 3,130 无有效参照。全请求 3,396 个原空位仍为空。59 个可评域外原位仍计分。逐景正确及大错率以可评原位为分母，损伤率以原正确数为分母。未见用预测值自身统计量归一成绩。639 次配平计入不可评位置，A 与 C_eq 的可评变动分别 527 与 552。等期望损伤使用事后真值，限诊断。

证据　X/evaluate.py:4–23,37–42,65–74；W/work/20261228T042033Z-owner-codex/geometry_metric.py:10–31；X/analyze.py:45–50,56–65；X/TABLES.md:9–40,188–196,237–250

## C　文件与复算　PASS

核对两组设计、全部预测清单、重复件及两轮计分回执。对 15 景 × 18 法的首簇距离、原位计数、转换和轴向误差独立复算。主组与稳定组含合计共 720 行一致，逐景主表共 270 行。重算两组 704 行因素效应、392 行统计、420 行留一、352 行等期望损伤，逐位置配对与裁决吻合。内存重绘表格一致，ZIP 中九法共 135 行计数与主输出一致。进度表五阶段已标 DONE。

证据　X/refine-logs/EXPERIMENT_TRACKER.md:7–13；A/eval/new/scores.csv:110–127；A/eval/replay/scores.csv:200–217；A/paired-new.csv:296–297；A/analysis/new/effects.csv:98–105；A/analysis/replay/effects.csv:178–185；A/analysis/new/stats.csv:2–4；X/portable/replay.py:8–35

## D　策略及计算生效　PASS

由封存观测与分数重建 A、NO、ON、C、同预算、T 及几何排序等动作。NO 获准 482 次、实际变动 480 次、可评 415 次，C 分别为 482、482、416。逐点误差、计数、交互、场景重抽及判据均有实际输出。未发现主指标空转。重复预测仅说明本次固定输入的确定性。

证据　X/project.py:23–50；X/infer.py:17–65,72–95；X/roundtrip.py:18–35；X/evaluate.py:25–42,48–77；X/criteria.py:6–23；X/analyze.py:23–89；A/eval/new/scores.csv:111–114

## E　样本暴露与主张　PASS

八个训练编号、九个已知回放编号与六个确认编号分开。六景均预览过，按台账首次评分。复核 8,850 个图像组合，对 53 个历史扫描的单组最高内点数依次为 23、0、0、57、4、176。33、82、127 有重用风险。73 仅 28 个可评原位，A 与 C 均无可评变动。固定一个既有融合实例，未重新训练。六景等权正确率差 +0.1414 个百分点，配对重抽区间 [−0.0075, +0.2914]。稳定子集大错多 1 个。报告已说明这些限制，未宣称实物独立或普遍优越。

证据　X/refine-logs/EXPERIMENT_PLAN.md:6–15；X/refine-logs/EXPOSURE.md:3；A/fresh/exam/selection.json:6–61,139–155,205–213；X/REPORT.md:9–13,39–57,63–65；X/TABLES.md:161–166,194–196

## F　评价类型　PASS

两项均为 real_gt。使用数据集实测激光构建项目自定义的首簇参照，不能视为无误的逐射线标签或官方 DTU 榜单评分。另按全部原始激光点复算 A 和 C，正确数为 10,283 和 10,262，大错数为 89 和 94。C 的 557 个首簇大错中 196 个距任一激光点不超过 1 mm，130 个两种误差都超过 5 mm、66 个仅轴向超过 5 mm，其中 55 个的最近点仍在首簇。

证据　X/fresh/labels_v2/truth.py:74–112,124–153；X/REPORT.md:13,63–65；A/fresh/exam/reference_manifest.json:2–133

## 限制及处理

- 本地复核未重新下载远端数据，未重训、重跑上游重建或重采集。九景回放从已有参照重算。未审查完整论文与全点集支线。
- 仅支持同一 DTU 系统、所选前景及已有深度。不得将本批作为未来未曝光样本。
- 同系临时复核，不能作为跨模型独立验收。工作台登记由主执行者另行核验。

保留原判据、范围及失败结论。主试验无需更正。

本次核对的 1,885 个输入的绝对路径和 SHA-256 见 机器回执。请求与回复由主代理归档至 `.aris/traces/experiment-audit/2026-12-28_run01/`。
