# 四臂实验完整性核验 · WARN

同模型家族、隔离会话审查，语义结论为暂定。X 为本文件目录，A 为 PROJECT_ROOT/runs/20261228T025838Z-switch-codex。下文为初审原答，本轮索引在收尾时另行更新并复查。

**总体 WARN。** 三组均通过预定合并判据。未发现主评分使用自评分、测试标签泄漏或结果数字冲突。局限主要是场景近重复、局部退步和分析登记的封存范围。以下 `X`、`A` 沿用委托路径。已在 `原实验机` 指定工作台只读核验，未联网。

- **A PASS｜真值和泄漏。** DTU `Points.zip` 四份实测 PLY、`SampleSet.zip` 四份 ObsMask 和 Plane45 的大小、CRC、SHA-256 全部相符。预测于 03:13:03 封存，03:13:24 才开始接入参照。训练标签来自旧 12/16/18/35。首簇、半径稳定性及深度可达性过滤由项目定义，24 视图支持在有效集确定后计算，不决定真值。见 `A/exam/reference_manifest.json:3–99`、`A/pred/seal.json:2–8`、`A/exam/reference_start.json:2–5`、`X/develop.py:7–23`、`X/labels/truth.py:94–156`。scan45 严格口径仅改变一个已排除位置的原因，结果相同，文件不同。见 `A/strict/truth/paired.json:3–11`、`A/truth/exam.json:23–30`、`A/strict/truth/exam.json:23–31`。
- **B PASS｜分母和归一化。** 冻结训练统计量标准化。20,545 请求中 19,303 有参照，682 原空位，18,621 原有深度固定作分母，含 67 个越界保留点。正确及大错按轴向与首簇三维距离的最大值，MAE、RMSE 仅按轴向。主结果没有用门分数代替实测误差。见 `X/measures.py:24–37`、`metric.py:13–31`、`X/score.py:20–36,75–87`、`A/result/scores.csv:18–21`。同数对照匹配评分前 517 次批准，可评数 select/rank/core/db 分别 495/502/486/479。见 `A/result/pooled.csv:3–6`。
- **C PASS｜结果与记录。** 独立读取 COLMAP 二进制、封存预测和 NPZ 参照，重算 210 行主辅分数、90 行决策、预算、加权、合并及敏感性表均相符。358 项输入及 21 项封存清单哈希正确，20 个重放 NPZ、8 个重算 CSV 与原件逐字节相同。首组对 keep 多对 128、少 150 大错，原对损伤 287，其中 30 直接变大错。对 stay 多对 173、少 149 大错。对 free 少对 64、少 44 大错。强制微调多对 278、少 46 大错但损伤 936。见 `X/refine-logs/EXPERIMENT_TRACKER.md:3–7`、`A/result/scores.csv:18–21`、`A/result/aux.csv:29`、`A/verify/audit.json:87–101`。
- **D WARN｜执行和封存边界。** 四臂均实际执行，四进程只并行下游分支，上游共享。`budget` 使用真值事后选前缀，`uniform` 为解析期望，不能当作部署成绩。`independent.py` 仅独立复核主表 84 行，8 表一致为原代码重放。`analysis_design.json` 的 7 项哈希当前均相符，登记时间早于预测，但该清单未纳入预测锁，只有主设计和计划进入封存链。见 `X/predict_switch.py:67–102`、`X/score.py:45–57,100–116`、`X/independent.py:280–314`、`X/confirm.py:11–15`、`A/analysis_design.json:2–10`、`A/pred/lock.json:5–38,351–363`。未见已报告主指标只有定义、没有运行。
- **E WARN｜外推。** 26/27 应合并理解，20 与旧 19、26/27 与旧 25 预览高度相似，只有 45 未检出同等级近重复。三组种子复用相同扫描及固定门。scan26 对 keep 三组净正确依次 −18、−7、+4。首组 26+27 合计 −5，20 对 free 少对 145 且多 11 大错。三簇等权对 keep 提升 0.862 个百分点、减少 0.782 个百分点大错。只能支持本批 DTU 相机 1 手工前景已有深度处的合并结论。见 `X/acquisition/SCENE_SIMILARITY.md:3,11–17,23–36`、`X/refine-logs/EXPERIMENT_PLAN.md:7–9,15,21`、`A/result/sensitivity.csv:4,7,20,28,49`、`A/result/weighted.csv:2–3`。
- **F PASS｜`real_gt`。** 采用真实 DTU 实测点云派生的项目射线参照。不能称为 DTU 官方榜单指标或原生 COLMAP 同资源对比。见 `X/labels/references.py:116–127`、`X/labels/truth.py:66–107`、`metric.py:4–31`、`X/refine-logs/EXPERIMENT_PLAN.md:7–8`。

核验时 `python3 -B check.py` 仅报本轮运行尚未登记产生的 `index drift`，已告知主执行者。

## 处理

保留共同口径和主表，单独标注近重复、同数对照的分母差异、真值辅助排序、原代码重放与独立复查的区别。分析清单为本地登记。外推和部署主张不成立。
