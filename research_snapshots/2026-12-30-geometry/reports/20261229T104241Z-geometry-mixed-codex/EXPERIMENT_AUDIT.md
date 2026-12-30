# 像素混合与七灯复查 · 实验审计

**WARN · same-family · provisional**
2026-12-29 UTC，原实验机，Codex 独立审阅代理 team/auditmix。
L = PROJECT_ROOT/workspace/work/20261229T104241Z-geometry-mixed-codex
Y = PROJECT_ROOT/runs/20261229T104241Z-geometry-mixed-codex
上游依次为 geometry-conflict 和 geometry-backray 同级工作目录。任务依据 TASK.md:14。审计只读复算，未改原始记录。范围止于 blackout.py，后续 scale、small、ungated 未纳入。

## A 参照溯源 · PASS

历史冲突由激光有效、zref>758、zref−C>5 筛出，合格对照依赖既有评分。上游 setup_conflict.py:8–19、photo/photo.py:17–25、bridge.py:9–15。这里用 C 或 C−20 mm 指定位置，照片经 pool.py:9–11 核验。光度评分不直接输入激光或组名，见 photo/response.py:28–71、photo/matched.py:9–55。无独立中心首面标签。

## B 分母与误差 · PASS

photo/response.py:23–27、photo/matched.py:24–31、blackout.py:39–47 用实际主侧图能量加固定 9 作归一化。validation.py:27–46 直接比较灰度绝对误差。joint/joint.py:68–104 的一范数约束用于最坏误差界。没有按模型输出峰值缩放成绩。

## C 数值复算 · PASS

在原目录以内存比较替代写入，18 张 CSV 全部逐字节相同，photo 下三份清单的 192、3、3 项哈希全部吻合。审计未覆盖仍在编写的主报告和索引。

## D 计算路径 · PASS

depth_mix.py:30–67、resolve.py:8–46 的区间细化及解码断言实际运行。joint/joint.py:122–146 调用线性规划及反例检验，joint/binary.py:8–27 枚举 3⁸ 个差向量。limits/limits.py:73–101 调用独立裁剪、正对照及原始帧误差检查。photo/audit.py:4–26 汇总逐景数据。未发现未调用的成绩函数。

## E 适用范围 · WARN

TASK.md:14、photo/NOTE.md:29–56。7 个已见扫描，2,832 行来自 1,904 个不同 (s,i)。928 对复用位置。确定性计算每配置一份结果，无独立重复采集。追加二择、遮挡消融及噪声扫描均属探索。

## F 评价类型 · PASS

joint/NOTE.md:3、limits/NOTE.md:3–5、depth_mix.py:21–45 为真实标定上的 simulation_only。validation.py:4–31 和 photo/response.py:28–64 是实拍 self_supervised_proxy。photo/matched.py:14–28 和 blackout.py:6–23 是实拍配人工位移的 synthetic_proxy。无新增 real_gt 几何成绩。

## 可支持的结论

半宽 1 px、深度 ±1 mm、外部逐像素独立时，单像素 1,020，联合 1,371，新增 351 中 4 行需超过 64 格。固定双机等权下界新增 71。Y/depth_summary.csv:2–22、Y/add.csv:2–352。

半宽 0.5 px、已知深度、±4 灰阶时，单机最佳 342，外部共同连续值 411，八区二值 344。共享任意外部形状时，保留侧机整图仍有 2,490 行方环反例。Y/joint/summary.csv:2、Y/joint/noise.csv:7、Y/limits/summary.csv:2–4。

冲突组六灯 MAE 按单机、平均、双机、拟合为 12.30、13.39、25.87、26.52。七灯窗口原合格/前移/不决为 785/46/97，去中心样点后 785/44/99。Y/vsummary.csv:2–5、Y/photo/pair.log:3–12。

屏蔽两种投影的潜在插值像素后须重选机位，802 对机位数改变。相同机位七灯整窗 757/34/137，屏蔽后 752/30/146。867 对一致包括 54 对无资格和 59 对均不决。只控制理想像素支持，真实点扩散未知。blackout.py:23–37、Y/blackout_summary.csv:2、Y/blackout.csv:2–2833。

## 后续要求

仅按给定几何和误差假设解释保证。若要声称实景首面判别或修复增益，需要另取独立参照并验证预测。工作区初检仅报本次运行未登记，交接后由主执行者复查。
