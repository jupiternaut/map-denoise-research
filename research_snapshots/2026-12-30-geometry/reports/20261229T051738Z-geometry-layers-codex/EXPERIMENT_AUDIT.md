# 实验完整性审计 · WARN

Codex 同族新审阅者 / provisional · 2026-12-29T05:24:25.871884+00:00 · 原实验机

十法几何计数与封存动作一致。联合未达标。循环移位混入无邻面支持的颜色，解释受限。

相对路径以 PROJECT_ROOT/workspace/work/20261229T051738Z-geometry-layers-codex 为准。R 指 PROJECT_ROOT/runs/20261229T051738Z-geometry-layers-codex。M、C、O 分别指同级 20261229T041810Z-geometry-mismatch-codex、20261229T034532Z-geometry-contrast-codex、20261228T042033Z-owner-codex。

## A　参考与预测 · PASS

主几何评分用 DTU 参考轴深和可见点最近距离的较大者。逐射线首交来自点云邻域和观测掩码，含投影误差。自定义开发指标。预测由旧候选、初选五机取色与核验照片产生。评分才按参考选出可修与保护位置。锁文件和当前代码支持分离，不能证明历史访问顺序。

render.py:12–43，predict.py:10–40，evaluate.py:4–25，M/core.py:38–54，M/laser.py:25–37,49–78，C/grade.py:4–18，O/geometry_metric.py:10–31

## B　分母与尺度 · PASS

中心化并按自身均方根缩放仅用于相关性排序与辅助纹理差异。几何端点是固定 6,741 个有效非空输入的原始计数和平方误差均值。180 为尝试数，近源和联合分别只有 145、142 次可评分。九点检验按允许增益和偏置取八点最小最大偏差。

predict.py:7–9,25–30，transition.py:12–19，C/fit.py:3–8，C/grade.py:25–35，geometry.csv:32–36

## C　封存与复算 · PASS

核对 M 轮全部 147 项哈希、本轮三个代码锁与两分支 SHA256SUMS。用参考误差和封存动作另算十法逐景与合计，核对 5,917 条分组窗的十法分类，按 windows.csv 重计 420 行分组的窗数、位置数、四态和得失。近源、联合在 157 窗中仅正确/仅错/均可/双拒分别为 20/18/24/95、14/16/37/90。直修/损伤/新增大错为 41/0/2、23/0/3。已知 1,343 条核验端射线中大偏差 907→739，修正 265、新增 97。主交接与索引登记当时仍在进行，不覆盖后续叙述。

counts.csv:2–6,107–111,142–146，geometry.csv:32–36，split_geometry.csv:32–36，joined.csv:2–5918，evaluate.py:31–50,54–73，R/all.log:97,134–146

## D　计算路径 · PASS

主评分、追加拆分、区间覆盖、跨视角极差及同窗对比均有实际输出。辅助差异与归因另有独立脚本和记录。双端固定两候选、固定正确面加一层、自由两层的可容/否决/未知独立重计为 20/125/12、59/79/19、86/45/26。整数反例重跑前三方向亮度差异均零，追加方向有四条。

replay.sh:5–16，split_eval.py:7–26，attribute.py:5–27，attribution.txt:1–19，transition.txt:1–3，limits/controls.py:9–37，limits/depths.py:67–101，limits/exact.py:15–24，R/limits/summary.csv:80–85，visibility/score.py:41–63，visibility/within.py:6–21，visibility/summary.csv:2,58，visibility/within.csv:2

## E　外推和对照 · WARN

六景均已见，确定性单次回放。157 窗来自 45 个位置，33 与 82 占 148 窗。拆分为看过主结果后的探索。scramble 对全窗邻面色场固定循环移一格，再按原掩码取值。逐窗对 G 的 use 与其前一格比对，636 个切换槽中 143 个前槽未切换，其中 124 个前槽没有邻面共识，取色路径使用占位深度 600，缺色还可能置零。这不能单独识别有效邻面颜色错配的效果。

PLAN.md:2–4，SPLIT.md:2，render.py:27,40–52，evaluate.py:22–44，limits/RESULT.md:42–52，visibility/within.py:14–19

## F　证据类别 · PASS

几何和实景诊断为 real_gt，含参考点云派生标签。固定真值层的容量、oracle 选面为事后诊断。整数反例为 simulation_only。光度匹配本身仅为代理信号。

M/laser.py:49–78，limits/depths.py:63–81，limits/exact.py:3–24，visibility/score.py:30–43

## 结论与建议

本轮联合方法未达到近源替换条件。

标注为全窗循环移位。若隔离错色效应，应仅置换已切换且有效的颜色并披露可置换比例。

不支持独立泛化、真实物理层数或部署安全结论。

## SHA-256

全部 123 项见 EXPERIMENT_AUDIT.json。

- counts.csv  `5b9b9e4d5976e1bb43aeefba603406913d6807d7e1ce75dd64ce194625c002d4`
- geometry.csv  `59ec508f7c1a56f9482e7350fba262321e173a4917d4e10365db4e22ac0d08e0`
- details.csv  `f441c2cc9b72f9fdb8634683990c167bf5b575917fb55250119be9947cb1e595`
- split_geometry.csv  `9ecdc7a2dcfb7db258f715cf8283fc7772de7f7f100e28546b4baf73875093ed`
