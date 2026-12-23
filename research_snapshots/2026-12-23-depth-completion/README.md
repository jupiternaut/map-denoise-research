# 多视图深度补全研究快照

[版本更替与设计依据](../../publication/DTU_DEPTH_20261223.md) · [仓库首页](../../README.md) · [文件清单](../../publication/DTU_DEPTH_20261223_MANIFEST.json)

## 可以复核哪些结果

在仓库根目录用 Python 3.9 或以上版本执行，不需要下载 DTU 数据，也不需要 PyTorch。

```sh
python -B publication/verify_dtu_depth_20261223.py
```

输出按 `总题数 / 正确 / 大错 / 留空` 排列，余数为中等误差。同量写入部分输出 `正确 / 大错`。脚本检查发布摘要、早期问题集衔接、扫描划分、原八景同模型复现、新旧模型同题转移、拒答分解和不同预算的写入结果。若校验失败会返回非零退出码。

### 原始实验与公开目录的对应关系

以下运行标识来自实验目录，时间采用 UTC。不同阶段的样本筛选和评分口径有变化，不能把各行正确率直接连成一条学习曲线。

| 原始运行 | 公开位置 | 决策变化 |
|---|---|---|
| `dual-track-20261015T061530Z`、`completion-transfer-20261016T041050Z`、`f1b-confirm-20261024T220000Z` | [10 月研究衔接](../../publication/DTU_DEPTH_20261223.md) | 保留已有输出，拆分投票资格和排序 |
| `ray-bayes-20261222T105126Z-QzTHrX` | `earlier/ray` | 从换序转向沿射线重建候选 |
| `surface-20261222T185154Z-UtFTAP` | `earlier/surface` | 引入存在性、邻域曲面与光度证据 |
| `views-20261222T191042Z-xaJVtV` | `earlier/views` | 增加真实相机角度 |
| `lighting-20261222T192524Z-hGuhUd` | `earlier/lighting` | 固定角度，联合七种光照 |
| `gpu-math-20261222T201311Z-ehyAUv72` | `earlier/geometry` | 比较双尺度逆深度局部平面 |
| `first-hit-20261222T204700Z-2t2HKmBl` | `earlier/first_hit` | 分开任意激光命中和前景首层 |
| `review-20261222T212235Z-8Ab2lw69` | `src/learn.py`、`src/report_scores.py` | 建立普通训练、原题与变式对照 |
| `risk-20261223T030103Z-VUjLbRdD` | `src/fit.py`、`src/solver.py`、`src/grade.py` | 严格配对，加入信息判断与校准 |

### 三张考卷

| 表 | 使用哪批题 | 模型及用途 |
|---|---|---|
| [review.csv](data/review.csv) | 11、48、62、77、93、102、74、84 号，30,900 个有效位置 | 预习、普通续训、原题复习、随机错题及变式复习 |
| [bridge.csv](data/bridge.csv) | 与 review 完全相同，包含旧 615 题 | 16 景训练、2 景校准，重测旧题。此前结论已影响设计 |
| [main.csv](data/main.csv) | 13、41、103、64、60、47、32、95 号，25,321 个有效位置 | 19 景训练、7 景校准。原八景已划入开发，换八个扫描考试 |

`review` 同时是上轮变式复习的模型名。两轮七光照零票的上轮模型恰好都答对 87 个，分母分别是 1,841 和 786，不能直接相减。检查训练及校准场景、随机种子、独立抽检量、模型和封存摘要见 [runs.json](data/runs.json)。时间为 UTC。

### 数据字典

三张表均由原封存预测和激光首簇重新计算后按相同状态合并。每行保留扫描号、位标记、按表头给定方法顺序排列的结果串及相同组合的出现次数。这样可以比较同一个位置由错转对、由对转错和留空变化。不同表不能按行号连接。

- `G` 为两种误差均不超过 1 mm，`M` 为较大者在 (1, 5] mm，`B` 为较大者超过 5 mm，`-` 为未输出。位标记 `flags` 的 1 位表示单光照零票，2 位表示七光照零票，4 位表示 19 路中存在至少一个正确的原始候选，8 位表示本表最后一个模型选中了正确的原始候选。标记按位或组合。原空位由 `hit` 列的 `-` 确定。
- [bridge_ranking.json](data/bridge_ranking.json) 与 [main_ranking.json](data/main_ranking.json) 仅限七光照零票原空位。`order` 是按各方法分数降序排列的微调后、拒答前的结果串，取前 K 个即可重算固定写入量。各方法顺序不同，不可按下标对齐。`gates` 每行依次为图像条件不通过、期望收益不为正、微调后状态、数量。两项均为 0 才写入。[diagnosis.json](data/diagnosis.json) 保存分解及概率诊断。
- [early.csv](data/early.csv) 为旧程序的研究查询序号和状态，省略像素、照片、深度及激光坐标。早期口径为到任意激光点的最近距离，`first80` 的 b 与 `first650` 才是严格首层口径。`X` 表示排除，不能计作错误或留空。

| 早期组 | 诊断列 | a → b |
|---|---|---|
| ray114 | 网格不可达、可达但不足两票、至少两票 | 三票搜索 → 多峰贝叶斯 |
| target50、extra101 | 达标网格最高票数 | 旧三票 → 邻域曲面与光度联合 |
| views111 | 新增 18 个源视角最高票 | 原深度图加新源 → 统一重建 24 源，均按三票选择 |
| light80 | 加入切平面约束后最高票 | 单光照三票 → 七光照完整三票 |
| geo80、geo3450 | 原 80 和扩展十景分开 | 七光照 → 双尺度几何 |
| first80 | 物体外、边界、有疑问的内部、可靠内部 | 首层模型按任意点打分 → 同一模型按严格有效首层打分 |
| first650 | 阶段留出四景中的 650 个有效位置 | 双尺度几何 → 首层方法 |

### 研究源码与依赖边界

保留运行时的核心 Python 源码，按实验分目录。它们是历史源码摘录，部分程序有模块级执行逻辑，需要上游相机、深度图和运行环境。只核对公开结果请用上面的标准库脚本。

| 环节 | 源码 |
|---|---|
| 连续多峰、表面存在性、相机加密 | [ray](earlier/ray/predict.py) · [surface](earlier/surface/predict.py) · [views](earlier/views/predict.py) |
| 七光照、GPU 局部拟合、首层可见性 | [lighting](earlier/lighting/predict.py) · [geometry](earlier/geometry/affine.py) · [first_hit](earlier/first_hit/predict.py) |
| 输入准备、固定候选与上轮学习 | [立体匹配](src/exam/stereo.py) · [法向](src/exam/normal.py) · [候选](src/bank.py) · [预习与复习](src/learn.py) |
| 最新训练与决策 | [光学信息](src/optics.py) · [多标签配题](src/fit.py) · [集合网络与风险](src/solver.py) · [前向推断](src/run.py) |
| 评分及诊断 | [真值](src/truth.py) · [误差](src/metric.py) · [评分](src/grade.py) · [拒答](src/gates.py) · [独立抽检](src/verify.py) |

完整实验用 GPU 执行深度搜索、信息计算、训练和推断，CPU 做预处理与评分，涉及 PyTorch 2.5.1+cu121、NumPy、SciPy、Pillow、OpenCV。核心输入为 DTU 各机位的图像与标定，评分另用激光点云、ObsMask 和分隔平面。新八景在推断前锁定模型与代码，先封存全体预测，随后才解析激光真值。上轮代码第一次尝试核对清单时，读权限隔离阻止了读取训练错题表，改由父进程核对完整哈希，未改权重或决策规则。

公开快照不包含原始图像、点云、激光簇坐标、训练张量、权重、整机日志或完整运行环境。标准库复核不会重新推理、重算原始激光标签或重新估计概率。完整源数据请按 [DTU 数据集](https://roboimagedata.compute.dtu.dk/?page_id=36) 的说明取得。本次只更新 GitHub 研究记录与实验快照，历史书稿、论文、渲染管线和部署默认均未变动。
