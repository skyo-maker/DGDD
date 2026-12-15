# Liuchenyi 分支评审与合并建议

评审日期为 2026-12-11。对照对象是本地乒乓球 V2、队友提交 `1510278`，以及作品中的三维回放工作台 `rally3d`。下文的「精度分」均以 85 分为满分。

**建议合并队友的触台事件判别和离线评测工具，并采用先取样的切镜检测实现。** 15 段原始公开视频复测中，精度从 **78.9631 提高到 80.9256**，多命中 1 次触台，少报错 3 次。相同机器上，本地 V2 为 **32.9 FPS**，队友默认版降至 **16.6 FPS**。仅在实验进程内调整切镜取样顺序后，吞吐达到 **38.0 FPS**，与队友版的 94 条预测逐字节一致。这个组合最值得带到比赛镜像复验。

| 并入位置 | 建议 | 决策依据 |
| --- | --- | --- |
| 比赛提交版，首批 | 移植跳点清洗、触台速度约束、输出去重、自适应窗口、帧号校准和批量拟合。加入可切换的同半台连续事件过滤 | 0° 少了两个误报，45° 多了一个命中并少了一个误报。无需更换球和球台权重 |
| 开发工具，首批 | 纳入分组折表、标注队列、误差分析、忽略点三种计分及相关测试 | 可以核对某项改动究竟救回了哪个球，也能为新模型积累人工事件标签 |
| 比赛提交版，第二批 | 改写切镜缩略图计算。保留死球分段与双拐点开关，按长回合和快反抽片段复核 | 前者直接影响全程 FPS。后两项的主要证据来自缺帧或长片压测 |
| 研究与展示 | 多峰轨迹、补点网络、球员、局部图像、音频、时序集成和 3D 插件留作实验 | 有的开关缺输入或权重，有的提高了局部指标却增加正式落点误报 |

## 1. 分支实际改了什么

Git 共同祖先是 `6f575ae`，也是核对时远端 `main` 的提交。本地 `main` 在 `4b0a994` 加入了训练数据等 LFS 文件，乒乓球参赛源码与共同祖先一致。队友另有一个提交。按共同祖先到队友分支统计，共 **59 个文件，新增 15,016 行、删除 61 行**。直接比较两棵树会把本地后来加入的数据算进差异，用三点比较才能看清队友自己的工作。[固定提交](https://github.com/skyo-maker/DGDD/commit/1510278539355ab861dc81fecf70eb220d3e6820)

| 位置 | 实际变化 | 对当前作品的意义 |
| --- | --- | --- |
| `participant/pingpang/participant/`，15 个文件 | 扩写 `event_logic.py`、`solution.py`、`configs/inference.json`，新增 11 个 Python 模块和 1 份 YAML | 改动集中在找球之后如何判定触台，以及切镜、容错和实验模型的连接方式 |
| `eval_cv/`，43 个文件 | 新增标注、训练、消融、压力测试、6 个测试文件和结果快照 | 大部分新增内容属于研发过程。可以独立于提交镜像维护 |
| 根目录 `.gitattributes` | 加入 `* text=auto eol=lf`，沿用原有 LFS 规则 | 如团队希望统一换行可单独采纳，排名收益来自算法 |
| 已有检测器与其他作品 | 球和球台检测器及两个 ONNX 权重沿用 V2。篮球、官方入口和受保护框架无分支差异。本地另有未跟踪的 `rally3d/`、启动器与测试 | 球定位的三窗口投票、训练过的球台模型和 GPU 工作线程都已经在 V2 中。篮球成绩和 3D 回放没有随这次提交自动提升 |

本次在隔离目录读取和运行队友源码，原工作树继续作为对照。本地乒乓球和篮球的 `integrity.py --verify` 均返回成功。[本地 V2 交付报告](dev_pingpang/REPORT_V2.md) · [分支默认配置](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/participant/pingpang/participant/configs/inference.json)

## 2. 按 85+15 重新核算

采用你确认的精度 85 分、速度 15 分。按现有材料沿用三视角等权，精度分为 **85 × (F1₀° + F1₄₅° + F1₉₀°) / 3**。先匹配有效 GT，每个预测和 GT 各最多匹配一次，容差为 ±1 帧且画面距离 ≤50 px。主表把其余命中忽略点的预测剔除。本地题面仍记载 75+25 和旧速度曲线，分支评分器直接加 15，因此新规则下的速度曲线及正式总分留待官方口径核对。[本地题面](赛题详情.md) · [分支评分函数](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/eval_cv/error_waterfall.py#L57-L89)

**同机原视频复测。** 使用 Windows、RTX 5060 Laptop、CPU 解码、CUDA ONNX Runtime FP32，通过本地 V2 适配器运行相同的比赛 `run.py`，仅切换参赛代码的导入目录。每种版本顺序单跑一次，覆盖全部 15 段、2,109 帧和 92 个有效落点。表中 FPS 使用框架的 `performance.infer_fps`，包含解码、检测、事件处理和写出，准备时间单列。该计时适合定位本机开销，正式评测使用 Linux、TensorRT 和比赛 GPU 解码。[本地适配器](dev_pingpang/run_candidate.py) · [框架计时实现](participant/pingpang/core/runner.py)

| 原视频运行版本 | TP / FP / FN | 输出行 / 忽略行 | 精度 /85 | 推理秒数 / FPS | 准备秒数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 本地 V2 | 86 / 7 / 6 | 96 / 3 | 78.9631 | 64.2 / 32.9 | 48.0 |
| 队友默认配置 | 87 / 4 / 5 | 94 / 3 | 80.9256 | 126.7 / 16.6 | 56.3 |
| 分支 + 切镜先取样（本次隔离实验） | 87 / 4 / 5 | 94 / 3 | 80.9256 | **55.4 / 38.0** | 56.6 |

| 视角 | V2 的 TP / FP / FN → 队友版 | F1 变化 | 变化落在哪些视频 |
| --- | --- | --- | --- |
| 0° | 20 / 3 / 1 → 20 / 1 / 1 | 0.9091 → 0.9524 | `v000010`、`v000037` 各消除 1 个误报 |
| 45° | 35 / 4 / 3 → 36 / 3 / 2 | 0.9091 → 0.9351 | `v000038` 少 1 个误报，`v000094` 多 1 个命中 |
| 90° | 31 / 0 / 2 → 31 / 0 / 2 | 0.9688 → 0.9688 | 三段视频的命中、误报和漏报数均相同 |

两版都通过官方输出校验，非法行和近邻重复警告均为 0。一对一匹配忽略点也得到相同的两版精度。若所有忽略点都当普通误报处理，V2 为 77.5589，队友版为 79.4663。此次提升在两种边界口径下都存在。公开集已经参与多轮选型，正式测试集上的提升幅度仍待验证。[逐视频、分视角及三种口径的复算结果](out/branch_review_1510278/comparison.json) · [本地运行状态](out/branch_review_1510278/local/run_status.json) · [分支运行状态](out/branch_review_1510278/branch/run_status.json)

**如何理解总分。** 如果两版在正式机都拿满速度分，V2 为 **93.9631**，队友版为 **95.9256**。若队友版的速度分比 V2 少超过 **1.9625 分**，总分排序便会翻转。队友报告的 **1,035 FPS** 仅度量已有轨迹上的事件处理。本地 V2 旧报告的 **94.6733** 又采用了 75+25 和 FPS ×4。两者均无法代替新规则下的整段计时。[队友压力测试结果](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/eval_cv/outputs/stress_p3_report.json) · [旧版计分说明](dev_pingpang/REPORT_V2.md)

## 3. 值得移植的事件判别与工程改进

| 改动 | 相比本地 V2 改进了什么 | 建议及证据 |
| --- | --- | --- |
| 跳点清洗、触台速度约束（P0） | 拟合前识别球心单帧远跳又折返。拟合后检查触台后仍过快向下、横向速度从近静止突然增大等情况 | 首批移植。原有投影速度突变模型继续支持正面视角。保留真实强反弹、挥拍和遮挡样例做回归。[轨迹清洗](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/participant/pingpang/participant/event_logic.py#L60-L82) · [候选筛选](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/participant/pingpang/participant/event_logic.py#L753-L782) |
| 输出边界、近邻去重、缓存移出输出目录（NB01） | 过滤无效坐标和越界帧，用 `nextafter` 保证图像右、下边界严格小于宽高，同一事件优先保留高分项。Linux TRT 缓存迁到 `/tmp/trt_cache/fp32` | 首批移植，可防止舍入越界、重复落点和引擎文件占用 1 GB 输出配额。此次两版的输出校验都已通过，这项收益主要是交付稳定性。[输出处理](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/participant/pingpang/participant/event_logic.py#L85-L121) · [缓存位置](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/participant/pingpang/participant/solution.py#L28-L40) |
| 帧号校准、自适应选窗（NB02–04） | 从 `ceil(t)` 改为 `floor(t + 0.15 + 0.5)`，坐标仍取亚帧触台位置。固定窗口有效点不足时，向前后最多扩到 3.5 帧，每侧优先取两个点。较大残差可尝试剔除一个离群点（LOO） | 建议移植，保留 0.65 置信门槛。分支历史消融中，取整使 45° / 90° 的匹配帧平均偏差由 +0.361 / +0.387 降到 +0.028 / 0.000。自适应选窗在触台附近人工删一帧时使均分 73.8696 → 77.3044。放宽置信度或加权拟合出现额外误报。[P0 消融](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/eval_cv/outputs/ablation_p0.md) |
| 双拐点、物理时间、亚帧位置（NB14、16、40） | 用双拐点模型解释短时间内的触台和反抽。支持把时间换成 25 FPS 等效单位。输出位置可比较接触瞬间、插值及整数帧 | 双拐点保留开关，独立回合验证后定默认值。分支缓存上干净集持平，P1 缺帧压测 77.3044 → 77.5568。沿用 `contact` 位置，三个视角像素误差中位数的均值为 4.937 px，整数帧为 8.427 px。两者在 50 px 容差下同分。V2 已输出分段拟合的接触位置。[轨迹消融](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/eval_cv/outputs/ablation_p1_traj.md) · [位置消融](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/eval_cv/outputs/stress_p3_report.md) |
| 批量解滑窗（NB26） | 用 `searchsorted` 查各窗口，一次形成多组小型正规方程，用 NumPy 批量求解。奇异矩阵有逐窗回退 | 首批移植，保留标量实现作输出对照。队友记录在相同输入及精度下，15 视频拟合耗时 2,102.1 → 377.8 ms，约 5.56 倍。这个比例只适用于该阶段。[实现](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/participant/pingpang/participant/event_logic.py#L449-L555) · [耗时消融](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/eval_cv/outputs/ablation_p2_core.md) |
| 同半台连续事件过滤（NB32） | 按球台几何和运动方向划分半台，检查相邻候选的时间、距离、强度及中间是否断轨，将紧跟触台的同侧击球降为非落点 | 可切换并入。缓存对照 87/5/5 → 87/4/5，精度增加 0.6276，集中在 `v000037` 一次误报。虽命名为 HMM，当前主路径按时间顺序与上一个保留项比较，属于规则解码。应在连续快攻、同侧二跳和斜视角上另验误杀率。[解码条件](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/participant/pingpang/participant/rally_grammar.py#L185-L256) · [对照表](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/eval_cv/outputs/ablation_p2_core.md) |

**把增益拆开看。** 本次还在相同的公开轨迹和球台缓存上重跑了五组配置。先关闭自适应窗口、LOO、双拐点、回合规则、死球分段，帧号固定为 `ceil`。在这个对照上开关三项轨迹/速度约束，可把第一部分增益与后面的规则分开。它们是同一批公开样本上的消融，不能据此给每条约束单独分配分数。[本次消融配置与结果](out/branch_review_1510278/cached_ablation.json)

| 缓存上的对照配置 | TP / FP / FN | 精度 /85 | 可以归因的变化 |
| --- | ---: | ---: | --- |
| 简化配置，关闭跳点清洗、触台后纵速上限和横向突增过滤 | 86 / 7 / 6 | 78.9631 | 与本地 V2 的分视角计数一致 |
| 同一简化配置，启用这三项 | 87 / 5 / 5 | 80.2980 | **+1.3349**，增加 1 TP，减少 2 FP |
| 分支最终配置，仅关同半台规则 | 87 / 5 / 5 | 80.2980 | 其余模块在此干净集上的净分相同 |
| 分支最终配置 | 87 / 4 / 5 | **80.9256** | 同半台规则再去掉 1 FP，**+0.6276** |
| 分支最终配置，仅关双拐点 | 87 / 4 / 5 | 80.9256 | 双拐点的价值要看缺帧和连续击球样本 |

## 4. 哪些实验应继续留在研发侧

| 方向 | 分支提供的证据 | 合并判断 |
| --- | --- | --- |
| 全局 Viterbi、多峰候选、静态热点、遮挡桥接（NB10–12） | 相同检测器下，Viterbi 得 79.9010，对照的三窗口投票为 80.2980。桥接后多出 2 FP。静态热点依附 Viterbi 路径 | 保留离线对照。等球检测器能提供更可靠的多峰候选再测，当前继续用投票 |
| 透视重力、尺度归一、非对称曲率、首尾外推、弱冲量和纯轨迹抛球过滤（NB13、15、17、18、20） | 首尾外推把 FP 从 5 增至 15。弱冲量增加 4 FP。抛球规则把 TP 从 87 降至 83 | 先用人工确认的边界和击球负例判断值得放宽哪条条件。单纯增加候选会损失精度 |
| 球员、手腕与躯干上下文（NB07、08、21–23、37） | 已整理 52,452 个球员框。实验从训练标注取框，手腕和持拍信息是估计值。正式 `Solution` 创建 `PlayerDetector` 时没有传入 `infer_fn`，其 `available` 为假 | 导出与分组工具可用。正式启用前要接上球员检测器，以预测框复测。没有球员观测时，双打自动加宽窗口也缺少触发输入 |
| 五帧视觉 Patch、影子和音频（NB09、19、24） | 视觉 AUC 1.0 来自合成数据，有无阴影通道都是 1.0。合成输入还按真实类别缩放了物理特征 `phys[i,8]`。音频以合成波形验证噪声和音画错位。提交没有 Patch、音频训练权重 | 标注完成后再做实片评估。当前真实标签文件存在时，Patch 训练脚本只打印提示。仍须实现真实窗口提取、训练、导出。启用 Patch 后还会逐帧复制整幅 RGB，1080p 每千帧约占 5.8 GiB，宜改成有界局部缓存 |
| 短缺口补点（NB27） | 人工遮掉 1–5 帧，五折补点 RMSE 由线性插值 18.6821 降到 16.7343 px。但公开事件链打开补点后，FP 5 → 18，精度 80.2980 → 74.5482。默认权重路径为空，该公开链会走物理补点回退 | 保留插值实验。两个结果对应不同路径。另用有权重的端到端配置核对落点 FP 后再决定 |
| 时序头、Stacking、温度校准、融合、难负例（NB25、28–31、35、39） | 8,942 个候选的标签从标注球轨迹、台框、冲量等规则生成。模型输入又含相同几何量。五折 AUC 0.99397 表明模型能复现代理规则。难负例训练让 FP 82 → 59，同时 F1 0.90007 → 0.89916。WBF 在公开单分支上持平 | 保留按来源分组和校准代码。另建人工触台真值，接入预测轨迹，再验证 OOF 结果。正式 `Solution` 尚未装载时序头与 Stacking，对应开关无法单独激活整条链 |
| 擦网/二跳分类、缺失半台补召回、高光门控等（NB33、34、36） | 前两者公开集精度持平，高光掩码在受控输入上有机制测试。正式入口没有构造和传递高光掩码 | 保持关闭，把剩余误报和漏报作为今后实片对照样本 |

对应证据可从实验表追到标签和输入的生成方式。[轨迹实验](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/eval_cv/outputs/ablation_p1_traj.md) · [球员与音频实验](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/eval_cv/outputs/ablation_p1_multimodal.md) · [球员检测接口](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/participant/pingpang/participant/player_context.py#L78-L103) · [合成视觉数据与训练入口](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/eval_cv/train_event_patch.py) · [补点实验](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/eval_cv/outputs/ablation_p2_core.md) · [集成标签生成](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/eval_cv/train_p2_ensemble.py#L126-L178) · [集成实验](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/eval_cv/outputs/ablation_p2_ensemble.md)

**压力测试可以用来找薄弱点。** 六类扰动中，50 FPS 加时间戳抖动使精度下降 3.6066 分，平移加抖动下降 3.1469 分，值得补真实片段。台色变化一项只在合成色块上测试阴影与高光函数，报表直接把干净集精度填入该行。切镜的 20/20 也来自构造的亮度和台框突变。将这些用例保留为回归测试，作品说明中应把跨场馆、低照或真实转播切换的表现留给对应的实片测量。[扰动构造和记分](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/eval_cv/stress_p3_suite.py#L138-L219) · [切镜测试](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/eval_cv/test_p3_robustness.py#L88-L108)

## 5. 合并前要处理的实现问题

1. **正式入口依赖了关闭的训练模块。** 在本地 V2 的 `omni` 环境，加载队友 `Solution` 可复现 `ModuleNotFoundError: No module named 'sklearn'`。导入链为 `solution → event_logic → ensemble_fusion → sklearn`。本次仅在队友进程的模块搜索路径末尾加入同机已有的 scikit-learn 1.9.1 所在目录，随后运行原始源码。应把轻量提案数据结构、融合函数和训练端 sklearn 导入拆开。这也让仅用物理规则的提交更容易打包。[导入点](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/participant/pingpang/participant/event_logic.py#L20-L35) · [训练依赖](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/participant/pingpang/participant/ensemble_fusion.py#L9-L14)
2. **默认切镜检测有逐帧全图开销。** 只需要约 48×27 个亮度值，代码却对 1920×1080 RGB 整帧做 float32 转换、范围扫描和灰度运算，最后才抽样。应在原始 uint8 帧先按相同网格取样，再缩放和计算亮度。镜头边界目前只用来切分最后的事件拟合。找球三帧缓冲、整片台框以及前 61 帧取得的轮廓仍可跨镜头。若要求镜头间完全隔离，需要在帧级入口处理缓冲并为新镜头重新估台。[灰度计算](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/participant/pingpang/participant/robustness_p3.py#L192-L204) · [帧级与收尾逻辑](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/participant/pingpang/participant/solution.py#L92-L171)
3. **异常可伪装成无落点。** `safe_call_infer_events` 对任意异常都返回空列表。外层框架有可能记录成功并写出合法空预测。对真正的空片可保留早退，对算法异常应保留视频/镜头定位、异常信息或交给框架标记失败。死球分块发生在已收集整片观测之后，10,500 帧合成测试测量的是事件阶段，无法推导完整视频的内存上限。[异常处理](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/participant/pingpang/participant/robustness_p3.py#L343-L351) · [分块实现](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/participant/pingpang/participant/event_logic.py#L633-L671)
4. **现有发布包会漏文件。** 本地打包与审计脚本各自列出 V2 的 8 个文件。队友分支没有同步修改清单，照旧打包会遗漏 `trajectory_viterbi.py`、`rally_grammar.py` 等导入依赖。选定精简实现后应更新两处清单，在全新工程上解压覆盖包、导入 `Solution` 并走一次公开集入口。[打包清单](dev_pingpang/package_runtime.py) · [审计清单](dev_pingpang/release_audit.py)
5. **部分历史消融难以原样重跑。** `ablation_p0.py` 的 E0 只有空覆盖，启动时读分支当前的最终 JSON。这会继承已经开启的窗口、取整和回合规则。应在每次消融存下完整生效配置及缓存版本。正式入口读取 `inference.json`，`pipeline.yaml` 由单独的 `AtomicPipeline` 使用。比赛入口只把名义 FPS 交给事件函数。若要在回放工作台声称支持变帧率，应显式传递逐帧 PTS。[消融配置](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/eval_cv/ablation_p0.py#L105-L145) · [正式入口](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/participant/pingpang/participant/solution.py#L139-L171) · [插件入口](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/participant/pingpang/participant/pipeline_plugins.py#L173-L201)

**切镜对照如何复现。** 实验保留分支的阈值、台框、直方图、切镜分段和全部模型，只把以下取样放到原亮度函数之前。输入为比赛框架给出的 RGB 帧，后续灰度和归一化沿用原函数。队友版及实验版输出文件的 SHA-256 都是 `c8482e07e69863d85dcd987c80e313e2c56461afc8c3a36e3cbac051f364a6fa`。正式改写可按框架的 uint8 契约确定数值范围，并额外覆盖几乎全黑的帧。[取样实验运行记录](out/branch_review_1510278/sample_first/run_status.json) · [三次运行的哈希与计时](out/branch_review_1510278/comparison.json)

```python
original_luma = ShotBoundaryDetector._downsample_luma

def sample_first(rgb):
    height, width = rgb.shape[:2]
    step_y = max(1, height // 27)
    step_x = max(1, width // 48)
    thumb = rgb[::step_y, ::step_x][:27, :48]
    return original_luma(thumb)

ShotBoundaryDetector._downsample_luma = staticmethod(sample_first)
```

**验证范围。** 在补齐上述本机模块搜索路径后，分支 `eval_cv/` 的 35 个测试全部通过。另检查了本地 `sport-base:v1` 清单列出的全部 29 个镜像层，未找到常规安装的 `site-packages/sklearn/__init__.py` 或 scikit-learn 包元数据。这项静态检查也支持拆出训练依赖。正式镜像启动、TensorRT 引擎构建、比赛 GPU 解码和 4090 实际速度仍待验证。[镜像清单](sport-base_v1/manifest.json) · [分支测试目录](https://github.com/skyo-maker/DGDD/tree/1510278539355ab861dc81fecf70eb220d3e6820/eval_cv)

## 6. 合并顺序与验收

1. **先接离线评测，固定本地 V2。** 存下本地预测、逐视角 TP/FP/FN、真实 FPS 与软件版本。纳入 `folds_25groups.json`、`error_waterfall.py` 和标注工具。折表覆盖 154 段视频、25 个来源组，五折分别有 31、32、32、30、29 段。队列实际有 2,041 条候选来自 151 段，249 条被标为复核重叠样本。余下 `03_003`、`04_006`、`21_004` 可做整段漏标检查。将人工确认标签与自动提示分别保存。[折表](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/eval_cv/folds_25groups.json) · [候选队列](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/eval_cv/event_queue_154.jsonl) · [标注台](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/eval_cv/review_web.py)
2. **移植物理判别，再加同半台规则。** 首批按第 3 节拆入现有参赛区，显式关掉需要新权重的路径，保留同一对 ONNX。每次在锁定公开集核对差分，特别看 `v000037` 消除的误报和 `v000094` 新命中的事件。选型前用来源互斥的人工回合复检。重点补看 `v000066` 开头第 2 帧及 `v000106` 的弱冲量/低置信漏检，避免为了单个公开样例加特例。[剩余错例清单](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/eval_cv/outputs/waterfall_baseline.md)
3. **针对速度分验收候选包。** 先修复切镜热路径、可选依赖和打包清单，再在指定机器测试冷缓存及热缓存。用正常 `run.py` 或 `run_all.sh` 记录各视频成功数、实际推理 FPS、准备/总时长、输出校验和内存。待拿到新速度曲线后，以两版精度差 1.9625 分核算净收益。保留能回退到 V2 的配置。[本地联合入口](participant/run_all.sh)
4. **三维回放单独集成。** 本地 `rally3d` 在稳定化坐标和真实 PTS 上调用 `detect_bounces`，并让人工校订覆盖附近自动触台。可以让队友的算法提供带亚帧时间、像素坐标、分数及筛除原因的候选，供回放时间轴比较。分支默认 3D 插件按台框外接矩形线性映射到台面并设 `z=0`。作品已有的相机标定、透视几何和球路高度继续承担三维重建。接入时逐帧核对坐标逆变换和手工落点优先级。[本地触台模型](rally3d/tracking/events.py) · [本地回放集成](rally3d/pipeline.py) · [分支平面映射](https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/participant/pingpang/participant/pipeline_plugins.py#L141-L170)
