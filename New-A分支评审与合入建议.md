# New A 分支评审与合入建议（乒乓球主赛题，85+15）

评审日期为 2026-12-11。对照版本是本地 V2 `4b0a994` 和队友分支 `feat/new-a-pipeline` 的 `0aa2b7f`。文中“精度分”均以 85 分为满分，FPS 均为实测值。[队友提交][commit] · [分支原始报告][author]

**建议先合入数据分折、发布校验和回归测试，比赛默认版暂留 V2 的球轨迹算法。** 在相同的 15 段公开视频上，从 V2 换到 New A 默认版，吞吐从 **35.2 提高到 44.5 FPS**，有效触台命中从 **86 减至 83**，精度从 **78.9631 降至 77.5244**。若正式评测也出现同样的精度差，New A 的速度分须比 V2 高 **超过 1.4387 分**，总分才能反超。对于作品展示，白线精修和台面坐标转换值得先接入三维回放，在有人工四角的片段上检验。

| 并入位置 | 建议 | 取舍依据 |
| --- | --- | --- |
| 研发与交付工具，首批 | 接入按来源分组的五折清单、数据画像、打包前完整性检查、压缩包内 LF 与权重 SHA-256 校验，选入相关测试 | 收益是能重现实验、核对交付内容，不依赖隐藏集得分。团队要共用一张折表和一份发布清单 |
| 比赛提交版，首批可拆取 | 单独迁移 TRT 缓存位置，保留原加载器。把临时目录的可写性、冷启动和热启动纳入镜像验收 | 可以减少输出目录占用。分支已在默认入口接入此改动，正式容器构建时间仍需实测 |
| 比赛提交版，候选配置 | 保留 V2 作为对照，将首帧复制、峰值解码、球台跟踪、SE 图重构分别设置实验条件 | 默认组合的速度和精度朝相反方向变化。单项去留见下方交叉实验 |
| 回放工作台 | 用白线 RANSAC 精修已有角点，显示落点的台面米制位置和有符号边界距离 | 这三项有明确的产品用途，能以人工角点或已知台面位置衡量误差 |
| 后续研发 | 两个 Fold 0 新模型、局部补球、翻转推理、13 点标定、双卡和量化继续按实验管理 | 有的已有训练权重，有的只有算子、模型定义或合成测试。各项离比赛入口的距离不同 |

## 1. 队友改了哪些地方

Git 共同祖先为 `6f575ae`。队友在此基础上提交 1 次，改动 **32 个文件，新增 4,468 行、删除 88 行**。按共同祖先比较，可以排除本地随后提交的训练数据。本地工作区另有三维回放和另一条队友分支的评审资料，它们只用于判断整合作品时的接口。[提交差异][commit] · [本地 V2 说明](dev_pingpang/docs/最终方案详解.md)

| 范围 | 文件数 | 实质变化 |
| --- | ---: | --- |
| 乒乓球参赛代码 | 5 | 修改 `ball_detector.py`、`table_detector.py`、`solution.py`，新增 `local_vision_ops.py`、`trt_runtime.py`。主要改动在从视频提取球轨迹和球台几何这一段 |
| `dev_pingpang/` | 22 | 新增分折、数据审计、训练、模型转换、精度检查、单测和说明，扩展覆盖包生成器 |
| `out/` | 3 | 实际提交了球模型 SE 重构版、TrackNetV5 首折球模型、首折球台分割模型三个 ONNX |
| 仓库配置 | 2 | `.gitattributes` 指定常用文本扩展名使用 LF，`.gitignore` 增加训练目录和部分训练产物规则。合入时要保留本地 LFS 与工作台已有规则 |

**比赛入口的真实路径。** `Solution.prepare` 仍调用官方 `core.trt.load_or_build`，以 FP32 加载 V2 的 `weights/ball.onnx` 和 `weights/table.onnx`。每帧仍由单个视觉工作线程处理，片末进行三窗口投票、轨迹拟合并输出落点。分支没有修改 `event_logic.py`、`configs/inference.json`、两个正式权重、篮球实现或受保护的评测框架。因此，三窗口投票、分段物理拟合、已有球台模型和本地三维重建均应归入原作品。[比赛入口][entry] · [投票与事件判别][event]

## 2. 按 85+15 复测默认方案

采用本次确认的精度 85 分、速度 15 分，并沿用本地题面三视角等权规则。每个视角先汇总该视角所有视频的 TP、FP、FN，再算 F1。精度分为 **85 × (F1₀° + F1₄₅° + F1₉₀°) / 3**。按本地评分实现，预测与有效 GT 在 ±1 帧、欧氏距离 ≤50 像素内做一对一匹配，剩余命中忽略点的预测从误报中剔除。仓库题面仍是 75+25，材料中未找到新版 FPS 到 15 分的映射。[本地题面](赛题详情.md) · [匹配实现](out/score_pingpang_public.py) · [分视角汇总](dev_pingpang/experiment_v2.py)

本次从原始视频开始，顺序运行同一套 `run.py` 和本地 CUDA 适配器。机器为 Windows、RTX 5060 Laptop，PyAV 走 CPU 解码，ONNX Runtime CUDA 走 FP32。公开集共 15 段、2,109 帧、92 个有效落点。下表的 FPS 取框架 `performance.infer_fps`，涵盖解码、推理、事件处理和写出，准备时间单列。每个配置测一次，适合看这批视频上的量级和错例。[本地后端适配器](dev_pingpang/run_candidate.py) · [框架计时](participant/pingpang/core/runner.py)

| 参赛实现及球模型 | 输出行 | TP / FP / FN | 精度 / 85 | 准备 / 推理（秒） | 实测 FPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 本地 V2，原模型 | 96 | 86 / 7 / 6 | 78.9631 | 51.0 / 59.9 | 35.2 |
| New A 默认，原模型 | 94 | 83 / 8 / 9 | 77.5244 | 47.7 / 47.3 | 44.5 |
| New A，仅将球模型改为 SE 重构版 | 94 | 83 / 8 / 9 | 77.5244 | 62.7 / 50.3 | 42.0 |
| 本地 V2，仅将球模型改为 SE 重构版 | 96 | 86 / 7 / 6 | 78.9631 | 108.8 / 74.6 | 28.3 |

四次都成功处理 15/15 段，均有 3 条预测命中忽略点，输出校验均为 0 非法、0 近邻重复警告。最后一行在同机另一时段补测，准备时间也明显更长。SE 重构版在两条路径上都保住了事件精度，两次单跑均未观测到 FPS 提升；时段与负载的影响需在同一台正式机交替重复测量。

| 视角（视频数） | V2 的 TP / FP / FN | New A 的 TP / FP / FN | V2 F1 → New A F1 | 哪些事件发生变化 |
| --- | ---: | ---: | ---: | --- |
| 0°（5） | 20 / 3 / 1 | 20 / 2 / 1 | 0.9091 → 0.9302 | `v000010` 第 21 帧误报消失 |
| 45°（7） | 35 / 4 / 3 | 33 / 5 / 5 | 0.9091 → 0.8684 | 漏掉 `v000038` 第 142 帧、`v000066` 第 83 帧两个原有命中，`v000075` 第 24 帧新增误报 |
| 90°（3） | 31 / 0 / 2 | 30 / 1 / 3 | 0.9688 → 0.9375 | `v000106` 第 145 帧位置越过匹配容差，同时增加 1 FP、1 FN |

**一个有区分度的反例。** `v000106` 的 GT 是第 145 帧、坐标 (776.55, 521.37)。V2 报第 146 帧，位置误差 **15.92 px**，两项都在容差内。New A 报第 145 帧，坐标却移到 (834.27, 504.12)，误差 **60.24 px**，这个落点因此失分。用单个理想热图测试出的亚像素精度，很难覆盖真实视频中“最后选中了哪一个峰”的问题。[公开落点标注](participant/pingpang/public_data/gt_public.jsonl) · [分支峰值解码][ball]

**对总分的含义。** 若两版在正式环境都拿满速度分，公开集条件总分分别为 **93.9631** 和 **92.5244**。若 New A 的速度分比 V2 多 1.4387 分，两者约打平。正式结论取决于新速度曲线、比赛服务器吞吐和隐藏集精度。V2 旧报告中的 94.6733 采用 75+25 和 FPS ×4；分支归档的 7.77 FPS 则是 CPUExecutionProvider 在 3 段、419 帧上的视觉推理计时，其脚本未执行完整的收尾和落点评分。两者均未用于本表。[V2 历史报告](dev_pingpang/REPORT_V2.md) · [分支性能记录][profilerec] · [计时脚本][profiler]

## 3. 球轨迹与球台几何的取舍

**交叉实验把这批视频的失分定位到了球轨迹侧。** 在 V2 和 New A 两次使用同一 SE 球模型的运行中，记录每段提交给 `infer_events` 的球轨迹、台框序列、轮廓与参考框。保持事件函数和配置一致，交换两侧输入后重新评分。原配组合的逐行输出均与各自完整视频运行一致。该实验能定位输入变化对公开集的影响，交叉组合没有单独测 FPS。

| 给事件函数的球轨迹 | 给事件函数的球台几何 | 0° / 45° / 90° F1 | 精度 / 85 |
| --- | --- | --- | ---: |
| V2 | V2 | 0.9091 / 0.9091 / 0.9688 | **78.9631** |
| V2 | New A | 0.9091 / 0.9091 / 0.9688 | **78.9631** |
| New A | V2 | 0.9302 / 0.8684 / 0.9375 | **77.5244** |
| New A | New A | 0.9302 / 0.8684 / 0.9375 | **77.5244** |

只换球台几何，两组轨迹的各视角成绩都保持一致。New A 在这 15 段中实际发起 **593 次**台框观测，V2 为 **112 次**，均不计预热。因此建议比赛默认保留较省的固定间隔，动态调度留给真正有平移、变焦和切镜的片段；球侧则把“首帧复制”和“按峰值选点”拆成下一轮各自独立的对照。四组比较已能排除球台几何是本轮精度差的直接来源，尚不能把差值全部归给某一种峰值算法。

| 改动 | 实际工作方式 | 合入判断 |
| --- | --- | --- |
| 首帧复制 | V2 在缓冲中预填两张黑帧。New A 在首张真实图像到达后使用 `[f0, f0, f0]`，尾部仍重复最后一帧。三通道回填原始帧号的逻辑原本已存在 | 小且容易独立验证。建议与 V2 解码配对，关注开头触台及跨视频 reset。公开集主要新增漏检发生在回合中后段，单凭整套结果无法给首帧策略定分 |
| DARK 亚像素与 Top-5 | V2 按连通域热量总和选最多 3 个区域，取加权重心。New A 按局部极大值置信度排序，对 3×3 对数热图做二阶偏移估计，失败时退回 5×5 重心。可保留最多 5 个峰，计算面积、主轴、次轴和方向 | 保留为可切换球定位器。对外发布前按遮挡、双峰和运动模糊分类看事件误差。CPU 端每个峰都求形态矩，正式路径随后只向下游传 `(x,y,conf,mass)`，可把形态计算留给实际消费它的路径 |
| 低置信候选与翻转推理 | 正式 `infer_candidates` 的阈值是 **0.35**。**0.20** 属于另一组接口；正式投票又要求置信度 >0.55，事件拟合要求 ≥0.65。水平翻转融合也有单独方法，默认入口不调用 | 弱球寻回必须配合跨帧证据与下游置信度设计。只改峰值阈值会让许多新增候选在投票时消失。翻转推理需记录触发比例和实际恢复的有效触台 |
| 自适应球台检测 | 默认静态间隔从配置读出为 **20 帧**。已观测到的台框坐标变化超过 6 px 时加密至每 2 帧检测，稳定后逐步恢复。跟踪器以 0.35 权重平滑，变化超过 80 px 重置；初段无框时片末可用全片有效观测估框 | 值得在移动镜头试用。台框丢失时沿用旧框，角点轮廓仍主要取前 61 帧的缩略图。验收要看长时间丢框、切镜后的重捕获和误删触台，尤其是旧框持续时间 |
| 白线、单应性、多台选择与 LAB 适应 | 新增以初始四角为先验的边缘条带采样、直线 RANSAC 与交点精修，以及 2.74 m × 1.525 m 台面单应性、多球台选择、桌面颜色先验。当前入口仍使用原有初段颜色轮廓，模型检测仍取最大连通域 | 白线精修优先进入回放；米制坐标适合显示触台位置和距边距离。需要真实人工标定对照。单测中的 <10⁻⁴ m 来自合成角点的正逆变换闭环，并未测出真实视频上的绝对定位误差 |

[球定位实现][ball] · [球台几何与调度][table] · [实际调用关系][entry] · [分支测试][tests]

## 4. 三个 ONNX 应怎样处理

本次直接读取了 Git 提交中的三个二进制和两个正式权重，使用 `onnx.checker.check_model` 检查，并核对输入、输出与节点数。下表的训练指标引自队友报告；本次独立核验的模型结构与落点实验分开列示。[队友实验报告][author] · [固定提交中的产物][models]

| 候选产物 | 已有证据 | 接入条件与建议 |
| --- | --- | --- |
| `out/ball_se_conv1x1.onnx` | 原球模型 624 节点，重构版 260 节点，均为 opset 17、9 通道输入、3 通道概率热图。将 SE 中的矩阵乘法替换成 1×1 卷积并简化图。队友在单个随机输入上报告最大绝对差 2.09×10⁻⁷ | 最容易单独替换。以同一后端逐帧对拍、再比较比赛机 TRT 的准备时间和整片 FPS。节点数少 58.3% 不能按同一比例折算为加速。[重构及数值对拍][se] |
| `out/tracknetv5_fold0/sim/tracknetv5.onnx` | 实物 65 节点、opset 17。由三帧 RGB 加两对正负灰度差组成 13 通道，输入 768×432，输出三帧 **logits**。训练引入遮挡增强与残差细化。队友报告训练 6 轮后首折中间帧 F1@10px 为 0.8068，P/R 为 0.8641/0.7566 | 保留为候选球模型。需要 13 通道预处理、新输入尺寸，以及在解码前做 sigmoid。直接覆盖 `weights/ball.onnx` 会遇到输入形状和阈值语义差异。先按相同留出组对比两模型，再走三视角事件评分。[训练与评估定义][tracktrain] |
| `out/table_seg_fold0/table_seg.onnx` | 已提交文件为 **59 节点**、opset 17。队友报告提到简化后 38 节点，该版本未出现在此次提交的三个产物中。首折报告 mIoU 0.7675。监督掩膜由轴对齐标注框填充成矩形，训练含色相扰动和遮挡 | 可试作轻量球台搜索框。输入需 RGB+Sobel 共 4 通道，输出 192×320；现用模型是 3 通道输入、48×80 输出，检测器将输出按 80、48 换算坐标。替换时必须一起改换算尺度。评估角点与边线需另用真实标注。[掩膜生成与导出][segtrain] · [现有台框后处理][table] |

三个候选均位于 `out/`。分支正式打包清单仍只包含原始 `ball.onnx` 和 `table.onnx`。队友报告另列原球台图从 82 节点简化到 61 节点；默认权重实物为 82 节点。不能把原球台模型的简化实验与首折新分割模型混作同一产物。[打包清单][package]

对每条正式路径仅更换 SE 模型后，公开集输出的**视频、帧号及行序全部一致**。同帧坐标的最大欧氏偏移，V2 为 **0.0322 px 以内**，New A 为 **0.484 px 以内**。这给出了实际比赛视频上“换模型保分”的证据，也说明应按坐标容差和事件成绩验收这一重构。

## 5. 哪些工程和研究工作值得保留

**来源分组和数据画像。** 五折覆盖 154 段视频、25 个来源组，逐组和逐视频均无重复。训练帧 23,690，带球框帧占 87.99%，带台框帧占 94.48%。有 140 段 720p、14 段 1080p，另有 68 段按时间戳间隔差异标为变帧率。折表实际分布如下。Fold 0 全部为 720p，其 4,532 帧扣除每段首尾两个中心窗口后，恰为队友报告的 **4,470** 个球定位验证样本。要外推到比赛的 1080p，尤其需要看第 3、4 折。[分折算法][split] · [五折清单][folds] · [数据画像][audit]

| 折号 | 0 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 留出视频数 | 31 | 29 | 32 | 30 | 32 |
| 其中 1080p | 0 | 0 | 0 | 7 | 7 |

团队已有的 B 线 `Liuchenyi` 也有五折清单。逐视频核对，只有 **43/154** 段的折号相同。A 的 Fold 0 来源组为 11、12、14、19、22；B 的 Fold 0 为 09、11、12、16、18。若串联两线训练或评估，须以来源组名单对齐，否则下游的“留出组”可能已被上游模型看过。分支也把 15 段公开集列为 lockbox；本地 V2 已用它选过方案，因此这批视频适合做回归，泛化证据要以来源互斥的留出数据补足。[A 折表][folds] · [B 折表][bfolds] · [已有 B 线评审](Liuchenyi分支评审与合并建议.md)

**发布工具。** 打包器先运行官方完整性校验，再按清单写出文本 LF 和权重 SHA-256，并逐项回读。本次在隔离目录成功生成 **11 项、46,755,392 字节**的覆盖包，复核两份权重摘要一致、文本中 CRLF 为零。建议合入这部分，同时让 `release_audit.py` 与打包器共用清单；目前审计脚本仍列旧版 8 项。生成摘要能确认打包内容，若要在部署时识别错装的权重，还需将摘要与选定的发布版本比对。`solution.py` 的离线变量使用 `setdefault`，已存在的环境值优先；以断网容器启动结果核验最终镜像。[分支打包器][package] · [本地发布审计](dev_pingpang/release_audit.py)

**TRT 运行时。** 分支提供计时缓存、动态批量、设备缓冲、双流、双卡轮询、微批队列、GPU 峰提取和 CUDA Graph 等实现。现用入口只引入缓存目录函数与 ROI 缓冲；ROI 缓冲被创建、清空，但逐帧路径未调用 `push_crop`。实验执行器每次推理持锁并同步 stream，返回可复用的输出缓冲，GPU 峰提取循环中也有多次 `.item()` 同步。若要接入，先解决输入就绪、输出所有权和并发调度，再用官方 TRT 8.6.1、2×4090 量真实重叠时间与显存峰值。现有单测用简单算子验证 CUDA Graph，双卡吞吐和完整比赛模型的收益仍待测量。[TRT 执行器][trt] · [正式入口][entry] · [测试范围][tests]

**精度检查与量化。** ONNX 审计能提前发现部分 opset、FP64 和图结构问题。FP16 检查脚本在 CPUExecutionProvider 上运行 FP32 图，对输入和输出做半精度舍入；INT8 工具扫描禁用算子，并对调用方传入的两个指标比较差值。它们适合开发早筛。真正启用半精度或量化，仍应使用实际构建的 TRT 引擎、代表性视频、逐视角 F1 和真实 FPS 验收。[FP16 检查][fp16] · [INT8 筛选][int8]

**局部视觉和训练原型。** 弱响应补球、网带振动、擦边与过网速度变化、局部光流折返、SimCC 精修都可为疑难落点提供辅助证据。当前正式入口没有生产或消费完整的 `Frame2DPerception`。13 点 SimCC、二阶段球心精修、多教师蒸馏、难例挖掘、运动模糊模型、共享骨干等已有网络、损失或辅助函数；其中 13 点脚本的命令入口支持导出 smoke 模型，仍缺人工 13 点标注和可验收的正式权重。可先在研发工具中记录候选和触发原因，逐项核对救回的触台和引入的误报。[局部视觉算子][localops] · [13 点模型][simcc] · [研发代码目录][dev]

## 6. 并入作品的顺序与验收

1. **先合研发与交付工具。** 统一 A/B 折表版本、权重清单、实际生效配置和代码提交。用固定的 V2 输出验证计分，逐视角保留 TP/FP/FN；把本地历史的 75 分系数、FPS ×4 与本轮 85+15 结果明确区分。
2. **比赛版本逐项试装。** 每次只换一种输入、解码器、台框策略或权重。对上述五个变化视频检查帧号、坐标与匹配，再在来源互斥的数据上验收。若接 B 线事件判别，需对新组合重跑全套视频；B 线的收益是此前使用其自身输入和配置得出的，不能直接加到 A 的成绩上。
3. **上正式机再选速度配置。** 用相同容器分别跑基线和候选，保留冷缓存构建时间、热缓存全片 FPS、显存、15 段成功数和输出校验。在新版速度曲线明确后，以实际速度分差和精度分差之和决定提交。分支里用于开发的多个引擎、训练模块及替代模型可独立保存在研发仓库。
4. **三维回放先试角点精修。** 本地 `rally3d` 已有球台搜索、边线拟合、相机模型与人工标定。先将 A 的白线精修作为已有四角的一步可选操作，记录人工点误差和重投影误差，再启用落点距边显示。A 的第一米制轴沿台长，工作台的世界 X 轴沿台宽，接入时须对齐角点顺序、轴向和图像尺度。A 将球网上沿点投影到台面，若要恢复网上沿高度，需用工作台的三维相机模型处理。保留人工角点优先及原相机重建流程。[A 台面坐标定义][table] · [工作台球台估计](rally3d/geometry/table.py) · [工作台坐标系](rally3d/geometry/camera.py)

## 附录：复核方法和验证边界

Git 范围可以用 `git merge-base 6f575ae 0aa2b7f` 和 `git diff --stat 6f575ae...0aa2b7f` 重算。在分支源码副本执行以下检查。测试需要开发环境的 OpenCV、PyTorch、ONNX、ONNX Runtime 等依赖，临时覆盖包在该副本的 `out/` 生成。

```text
python participant/pingpang/integrity.py --verify
python dev_pingpang/test_contract.py
python dev_pingpang/test_v2.py
python -m pytest -q dev_pingpang/test_new_a_ops.py
python dev_pingpang/package_runtime.py
```

本次接口契约、首尾帧对齐和跨视频重置测试均通过。新增测试 **10/10 通过**，有一条 protobuf 弃用提示。打包成功并通过内置完整性校验。五个 ONNX 实物均通过结构检查。两款首折网络的训练指标来自队友记录，本次未重训。正式 Linux、双 4090、TensorRT 与 GPU 解码组合的吞吐及隐藏测试集成绩仍待验证。[单测文件][tests] · [SE 数值校验][se] · [发布脚本][package]

**复现主表的方式。** 使用有本地 CUDA 适配器依赖的 Python，在独立进程中运行下例，将 `checkout` 分别指定为本地 V2 根目录和固定提交的源码根目录。输入始终取同一份公开集，输出指定为新的目录。复现 SE 两行时仅在适配器的 `load_gpu` 调用前把球模型路径改为分支产物 `out/ball_se_conv1x1.onnx`，球台模型保持该版本的原文件。

```python
from pathlib import Path
import sys

project, checkout, output = (Path(arg).resolve() for arg in sys.argv[1:4])
sys.path.insert(0, str(project / "dev_pingpang"))
import run_candidate as adapter

sys.path.insert(0, str(checkout / "participant/pingpang"))
from participant import solution
assert Path(solution.__file__).resolve().is_relative_to(checkout / "participant/pingpang")
raise SystemExit(adapter.main([
    "--input", str(project / "participant/pingpang/public_data"),
    "--output", str(output),
    "--solution", "participant.solution:Solution", "--decoder", "cpu",
]))
```

精度复算时按 `video_id` 分组读取 `predictions.jsonl`，传给 `dev_pingpang/experiment_v2.py` 的 `score(pred)`，取三个 `by_angle[*].f1` 的均值乘 85。交叉实验记录的是调用事件函数前的输入，逐视频使用 `infer_events(球侧参数[0], *几何侧参数[1:])` 重放。默认两次运行的预测文件 SHA-256 如下，供相同本地后端核对；其他硬件上的浮点结果宜按事件与容差比较。

| 版本 | predictions.jsonl 的 SHA-256 |
| --- | --- |
| 本地 V2 | `1c83900b5143ca3dfa78616b3c6a448b59db4b622ea097ebdebe24edbd63b28e` |
| New A 默认 | `38a34da2a12162183e11c356c7eaecddbe60f1a81486bb1e2c596836493db87a` |

[commit]: https://github.com/skyo-maker/DGDD/commit/0aa2b7f7cc668f7b919f58d3b0ff46664567cc88
[author]: https://github.com/skyo-maker/DGDD/blob/0aa2b7f7cc668f7b919f58d3b0ff46664567cc88/dev_pingpang/NEW_A_OPTIMIZATION_REPORT.md
[entry]: https://github.com/skyo-maker/DGDD/blob/0aa2b7f7cc668f7b919f58d3b0ff46664567cc88/participant/pingpang/participant/solution.py#L24-L118
[event]: https://github.com/skyo-maker/DGDD/blob/0aa2b7f7cc668f7b919f58d3b0ff46664567cc88/participant/pingpang/participant/event_logic.py#L25-L105
[ball]: https://github.com/skyo-maker/DGDD/blob/0aa2b7f7cc668f7b919f58d3b0ff46664567cc88/participant/pingpang/participant/ball_detector.py#L45-L259
[table]: https://github.com/skyo-maker/DGDD/blob/0aa2b7f7cc668f7b919f58d3b0ff46664567cc88/participant/pingpang/participant/table_detector.py
[tests]: https://github.com/skyo-maker/DGDD/blob/0aa2b7f7cc668f7b919f58d3b0ff46664567cc88/dev_pingpang/test_new_a_ops.py
[profilerec]: https://github.com/skyo-maker/DGDD/blob/0aa2b7f7cc668f7b919f58d3b0ff46664567cc88/dev_pingpang/profile_baseline.json
[profiler]: https://github.com/skyo-maker/DGDD/blob/0aa2b7f7cc668f7b919f58d3b0ff46664567cc88/dev_pingpang/profile_runtime.py#L22-L90
[models]: https://github.com/skyo-maker/DGDD/tree/0aa2b7f7cc668f7b919f58d3b0ff46664567cc88/out
[se]: https://github.com/skyo-maker/DGDD/blob/0aa2b7f7cc668f7b919f58d3b0ff46664567cc88/dev_pingpang/rebuild_ball_se.py
[tracktrain]: https://github.com/skyo-maker/DGDD/blob/0aa2b7f7cc668f7b919f58d3b0ff46664567cc88/dev_pingpang/train_ball_tracknetv5.py
[segtrain]: https://github.com/skyo-maker/DGDD/blob/0aa2b7f7cc668f7b919f58d3b0ff46664567cc88/dev_pingpang/train_table_seg_v2.py
[package]: https://github.com/skyo-maker/DGDD/blob/0aa2b7f7cc668f7b919f58d3b0ff46664567cc88/dev_pingpang/package_runtime.py
[split]: https://github.com/skyo-maker/DGDD/blob/0aa2b7f7cc668f7b919f58d3b0ff46664567cc88/dev_pingpang/cv_split.py
[folds]: https://github.com/skyo-maker/DGDD/blob/0aa2b7f7cc668f7b919f58d3b0ff46664567cc88/dev_pingpang/cv_folds_5.json
[audit]: https://github.com/skyo-maker/DGDD/blob/0aa2b7f7cc668f7b919f58d3b0ff46664567cc88/dev_pingpang/data_distribution_profile.json
[bfolds]: https://github.com/skyo-maker/DGDD/blob/1510278539355ab861dc81fecf70eb220d3e6820/eval_cv/folds_25groups.json
[trt]: https://github.com/skyo-maker/DGDD/blob/0aa2b7f7cc668f7b919f58d3b0ff46664567cc88/participant/pingpang/participant/trt_runtime.py
[fp16]: https://github.com/skyo-maker/DGDD/blob/0aa2b7f7cc668f7b919f58d3b0ff46664567cc88/dev_pingpang/verify_fp16_precision.py
[int8]: https://github.com/skyo-maker/DGDD/blob/0aa2b7f7cc668f7b919f58d3b0ff46664567cc88/dev_pingpang/eval_int8_safety.py
[localops]: https://github.com/skyo-maker/DGDD/blob/0aa2b7f7cc668f7b919f58d3b0ff46664567cc88/participant/pingpang/participant/local_vision_ops.py
[simcc]: https://github.com/skyo-maker/DGDD/blob/0aa2b7f7cc668f7b919f58d3b0ff46664567cc88/dev_pingpang/train_table_13pt_simcc.py
[dev]: https://github.com/skyo-maker/DGDD/tree/0aa2b7f7cc668f7b919f58d3b0ff46664567cc88/dev_pingpang
