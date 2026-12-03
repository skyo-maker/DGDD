# 乒乓球落点检测实验记录（2026-09-25）

> **当前版本已更新为 V2**，详见 [REPORT_V2.md](REPORT_V2.md)。完整公开开发集按本地 FPS ×4 换算：**94.67 分**，实测 33.1 FPS；新增训练的球台模型、三窗口投票与正则化轨迹拟合。下文保留为此前版本的历史记录，其总分尚未按本次要求乘 4，不代表当前交付方案。

## 交付范围

正式推理仅修改了 `participant/pingpang/participant/`：`solution.py`、`ball_detector.py`、新增 `event_logic.py`，继续使用工程自带 `weights/ball.onnx`。未修改 `core/`、入口、验证器、篮球代码。权重 SHA-256：`a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543`。本地 `integrity.py --verify` 通过。

本目录是离线实验工具和记录，**不属于提交镜像的运行文件**。`out/` 是本机测试输出，也不属于提交内容。

## 数据审计与划分

`audit.py` 逐条解码训练视频，`audit.json` 保存每个原始解码帧的 PTS tick、time base、帧号和标注统计。154 段、23,690 帧均与标注帧数相符，标注帧号连续；20,846 帧有球框，2,844 帧无球框，1,308 帧无球台框。分辨率：1280×720 119 段、1266×720 21 段、1920×1080 14 段。近似名义帧率：25 FPS 78 段、30 FPS 45 段、60 FPS 24 段，余 7 段约 24/29 FPS；68 段解码 PTS 间隔并不恒定。所有训练抽帧、模型输出与评测都以**原视频解码帧号**为索引，未用 FPS 折算事件帧号。`table_frames.npz` 同时保存训练样本的原帧号映射。

内部检查按场景源目录整组留出 `03/11/20/24`，没有随机拆分相邻帧。公开集只用于参考基线及一次候选版的完整验收，未用于训练权重、人工事件标签或参数网格搜索。

## 事件标注依赖

训练 JSON 只有球、球台、球员等 bbox，**没有已确认的触台时刻或球台四角**。`candidates.py` 从带缺失的球框轨迹生成宽松候选，并每约 20 帧加入一个覆盖检查窗；共 1,949 个待复核窗口，其中运动候选 1,395、覆盖窗 554。`render_review.py` 能生成前后原帧联系图；`review_tool.py` 能逐帧回放、播放整段、修改触台帧与像素位置，记录 `contact/racket/other/uncertain`、遮挡和桌边属性；`review_agreement.py` 统计双人复核一致性。

目前 `review_labels.jsonl` 不存在，**没有人工核验事件真值**。这些自动候选不能作为直接监督标签，也没有把公开 GT 中的 `valid=false` 当负样本。按每窗 15–30 秒估算，单遍复核需约 8–16 小时，双人独立复核约 16–32 小时；整段回放与漏检补标另计。需提供人工标注者或已核验的训练集事件标签，才能训练并严谨评价直接触台事件模型。

标签记录字段：`video_id`、`candidate_id`（整段补标时可为 null）、原始 `frame_id`、原图 `x/y`、`label`、`determinable`、`occluded`、`table_edge`、`reviewer`、`pass_id`。同一原事件以时差 ≤1 帧和距离 ≤50 px 做一致性检查；有歧义必须标为 `uncertain`，不能作为强负样本。

## 算法实验

1. **球定位**：原有三帧 ONNX 权重输入 RGB 归一化 512×288、输出中间帧热图。本次改为先在阈值 0.55 上找连通区域，再取最大积分热图区域的加权中心，保留原图坐标缩放。4 个留出来源的 1,105 个有单球框帧上，20 px 内命中从参考全图质心的 1,063/1,105 提高到 1,088/1,105。无球框帧的输出从 8 变为 11；无球框不等于真阴性，因此不把这项称作误检率。缺少事件真值，触台附近的独立召回尚无法报告。
2. **弱监督事件规则**：使用原帧号的下降/上升转折，允许至多 3 帧短时缺失；缺失峰附近用两侧速度线交点估计帧号，强水平反向用于排除部分挥拍，按时空邻近抑制同一次事件。没有固定 10 帧禁区，也不要求左右交替。规则仅是弱运动先验，不是可靠触台监督模型。`test_contract.py` 检查近邻两次事件、挥拍样例以及 1920×1080、1280×720、1266×720 的边界坐标映射。
3. **球台几何消融**：分别试验了 bbox 回归（`train_table.py`）、轻量分割（`train_table_mask.py`）及颜色/形状候选（`table_color.py`）。整组留出时，回归器在组 11 的 1080p 等效框边最大误差中位数约 280 px；分割器最好轮次总体验证中位约 44 px、P90 约 213 px，组间波动大。颜色方案在多种场地把地板或背景误当球台。**均未接入提交方案**，避免不稳定位误删真实触台。
4. **速度优化**：每帧视觉预处理只做一次；单 GPU 工作线程与下一帧解码、预处理重叠，队列深度为 3，末帧复制窗口排空。优化前后 `predictions.jsonl` 逐字节一致。没有采用动态批量：本机纯模型基准的批量吞吐不高于 batch=1。

没有重新训练球定位网络：上述留出来源已达到 20 px 内 98.5% 的球框定位命中，当前主要瓶颈是触台事件判别；缺少可信事件标签，继续训练直接事件分类器会将伪标签误当真值。原 ONNX 权重来源为比赛工程自带参考实现。

## 公开集验收（本地近似评分）

本机：单张 RTX 5060 8GB，Windows，本地 PyAV CPU 解码、ONNX Runtime CUDA 推理；`run_candidate.py` 仅在离线运行时替换 TensorRT 加载器，比赛 `Solution` 仍使用工程内 TensorRT。完整 FPS 包含解码、算法、尾部处理和写出。两次运行条件可比。

| 版本 | 0° TP/FP/FN/F1 | 45° TP/FP/FN/F1 | 90° TP/FP/FN/F1 | 精度分 | 完整 FPS | 估算总分 |
|---|---|---|---|---:|---:|---:|
| 原参考 `out/pingpang_gpu_ort` | 10/16/11/0.4255 | 28/18/10/0.6667 | 23/9/10/0.7077 | 45.00 | 25.1 | 57.8 |
| 本次 `out/pingpang_threaded` | 8/12/13/0.3902 | 28/15/10/0.6914 | 23/8/10/0.7188 | 45.01 | 48.3 | 69.2 |

本次 15/15 视频成功、2,109 帧、97 条输出、格式错误 0、近邻重复警告 0。速度分按题面“1 FPS=1 分、50 FPS=25 分”的线性关系估算。`out/score_pingpang_public.py` 实现公开时空容差的一对一匹配，但 `valid=false` 的精确忽略规则未经官方确认；因此 F1 与总分是**本地近似值**。0° 的 F1 比参考版本低，是目前最主要的精度损失。

最终源码增加了 GPU 工作线程预热并修正本地后端状态名称；随后又运行首段视频接入检查：125 帧、2 条合法输出、完整 48.5 FPS。该改动不涉及模型、轨迹或事件阈值；全 15 视频的逐字节一致性结论来自预热改动前的两次完整运行。

`diagnose_public.py` 对已匹配事件测得帧号误差中位数在三个视角均为 0，位置误差中位数分别为 5.6、6.4、10.4 px；这进一步指向事件漏判/误判，而非命中事件的坐标映射。典型未解决样例：0° 的 `v000001` 仅 1/6 个有效触台命中，`v000019` 仅 2/6 命中；详细帧号列表在 `public_diagnostics.json`。

未在指定 Linux 镜像、单张 4090、正式 GPU 解码和 TensorRT 引擎上实测；不能声称已达 50 FPS、正式分数或正式平台兼容性。需要该环境做最终验收，且应核对首次 TensorRT 构建耗时与全任务 7,200 秒上限。

## 复现

在已有本地 Python 环境（numpy 1.26.4、OpenCV、PyTorch、PyAV；本机 CUDA ONNX Runtime 由 `out/pydeps_gpu` 提供）从工作区根目录执行：

```powershell
$py = 'C:\Users\ABC\Anaconda3\envs\omni\python.exe'
& $py dev_pingpang\audit.py
& $py dev_pingpang\candidates.py
& $py dev_pingpang\eval_ball.py
& $py dev_pingpang\test_contract.py
& $py dev_pingpang\run_candidate.py
& $py participant\pingpang\integrity.py --verify
```

复核入口：`& $py dev_pingpang\review_tool.py 24_001 --reviewer <name> --pass-id 1`；第二人用不同 reviewer 完成同一批，之后运行 `review_agreement.py`。`review_queue.jsonl` 和 `audit.json` 已生成。

在指定比赛镜像中，将**原工程及本次参赛代码区**放入 `/participant`，按官方入口依次运行单视频接入检查、完整公开集和校验：

```bash
cd /participant/pingpang
python3 scripts/check_solution.py --input public_data --solution participant.solution:Solution --decoder gpu
python3 run.py --input public_data --output /participant/output/pingpang --solution participant.solution:Solution --decoder gpu
python3 integrity.py --verify
```

只需提交 `participant/pingpang/participant/` 中的运行源码及原 `weights/ball.onnx`；本次新增 `event_logic.py`，修改 `solution.py` 与 `ball_detector.py`。该代码区源码与模型约 5.4 MB，不包含任何训练缓存、公开 GT、`out/`、`dev_pingpang/`。篮球参考实现保持原样。

`package_runtime.py` 已生成仅含 5 个必要文件的可审阅覆盖包 `out/pingpang_runtime_overlay.zip`（约 4.8 MB）。它不含本地生成的 `__pycache__`，需解压覆盖到官方原工程对应路径；它不是完整 Docker 镜像，也未被上传平台。
覆盖包 SHA-256：`05219df423d2489648f94992e264bf05dbfed586cc100ff29a567ed8ddd25b60`。

## 已知风险与下一步

- 无人工触台标签，无法训练/评估直接事件分类器及事件附近定位召回；需要人工复核代表性跨视角样本，补查自动候选之外的漏检，并做双人一致性检查。
- 0° 场景中强水平反向有时误删真实触台，且没有稳定的球台几何模型。下一轮应先依据人工标签做误差归因，再判断放宽方向规则或引入软球台约束的净收益。
- 部署端 TensorRT 与 GPU 解码尚未实测；正式提交前须在指定 4090 镜像运行上述入口与完整集，核对速度、显存、状态隔离和输出限制。未自行上传或提交平台作品。
