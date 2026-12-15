# 弧线 · 乒乓球三维回放工作台

从单目比赛视频生成可以转动视角的标准球台、球路和选手骨架。原片、二维球心、三维位置和触台候选共用一条时间轴，支持逐帧核对和人工校订。所有推理和回放都在本机执行。

默认开启**连续观赛**。球有二维观测但缺少深度时，系统结合前后球路、落点和相机位置估算三维坐标。短时遮挡也可补球。关闭这个开关可逐帧查看原始分段拟合结果，原片上的观测始终按检测或校订结果显示。

## 在本机打开

在项目根目录双击 [start-rally3d.cmd](../start-rally3d.cmd)。首次打开默认进入休斯顿世乒赛女单回合，三份预计算回放直接引用仓库原视频。保留启动窗口即可继续处理其他视频，关闭窗口或按 Ctrl+C 可停止服务。默认地址为 [http://127.0.0.1:8765/](http://127.0.0.1:8765/)。

| 想做什么 | 在工作台中的操作 |
| --- | --- |
| 看清一板球 | 点击时间轴上的触台标记对应的「落点索引」，以 0.25× 或 0.5× 播放。左右方向键逐帧查看当时的原片和三维球心。 |
| 分辨线路和高度 | 在「三维球路」中切换俯视、侧视或自由视角。拖动旋转、滚轮缩放，用图层按钮切换球路、落点和选手。 |
| 看清回球 | 最近 1.25 秒的亮色尾迹会逐渐淡出，保留击球前后的来向。可在「图层」关掉「完整球路」，只看近期轨迹。 |
| 确认某个高度值能否采用 | 打开「质量详情」，对照观赛球心与原拟合 XYZ。紫色点线和时间轴紫色区段表示补全，橙色虚线表示深度敏感。观赛值不宜作为判罚或精确测量依据。 |
| 处理自己的视频 | 点击「处理视频」，选择一个项目片段，或输入本机视频的完整路径。建议先试原速、能看到完整球台的单个回合。 |
| 重新识别球台 | 在「校准与修正」中切到「球台四角」，选边线清楚的一帧，点击「按此帧自动标定并保存」。系统会结合该帧和同一机位的邻帧重算，生成新回放。 |
| 手动修正台角 | 按**近端左 → 近端右 → 远端右 → 远端左**依次点同一帧的台面外角。侧拍时先认出球网，前两个点要在同一条短端线上。 |
| 补球、纠正误触台 | 在「逐帧球心」点球心或移除误检。在「触台事件」定位碰撞帧，再点触台瞬间的球心，或删除误判事件。保存后会生成独立的新回放，原版仍可从视频库打开。 |

场景左上角会提示等待发球、发球准备、回合中、画外回球估算、暂时失去球点、球离开台区或回合可能结束。状态根据画面推断，可能把长遮挡当作结束。长时间缺球或切换镜头会断开轨迹。球台未标定时仍可查原片和二维球点。

### 环境与命令行

已在 Windows、Python 3.12、CPU ONNX Runtime 上跑通。仓库需保留 `participant/pingpang/participant` 的找球、台框模型及检测代码，默认姿态分析还使用 `participant/basketball/participant` 的人体检测器。姿态权重与许可在 [models](models/README.md)。迁移项目时应先取回 Git LFS 管理的比赛视频。

当前电脑可直接用启动脚本。新机器可以在项目根目录创建虚拟环境并安装依赖。

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r rally3d\requirements.txt
.\.venv\Scripts\python -m rally3d serve --open
```

下列命令中的 `python` 指装有这些依赖的解释器。启动器支持用 `RALLY3D_PYTHON` 显式指定路径。浏览器端使用原生 JavaScript 和 Canvas，无需 npm、CDN 或云推理服务。

```powershell
# 从原视频自动检测球、球台和人
python -m rally3d analyze v000038 --title "世乒赛女单复盘"

# 只运行球和场景，减少 CPU 耗时；视频也可使用本地文件路径
python -m rally3d analyze pp_train_data/rallies_videos/03/002.mp4 --no-players

# 如果已经量出四角，可以指定该组点所对应的原始帧
python -m rally3d analyze v000038 --corner-frame 76 --corners 411 628 1024 674 1293 454 822 428

# 显式读取人工框，适合隔离几何误差；默认自动检测不读标注
python -m rally3d analyze pp_train_data/rallies_videos/03/002.mp4 --annotations pp_train_data/annotations/03/002.json

# 从任何内置回放或本机处理结果导出数据；目标文件应为新文件
python -m rally3d export wtt-houston houston-replay.json
```

新回放默认写入 `out/rally3d`。命令行会打印新编号，`serve`、`analyze`、`export` 均支持 `--store` 指定同一个其他目录。原视频就地读取，已保存回放包含重新拟合所需的检测证据。移动整个仓库后，项目视频仍以相对路径定位，更换成内容不同的文件会提示重新解析。

更新后请重启旧服务并刷新页面。旧回放打开时会在内存中补算观赛数据。对原来标定失败的镜头，原视频可用时还会重试自动标定。首次载入可能多等几秒，原文件和手工台角均保留。

## 实拍样例

三个样例都从公开开发集的原视频自动得到，没有输入真实触台时刻或逐帧球框。最后一列在输出固定后与公开有效触台标注做一对一匹配，使用赛题的 ±1 帧、50 原像素容差。该开发集曾用于初赛模型选型。

| 内置回放 | 机位 | 原片帧 | 二维球心帧 | 原拟合帧 | 观赛球路帧 | 其中短时补球 | 触台候选 / 匹配 / 有效标注 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `wtt-houston`，王艺迪对早田希娜 | 斜视 | 197 | 154 | 74 | 159 | 19 | 9 / 6 / 6 |
| `wtt-side`，WTT 女单 | 侧视 | 221 | 220 | 154 | 217 | 3 | 15 / 15 / 15 |
| `wtt-endline`，马龙对薛飞 | 端线 | 125 | 113 | 43 | 106 | 13 | 6 / 6 / 6 |

三段合计 543 帧，原拟合覆盖 271 帧（49.9%），连续观赛显示 482 帧（88.8%）。统计包含发球准备、死球和遮挡时间。观赛覆盖率只反映能看到球的帧数占比，原片没有逐帧三维球心或关节真值。

休斯顿回合启用了姿态模型，原有 107 帧可用脚部接地定位。加上肩髋估算和短时补全，197 帧均可显示至少一名选手的部分骨架。其他两例只分析球路。休斯顿片段多报了 3 个触台，候选仍需结合原片复核。

另在 `03_002、11_002、20_002、24_002` 四段有逐帧框的比赛中，将预测与框中心比较。按画高 720 像素折算，678 个标注帧有 **656 帧误差 ≤10 像素（96.8%）**，分母包含漏检。仍有 3 帧输出偏差超过 50 像素。这组测量用于评估找球，与上表的触台事件匹配和三维恢复覆盖率分别计算。

独立三维验证使用本地 TT3D 测量数据，算法条件、拒绝率和按视角误差请见[整体设计与实验记录](DESIGN.md)。预调研与本工具的实测使用各自的算法和输入条件。[原始预调研](../out/table_tennis_3d_research/调研报告.md)

## 接入智能赛事工具

启动本机服务后，`GET /api/sessions` 返回可选回放及视频目录，`GET /api/sessions/{id}` 返回与命令行导出相同的版本化 JSON。对 `/api/process` 发送包含 `video_id` 或 `path` 的 JSON 可异步解析，随后查询 `GET /api/jobs/{job_id}` 取得结果编号。用 `POST /api/sessions/{id}/refine` 提交 `{"auto_corner_frame":76}` 可按第 76 帧重标定，和手工 `corners` 互斥。服务仅监听本机回环地址。也可以直接在 Python 进程内调用 [extract 与 solve](pipeline.py)。

| 数据字段 | 单位与含义 |
| --- | --- |
| `samples[].frame, t, pts` | 从 0 开始的显示顺序帧号、相对首帧的秒数、原流时间戳。顶层 `time_base` 为时间基分子和分母。同步时优先用逐帧时间。 |
| `u, v, confidence, source` | 原图像素球心、观测分数与来源。缺球置空，手工点和标注分别标记。分数只描述二维观测。 |
| `x, y, z, segment, quality` | 原始分段拟合，单位米，原点在台面中心，X 沿台宽、Y 从近端到远端、Z 向上。未通过拟合时坐标为空。 |
| `samples[].display` | 观赛位置 `{x,y,z,kind,run}` 或空值。只连接同一镜头、同一 `run` 的连续帧。`anchored` 和 `sensitive` 代表接近原拟合的平滑结果，`projected` 表示借助像素估计深度，`bridge` 表示短时缺球或剔除异常点后补球。 |
| `samples[].phase` | 观赛提示，取值为 `waiting`、`serve`、`rally`、`recovery`、`lost`、`outside`、`ended` 或 `uncalibrated`。 |
| `shots[].camera, samples[].reference_to_image` | 标定参考帧的针孔相机和逐帧 2×3 配准矩阵。先用 K、R、translation 投影，再作用该矩阵，即得当前原图像素。`table_corners` 已在当前原图坐标中。 |
| `events[], segments[]` | 触台候选的帧、亚帧秒数、原像素、可用时的台面位置；每个拟合段记录接触锚、重投影残差和模型扰动差异。手动触台的时间取所选帧的 PTS。 |
| `samples[].players[]` | 人框、片段内关联 ID、MediaPipe 顺序的 33 个二维/三维关节、可用时的接地估计。遮挡关节为空，跨片段 ID 不宜直接用作运动员身份。 |
| `samples[].display_players[]` | 可选的观赛骨架。站位 `position` 与关节 `joints3d` 使用同一世界坐标系。来源 `foot`、`torso`、`interpolated` 分别表示接地、肩髋估算、短时插值。ID 仅在当前镜头的观赛轨迹内有效。 |

赛事应用可用 `video_sha256 / shot / frame` 将落点、球路或关节跳回对应原片；`GET /api/sessions/{id}/frame/{frame}.jpg` 取得精确原帧。速度、旋转和击球技术分类还需要独立验证，本版本用于线路和动作回看。

## 复现实验

以下命令从项目根目录执行。若使用本机旧工程附带的解码和推理包，可先在当前 PowerShell 设置 `$env:PYTHONPATH = (Resolve-Path out/pydeps).Path`。已完整安装 requirements 的环境可直接运行。

```powershell
python -m rally3d.tracking.evaluate
python -m rally3d.geometry.benchmark out/table_tennis_3d_research/datasets/tt3d_evaluation.zip
python -m rally3d.validation wtt-houston v000038
python -m rally3d.validation wtt-side v000095
python -m rally3d.validation wtt-endline v000001
python -m rally3d.validation --tables
python -m unittest discover -s tests
python -m unittest rally3d.tracking.test_tracking
# 可选，检查前端帧间插值，需要 Node.js
node --test tests/test_rally_track.mjs
```
