# 球台、选手与转播动作：来源和 TT4D 样例核验

核验日期为 2026 年 12 月 9 日。以下指标分别注明发布者实验、本次样例测量与建议评测。单目赛事回放所需的几何、姿态和动作标签可由不同来源获得。

## 哪些工作可直接作为原型起点

| 成果 | 可借用的设计 | 解读限制 |
|---|---|---|
| Gossard 等，TT3D，CVPR Workshops 2025 | 球台分割、边线拟合与角点配对；联合拟合焦距和外参；对逐帧标定做时序滤波。人体分支用 RTMPose、MotionBERT 和脚接地约束，将相对骨架放进球台坐标系。[论文与数据](https://cogsys-tuebingen.github.io/tt3d/) · [实现](https://github.com/cogsys-tuebingen/tt3d) | 姿态提升的根部深度会漂移。被台面遮住的远侧脚、跳起或跨步换向时，地面约束可能失效。该库的多机位三维标注用于验证球。 |
| Rahmanian 等，TT4D，ACM Multimedia 2026 | 基于 4DHumans 跟踪两人或四人，使用标准球台校准相机，对整分二维轨迹先做三维提升再切分。输出包含球、旋转预测、骨架/身体参数、相机与分段，可直接做自由视角回放接口。[全文](https://arxiv.org/html/2605.01234v2) · [作者代码](https://github.com/Nimsi123/tt4d) | 发布的 140 多小时来自单目自动重建。论文表 1 从 714,664 个计分切段保留 211,534 个重建片段，占 29.6%；33,137 个运动镜头在标定阶段被排除。这个比例包含清理回合和质量筛查，不能当作对已裁好固定镜头片段的失败率。 |
| Goel 等，4DHumans，ICCV 2023；Zhu 等，MotionBERT，ICCV 2023 | 前者以身体参数化模型和 PHALP 跨帧维持身份，可输出网格；后者从二维关键点序列提升三维相对关节，适合先实现双人骨架回放。[4DHumans](https://github.com/shubham-goel/4D-Humans) · [MotionBERT](https://github.com/Walter0807/MotionBERT) | 人体通用先验不能单独定出世界坐标中的身高、深度和平移。球拍姿态还取决于手腕和拍柄的相对姿态。使用网格需另核 SMPL 许可并注册下载模型。 |
| Kulkarni、Shenoy，CVPR Workshops 2021 | 二维人体关键点加时序卷积可建立不依赖三维重建的动作分类基线。论文在 14 名专业选手、22,111 段、11 种基本技术的采集设置下报告验证准确率 99.37%，单个留出选手最高 98.72%。[论文](https://openaccess.thecvf.com/content/CVPR2021W/CVSports/html/Kulkarni_Table_Tennis_Stroke_Recognition_Using_Two-Dimensional_Human_Pose_Estimation_CVPRW_2021_paper.html) | 这是既有动作片段的训练场景分类。项目中另需检测动作起止、关联击球者，并专门测试职业转播远端选手、长回合及遮挡。 |

TT4D 的独立评估特别适合校准预期。表 3 使用从 TT3D 带三维参考的击球段拼接而成的 TT4DBench，单目输入整分、无额外噪声时，多视角汇总的平均三维球误差为 **17.26 cm**，侧视 12.81 cm、斜视 18.28 cm、后视 20.68 cm。带噪声时，多视角平均为 17.92 cm。表 2 的 2.60 cm 对应合成数据。作者在 92 次带球拍红外反光标志的击球上另报拍面朝向误差 26.4 ± 4.4°、击球时速度误差 0.58 ± 0.40 m/s。把“正手起板”“近台/退台”用于浏览和检索，比从低清远端手腕判断拍面差几度更有据可循。[TT4D 表 2–4 与球拍实验](https://arxiv.org/html/2605.01234v2)

## 数据选择与获取

| 来源 | 任务、标注与规模 | 获取与许可核验 |
|---|---|---|
| TT4D | 转播回合的相机、2D/3D 球、预测旋转、时序边界和多人的骨架/身体参数。对接回放、预训练和检查缺失模式。十回合小包及 57 GB 全量包。 | 小包已实际下载并核验，内容见下表。完整重建需 Linux/NVIDIA、多项外部模型；已发布的结果可在 CPU 上分析。仓库声明默认 CC BY-NC-SA 4.0，第三方模型和原转播各有权利条件。[项目说明](https://github.com/Nimsi123/tt4d) · [样例下载](https://people.eecs.berkeley.edu/~nimsi/tt4d/tt4d_pickles_small.zip) |
| MISTT v2 / ATDT | 24 场世界级转播，28 类正反手细分技术，有击球选手、起始帧和持续时间。保留人工原时间标注及按 YouTube 视频帧率转换的两套版本，可训练动作片段定位与分类。 | 作者仓库可读，YT_json 目录列出 48 个文件（24 对 JSON/TXT），README 提供比赛视频链接及原/转码帧率。按选定视频核对时间边界。根目录未列专门许可证，商用及再分发须另核授权。[论文](https://doi.org/10.1145/3769299) · [标注及下载指引](https://github.com/Leacius/MISTTdataset) |
| Extended OpenTTGames | 固定侧视 1080p、120 fps，原有球心/台面弹跳/擦网，扩展包含单帧击球、正反手/技术、身体倾向、脚接地标签和回合结束原因。可验证击球与脚接地的时间定位。 | 作者提供 5 个训练视频、7 个测试视频的事件 JSON 和视频下载脚本。无法区分接触落在哪一帧时，标注规范选后一帧。扩展标注 CC BY-NC-SA 4.0。[标注规范与代码](https://github.com/moamal01/table_tennis_data) · [论文](https://arxiv.org/abs/2512.19327) |
| T3Set，KDD 2025 | 32 位业余选手、380 轮多球练习、8,655 次击球、7 类技术、8,395 条教练建议。双机 1080p/60 fps、100 Hz 九轴 IMU、语音及文本对齐。适合建立教练提示词表与训练画面动作基线。 | 已核验 Zenodo 数据记录，38 个 .zNN 分卷加主 ZIP，附 README.pdf，数据许可 CC BY-NC-SA 4.0。复现单目工具时，只把一个机位用于推理，其余模态用于监督或复核。作者列出的标签中没有逐帧三维球心。[作者仓库](https://github.com/jima-cs/T3Set) · [数据](https://zenodo.org/records/15516144) |
| TTA，ICME 2026 | Table Tennis Australia，15 段视频、4,878 个精确事件、8 类，支持在不同帧容差下评估击球等事件定位。 | 作者提供帧标签 JSON 和拆帧脚本。Hugging Face 需接受条款，仅限非商业研究、教育，禁止再分发。本次核验说明，未申请访问。[仓库](https://github.com/AugustRushG/MFS) · [数据](https://huggingface.co/datasets/AugustRushG123/tta_event) |
| PingTactics，ACM TOMM 2026 | 职业比赛动作、前后拍联系、位置和得分，可研究连续动作和分区得分关系。 | 作者仓库说明需发邮件索取百度网盘链接和提取码；未获得文件。README 标注项目为 MIT，原比赛影像与数据再利用条款需随实际交付确认。[论文](https://doi.org/10.1145/3788868) · [访问说明](https://github.com/PingTactics/PingTactics) |

## 实测：把官方 TT4D 样例投回图像

下载小包后，用样例的相机和球轨迹逐帧重投影，再与同帧的已检测二维球心比较，检验项目后续可否用统一几何接口回放。压缩包为 5,382,198 字节，SHA-256 为 `877ca33ad2f2a8e23e57f2a69ff02ce572834d8cc0dc5204ddf2c2ca3fe2802b`。下表误差单位为像素，按作者给出的图像坐标计算。FPS 是样例处理后的帧率。十个文件均含内参 K、相机到世界变换、球的两种坐标、分段以及每人形为 (T, 21, 3) 的三维骨架。[小包](https://people.eecs.berkeley.edu/~nimsi/tt4d/tt4d_pickles_small.zip) · [固定版本的数据类型](https://github.com/Nimsi123/tt4d/blob/e675ffd66f0e47ee813c6fda11646a60219e2d0d/src/ttg/types/tt4d.py)

| 源视频 ID | 类型 | FPS | 总帧 | 检出 2D 球帧 | 分段数 | 中位误差 | P90 |
|---|---|---:|---:|---:|---:|---:|---:|
| cfnBqAjJDN0 | 单 | 49.93 | 103 | 91 | 3 | 5.63 | 11.93 |
| DAghGOljfds | 单 | 25.03 | 177 | 140 | 12 | 4.78 | 10.30 |
| WUvaxlO2NNE | 单 | 25.10 | 102 | 81 | 6 | 7.19 | 13.90 |
| ji-QkjJACZI | 双 | 24.86 | 182 | 158 | 11 | 4.96 | 10.38 |
| -jO3dLPOR28 | 单 | 30.00 | 126 | 74 | 7 | 4.37 | 9.81 |
| 32iAEvEyTmw | 单 | 30.00 | 148 | 134 | 9 | 5.59 | 14.86 |
| qn1rfezlaVo | 单 | 25.22 | 114 | 102 | 7 | 7.01 | 23.48 |
| s4MNtSvSysY | 单 | 50.71 | 160 | 149 | 4 | 4.59 | 11.11 |
| _H30JoperoQ | 双 | 25.00 | 96 | 77 | 8 | 3.25 | 6.82 |
| g-BztIeOs2U | 双 | 25.06 | 95 | 67 | 5 | 4.57 | 12.96 |
| **合并全部观测帧** | **7 单、3 双** | | **1,303** | **1,073** | **72** | **4.95** | **12.33** |

总计 1,303 帧的三维球心均为有限值；其中 230 帧没有对应二维球检测，观察覆盖率为 82.35%。在 1,073 个检测帧上，合并平均误差为 6.38 px。230 帧应在回放中展示为推断。采样来自作者筛选后的小包，两种轨迹来自同一套流水线。这一实验检验了格式及二维投影一致性；判断深度精度需要独立三维参考。

下列 NumPy 代码复算单个样例的有效帧误差。按作者仓库说明载入已校验的官方小包对象 `sample`。按帧合并各回合结果后取中位数和第 90 百分位，避免把长短回合等权平均。

```python
import numpy as np

camera_to_world = sample.g_wc
world_points = sample.ball_3d
camera_points = (
    (world_points - camera_to_world[:3, 3]) @ camera_to_world[:3, :3]
)
pixels_h = camera_points @ sample.camera_matrix.T
pixels = pixels_h[:, :2] / pixels_h[:, 2:3]
observed = sample.ball_2d[:, 1] == 1
measured_pixels = sample.ball_2d[:, 2:4]
valid = (
    observed & (camera_points[:, 2] > 0)
    & np.isfinite(pixels).all(axis=1) & np.isfinite(measured_pixels).all(axis=1)
)
error_px = np.linalg.norm(pixels[valid] - measured_pixels[valid], axis=1)
```

## 项目落地时的验证设计

1. **先固定球台坐标**。以地面为 z=0，台面为 z=0.76 m，长 2.74 m、宽 1.525 m、网高出台面 0.1525 m。台面单应只用于接触点和台面区域。透视相机模型在有外参时仍需估计空中球的沿视线深度。四点求单应后，将网柱端点、网线、白边及另取的同镜头帧留作验证；切镜后重标定。相机主点、方形像素、畸变及裁切变换均应有记录。正面近退化视角或角点遮挡时改用已标关键帧和时序线段，仍不稳就显示二维回放。
2. **分开评估世界位置和身体动作**。在图像用人体框及关键点置信度、PCK、身份切换数；在独立参考录像评估骨盆/脚的绝对位置、根相对 MPJPE、击球侧腕误差、可见与遮挡部分别计数。做刚体对齐的 PA-MPJPE 会消除世界方向和平移误差，不能验证脚步位置。双打单列同侧串号；远侧脚被挡时保留上一次可靠脚步估计和状态标记。
3. **动作指导首先验证教练看得见的证据**。球速转折给出候选时间，分别截取双方人体及持拍腕局部，合并全身姿态、球方向和事件上下文。先验证发球、正反手、击球者、回合拍数和落点分区，再扩充技战术类别。用每类 F1、同一容差内一对一匹配的击球 F1、按人/比赛独立切分及失误案例；术语细分需专家复核。旋转、球拍法向和精确关节角度应附来源、深度不确定性和可见性。
