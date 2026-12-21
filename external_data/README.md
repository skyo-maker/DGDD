# 乒乓球外部训练与验证数据

2026-12-15 整理。所有路径相对本目录。原赛题训练集、公开验证集和提交代码保持原样。外部素材仅在本机使用，先核对参赛规则和具体授权再用于提交或发布。

## 建议先用这两套

| 目标 | 入口 | 规模和用法 |
| --- | --- | --- |
| 触台识别 | [训练目录](landing25/train/) · [外部验证目录](landing25/validation/) | OpenTTGames 固定侧视。用 game_4 训练，用 test_2、test_3 验证。三段均为 1920×1080、25 fps，无音频。 |
| 单目三维球路 | [轨迹索引](trajectory3d/index.csv) · [验证压缩包](trajectory3d/impacts_val_noise2.zip) | 发球机实测 XYZ，经 25 Hz 插值和三机位投影。108 条训练、63 条验证、313 条测试。可直接运行项目几何评测。 |
| 转播数据补充 | [落点索引](augsburg/tthq_bounces.csv) · [球路索引](augsburg/ttst_tracks.csv) | TTHQ 和 TTST 只下了标注。可分析二维轨迹、时间及球台特征，不能直接训练 RGB 检测器。 |

## 触台数据的口径

[OSAI / OpenTTGames](https://lab.osai.ai/) 原片是 120 fps。训练和验证各自有 `manifest.json`、`gt_public.jsonl`、`mapping.csv` 和 `videos/`，格式对应本项目 participant/pingpang。按来源视频隔离两个目录。validation 取自作者 test，若用于调参须另留最终测试集。三个片段不能代表所有转播机位，建议另外按赛题公开集的正面、斜面和侧面检查。

| 来源 | 25 fps 帧数 | 人工 bounce | 有同帧二维球心 |
| --- | ---: | ---: | ---: |
| game_4 | 13,150 | 231 | 229 |
| test_2 | 750 | 28 | 28 |
| test_3 | 1,625 | 31 | 31 |

三段原片及输出均完整解码，检查了帧率、逐帧时间和帧数。按时间抽查 104 个原片与输出画面的亮度差，采样帧平均绝对差最大为 1.06 以内（8 位灰度）。项目校验器对 288 条 JSONL 记录报 0 错误、0 警告。见[训练检查](landing25/train/checks.json)和[验证检查](landing25/validation/checks.json)。这些检查不代表人工复核了每个落点。

- 每个输出帧 k 解码原始第 round(k × 120 / 25) 帧。落点时间独立映射为 round(event120 × 25 / 120)，第 0 帧起算。坐标保留触台原帧的球心，未重新定位到最近的采样帧。快速球在对应视频帧上可能有位置差。转换用 H.264 CRF 16。
- 触台由人工标注，球心为模型辅助标注。只把原始 bounce 且球心在图内的记录写入 JSONL。valid 表示有坐标的外部参考，未人工复判赛题的二次弹跳、擦边、遮挡等忽略条件。game_4 的 13048、48022 两个原始帧缺坐标，保留在 mapping.csv，训练时请避免当成负例。其他未标注帧也不能一概视为负例。
- [原始事件索引](openttgames/events120.csv) 汇总 5 个训练包和 7 个测试包，共 1,777 次 bounce，1,761 次有有效球心。12 份 ZIP 含原始标注和掩膜，逐帧球心主要在事件附近。仅上述 3 段有对应原视频。其他素材可按 [原站清单](sources/osai.html) 从 https://lab.osai.ai/datasets/openttgames/data/ 下取同名 MP4。
- [Extended OpenTTGames](https://github.com/moamal01/table_tennis_data/tree/36471a76b969a0340df59258a813bf8214e68e7c) 的 12 份附加 JSON 在 extended/，用于击球、回合结束等辅助监督。按同名原片的 120 fps 帧号对齐，属于同一批素材，不能单独划作新验证集。两个版本均为 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)，要求署名、非商业使用、相同方式共享。见 [原站许可](sources/osai.html) 和 [扩展许可](extended/LICENSE)。

## 三维轨迹和验证

[Achterhold 等，L4DC 2023](https://github.com/EmbodiedVision/tabletennis-spin-impacts) 的[原始下载](https://keeper.mpdl.mpg.de/f/75c1f43a17ae44f38130/?dl=1)存于 impacts/trajectory_data.tgz。Tobuschat 和 Ma 采集，© 2023 Max Planck Gesellschaft，数据使用 [CC BY 4.0](impacts/LICENSE.txt)。[作者说明](sources/archive-metadata.md)和[数据字段](sources/impacts.md)随附。

- 从 lp7.hdf5 读取 334 条，lp9.hdf5 读取另一组发球方向的 150 条测试轨迹。原包中 lp7aug 含增强数据，lp91 至 lp95 已汇总到 lp9，未再次计入。保留作者 split。按序列 ID 分割，禁止把同一轨迹的不同视角分到两侧。
- [处理后的 CSV](trajectory3d/) 每个文件是一条球路。按 frame_indices 相对首帧除以 180 计时，不用接收时间。按[作者常量](sources/data.py.txt)减去台面中心 (0.1325, 1.7425, −0.461) 米，X 沿宽、Y 沿长、Z 向上。逐轴线性插值到 25 Hz。index.csv 记录原测量最大帧间隔，first_up_idx 为作者检测的反弹后首个采样索引，相关坐标只是触台近似。
- t 为秒，x/y/z 为参考米值。side、oblique、back 的 u/v 是用 [TT3D](https://github.com/cogsys-tuebingen/tt3d/tree/f079b7918f94db42956367c806b2f1ae25b7150e/data/evaluation) 相机生成的 1280×720 无噪像素投影，inside 表示在画面内。相机文件见 [cameras.json](trajectory3d/cameras.json)。没有配套真实画面，不能检验检测、遮挡或自动标定。训练单目模型时只喂一个视角的 t、u、v 及允许的相机参数，XYZ 仅作目标。
- 验证 ZIP 使用同一批 63 条验证轨迹，每轴独立加标准差 2 像素的高斯噪声，随机种子 20261215。原始 TT3D 评测数据仍位于 ../out/table_tennis_3d_research/datasets/tt3d_evaluation.zip，可另作 139 条真人对打轨迹的对照。原有 TT4D 小包为模型估计结果，不作三维真值。

在 D:\DGDD 下运行下列命令即可重测。此机 omni 环境有 OpenCV。

```powershell
& "$env:USERPROFILE\Anaconda3\envs\omni\python.exe" -m rally3d.geometry.benchmark external_data/trajectory3d/impacts_val_noise2.zip
```

[本次基线](trajectory3d/rally3d_val.json)按项目现有评测代码计算。先用二维转折估计触台，再拟合单段。误差为有输出轨迹各自的平均三维欧氏误差，再按轨迹取中位或 P90。未解出部分不计入误差，须同时看覆盖率。

| 机位 | 有解轨迹 | 输出帧 / 总帧 | 中位 cm | P90 cm |
| --- | ---: | ---: | ---: | ---: |
| 侧 | 58/63 | 1327/1785 | 52.38 | 60.44 |
| 斜 | 23/63 | 465/1785 | 47.40 | 53.63 |
| 后 | 16/63 | 266/1785 | 44.44 | 57.21 |

发球机与比赛来球分布不同。本结果用于检查跨数据源的表现，后视只解出少量轨迹，不能单看误差中位数判断机位优劣。

## 转播标注

[Kienzle 等，Uplifting Table Tennis](https://github.com/KieDani/UpliftingTableTennis) 的 [TTHQ](https://mediastore.rz.uni-augsburg.de/get/E6idNDRk20/) 和 [TTST](https://mediastore.rz.uni-augsburg.de/get/jprwueaZYd/) 均保留原 ZIP。未确认独立的数据再发行许可。视频权利另计，原作者提供了[视频和剪辑说明](augsburg/video_list.txt)。

- TTHQ 排除 old_10 旧副本。19 份现行标注中，球心标记非零的帧共 9,783 个，包含不可见点。原始关键点 CSV 还有 13 个台面相关点。将连续的 Bounce 合并为一次，保留起止帧，得到 898 个候选，其中 512 个有对应球心，双帧取均值。保留源帧号，不同视频的帧率不一，附加片段和慢动作没有进一步剔除。原始事件不等于完整、有效的比赛触台真值。
- TTST 有 50 条轨迹、1,197 个二维点，另有时间、相机矩阵和旋向等字段。这里没有实测 XYZ。

## 本地重建索引与核对

从项目根目录运行。下列脚本读取已下载的数据，不覆盖项目原始数据。prepare_video.py 会复用已经存在的转码文件。

```powershell
python external_data/prepare_labels.py
python external_data/prepare_video.py
python external_data/check_video.py
& "$env:USERPROFILE\Anaconda3\python.exe" external_data/prepare_3d.py
python external_data/pack_benchmark.py
```

三维转换依赖 h5py、PyYAML 和 NumPy，验证包生成还需要 SciPy。视频脚本使用本机 Python 3.12 及 out/pydeps 下的 PyAV。[SHA-256 清单](checksums.sha256)记录原始包和关键输出。数据文件由本目录的 .gitignore 排除，不随代码提交。
