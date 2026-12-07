# 本地模型与数据合规白名单（NA08）

> **对应任务**：`NA08` / `U008`（P0 · 合规审查）
> **红线原则**：严守赛题第 7 条“零外网调用、零外部 API、零运行时隐式下载”红线；所有推理权重必须随提交包本地离线加载，并通过 `package_runtime.py` 的 SHA-256 与离线环境变量（`HF_HUB_OFFLINE=1`、`ULTRALYTICS_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`）强门禁。

## 一、拟用本地模型与开源架构白名单

| 类别 | 模型 / 架构名称 | 来源 / 开源协议 | 训练数据来源 | 离线部署形式 | 合规状态 |
|---|---|---|---|---|---|
| 球检测基线 | `ball.onnx`（官方基线 / NA09 SE 无损重构） | 官方赛题基线 | 官方提供 + `pp_train_data` 微调 | 本地 `.onnx` + `/tmp` TRT 引擎 | ✅ 合规 |
| 球检测主力 | `PolarityTrackNetV5` + R-STR（NA10） | 自研 PyTorch 实现（MIT 风格） | 仅 `pp_train_data`（5-Fold GroupKFold） | 本地 `.onnx`（Opset ≤ 17） | ✅ 合规 |
| 球检测进阶 | `MotionPromptLayer` / `BlurBallHead` / `MedianBgTrackNetV3`（NA25–NA27） | 自研 PyTorch 实现 | 仅 `pp_train_data` + 程序化合成增强 | 本地 `.onnx`（Opset ≤ 17） | ✅ 合规 |
| 球台检测 | `table.onnx` / `LightTableSegNet`（NA16） / 轻量 13 点 SimCC（NA12） | 官方基线 + 自研 PyTorch 实现 | 仅 `pp_train_data` 标注 | 本地 `.onnx`（Opset ≤ 17） | ✅ 合规 |
| 局部精检与光流 | `Stage-2 SimCC` / OpenCV Farneback & DIS 光流（NA28–NA32） | OpenCV (Apache 2.0) + 自研 | `pp_train_data` 局部 ROI | 本地离线算子 / `.onnx` | ✅ 合规 |
| 基础推理依赖 | PyTorch 2.1.2 / TensorRT 8.6.1 / OpenCV / NumPy / SciPy | 官方评测基础镜像自带 | — | 镜像内置，零外网安装 | ✅ 合规 |

## 二、数据集使用与隔离红线

1. **训练集**：仅使用官方下发的 `pp_train_data`（154 段视频，25 个 `source_group`），严格遵循 `dev_pingpang/cv_folds_5.json` 的 5-Fold 来源互斥划分。
2. **公开验证集（Lockbox）**：`participant/pingpang/public_data/`（15 段视频）**严禁参与任何训练、伪标签或超参拟合**，仅作终极盲测。
3. **外部公开数据集**：如需引入外部公开乒乓球数据集（如 TTNet / OpenTTGames 等），**必须先向组委会书面确认并补录本白名单**后再使用；当前版本未使用任何外部数据集。

## 三、运行时离线自查清单

- [x] `solution.py` 顶部强制设置 `HF_HUB_OFFLINE=1`、`ULTRALYTICS_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`
- [x] `trt_cache` 已迁移至 `/tmp/dgdd_trt_cache`，不写入 `output_dir`
- [x] `integrity.py --verify` 通过，未修改任何受保护官方框架文件
- [x] `package_runtime.py` 自动输出 `configs/weights_sha256.json` 并校验 0 CRLF
