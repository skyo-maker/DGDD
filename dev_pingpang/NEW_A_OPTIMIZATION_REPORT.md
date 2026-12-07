# 新 A 份（2D 感知标定与 TensorRT 8.6.1 底层引擎线）优化成果汇总报告

> **分支**：`feat/new-a-pipeline`
> **依据计划**：`现有识别模型优化分工_新A份（2D感知标定与TRT引擎线）.md`（42 项任务 / P0–P4）
> **当前状态**：除需在云端 **2×RTX 4090 官方 Linux 容器**执行的实机 Profiling、全量 5-Fold 长周期训练与双卡压测外，全部本地工程红线、验证基座、2D 视觉算子、TRT 8.6.1 运行时底座、进阶训练/蒸馏/难例挖掘/校准管线及单元测试均已完成并通过验证。

---

## 一、核心量化成果一览

| 维度 | 对应任务 | 核心成果与量化数据 |
|---|---|---|
| **工程红线与离线门禁** | `NA01`, `NA02`, `NA08` | `.gitattributes` 锁定 LF，`integrity.py --verify` 100% 通过；`package_runtime.py` 强制 0 CRLF + 权重 SHA-256 清单；`trt_cache` 迁出 `output_dir` 至 `/tmp/dgdd_trt_cache`；产出 `COMPLIANCE_WHITELIST.md` |
| **验证基座与数据审计** | `NA06`, `NA07` | 154 段训练视频（25 来源组，0 缺失）严格互斥 5-Fold 划分（`cv_folds_5.json`）+ 15 段公开集 Lockbox 冻结；数据画像（`data_distribution_profile.json`）：球框覆盖率 `87.99%`、720p=140 / 1080p=14 / VFR=68 |
| **ONNX 无损瘦身与合规** | `NA09`, `NA38`, `NA42` | `ball.onnx` 18 个 SE 块无损转 `1×1 Conv2d`，节点 **`624 → 260 (-58.3%)`**，最大绝对误差 **`2.09e-07`**（`<1e-5`）；`table.onnx` 节点 **`82 → 61 (-25.6%)`**；全系 Opset ≤ 17、0 FP64 违规、通过纯卷积 INT8 安全扫描 |
| **Fold 0 实训模型（RTX 5060）** | `NA10`, `NA11`, `NA13`, `NA16` | `768×432` 极性解耦 `TrackNetV5` + R-STR（6 Epoch）：Fold 0 留出集（4,470 帧）**`F1@10px = 0.8068`**（`P=0.8641, R=0.7566`），简化后 **65 节点 (-40.91%)**；4 通道轻量桌面分割（15 Epoch）：**`val_mIoU = 0.7675`**，简化后 **38 节点 (-35.59%)** |
| **2D 感知与球台几何升级** | `NA04`, `NA05`, `NA12`, `NA14`, `NA15`, `NA17`, `NA18`, `NA28–NA32`, `NA36`, `NA37`, `NA40` | 消除首帧全黑初始化；DARK+CoH 亚像素解码误差 `<0.1 px` + `0.20` 低阈 Top-5 + 按需 Flip-TTA；PnLCalib 白线 RANSAC 精修 + 米制单应性 `H`（误差 `<1e-4 m`）+ 动态机位跟踪与稀疏自适应调度（已接入 `solution.py`）+ `Frame2DPerception` 冻结契约与局部光流/网颤/擦边 4×/弱响应寻回 |
| **TRT 8.6.1 引擎与进阶管线** | `NA19–NA24`, `NA25–NA27`, `NA33–NA35`, `NA39`, `NA41` | Zero-Copy Ping-Pong 双流、`ITimingCache`、双卡并发池、敏感层 FP32 精度锁、零 OOM `192×192` 环形 ROI 缓冲、三队列异步微批流水线、CUDA Graph（RTX 5060 实测通过）；BlurBall/MotionPrompt/MedianBg、多教师蒸馏、OHEM 难例挖掘、多任务共享骨干全量就位 |

---

## 二、42 项任务完成状态矩阵（`NA01–NA42`）

- **P0（8 项）**：
  - ✅ 已完成并验证：`NA01`, `NA02`, `NA04`, `NA05`, `NA06`, `NA07`, `NA08`
  - ☁️ 仅待上云跑 4090 实机：`NA03`（本地脚本 `profile_runtime.py` 已写好并跑通本机基线 `profile_baseline.json`）
- **P1（13 项）**：
  - ✅ 代码/算法已落地并单测通过：`NA14`, `NA15`, `NA17`, `NA18`, `NA19`, `NA20`, `NA21`
  - 🟡 已完成首折实训/无损重构/网络代码，待上云全 5 折长周期训练：`NA09`（18 SE 无损重构完成）, `NA10`, `NA11`, `NA12`（13 点 SimCC 网络与损失就绪，待 154 帧 13 点精标）, `NA13`, `NA16`
- **P2（11 项）**：
  - ✅ 算子/内存/框架已落地并单测通过：`NA22`, `NA23`, `NA24`, `NA28`, `NA29`, `NA30`, `NA31`, `NA32`
  - 🟡 模型结构与增强代码就绪，待上云训练：`NA25`, `NA26`, `NA27`
- **P3（8 项）**：
  - ✅ 已落地并验证：`NA33`（多路热图融合）, `NA36`（按需 Flip-TTA）, `NA37`（在线 LAB 域自适应）, `NA38`（`onnxsim` 图优化与合规审计）, `NA39`（CUDA Graph）, `NA40`（自适应稀疏调度，已集成 `solution.py`）
  - 🟡 蒸馏与 OHEM 管线就绪，待上云跑全量二训：`NA34`, `NA35`
- **P4（2 项）**：
  - ✅ 结构与安全门禁已落地并验证：`NA41`（多任务共享骨干）, `NA42`（INT8 算子安全扫描与 `<0.1%` 掉点门禁）

---

## 三、核心改动与新增文件清单

### 1. 运行时核心代码（`participant/pingpang/participant/`）
- `ball_detector.py`：NA04 首帧复制 `[f0, f0, f0]`、NA05 DARK/CoH 亚像素 + `0.20` 低阈 Top-5 (`BallPeak`)、NA36 按需 Flip-TTA
- `table_detector.py`：NA12 4 通道边缘预处理、NA14 PnLCalib RANSAC 精修、NA15 `TableHomography` 米制坐标、NA17 `DynamicTableTracker`、NA18 `select_main_table`、NA37 `OnlineTableDomainAdapter`、NA40 `AdaptiveTableScheduler`
- `local_vision_ops.py`（新增）：`Frame2DPerception` 跨线冻结契约、NA28 SimCC 解码、NA29 抛物线弱响应寻回、NA30 网带微颤、NA31 擦边 4×/过网骤降、NA32 `96×96` 局部光流折返
- `trt_runtime.py`（新增）：NA02 `/tmp` 缓存与 `ITimingCache`、NA19 Zero-Copy Ping-Pong 双流、NA20 GPU 峰值提取、NA21 `AsyncPipelineRunner`、NA22 `DualGpuTrtPool`、NA23 敏感层 FP32 锁、NA24 `RingRoiBuffer`、NA39 `CudaGraphRunner`
- `solution.py`：NA01 离线环境变量锁、NA02 `/tmp` 缓存迁移、NA17/NA24/NA40 集成

### 2. 开发、训练、验证与门禁工具（`dev_pingpang/`）
- 工程与合规：`package_runtime.py`、`COMPLIANCE_WHITELIST.md`、`cv_split.py`、`cv_folds_5.json`、`data_audit.py`、`data_distribution_profile.json`、`profile_runtime.py`、`profile_baseline.json`
- 图优化与量化审计：`onnx_audit_and_sim.py`、`rebuild_ball_se.py`、`verify_fp16_precision.py`、`eval_int8_safety.py`
- 训练与进阶模型：`train_ball_tracknetv5.py`、`train_table_seg_v2.py`、`train_table_13pt_simcc.py`、`train_stage2_simcc.py`、`advanced_ball_models.py`、`distill_ball_student.py`、`ohem_hard_mining.py`、`multitask_shared_backbone.py`
- 自动化测试：`test_new_a_ops.py`

### 3. 本地精简模型产物（`out/`）
- `out/ball_se_conv1x1.onnx`（NA09 无损 SE 重构，260 节点，误差 `2.09e-07`）
- `out/table_seg_fold0/table_seg.onnx`（NA13/16 Fold 0 桌面分割，38 节点，`val_mIoU=0.7675`）
- `out/tracknetv5_fold0/sim/tracknetv5.onnx`（NA10/11 Fold 0 `768×432` TrackNetV5，65 节点，`F1@10px=0.8068`）

---

## 四、回归与门禁验证记录

- `python3 participant/pingpang/integrity.py --verify`：**完整性校验通过**
- `python3 dev_pingpang/test_contract.py`：**`contract checks passed`**
- `pytest -v dev_pingpang/test_new_a_ops.py`：**10 / 10 passed**（含 RTX 5060 GPU CUDA Graph 实测）
- `python3 dev_pingpang/package_runtime.py`：**11 个运行时文件全量 LF + SHA-256 校验通过**

---

## 五、上云（2×RTX 4090 官方容器）一键执行指引

```bash
# 1. 拉取分支并验证完整性
git fetch origin && git checkout feat/new-a-pipeline
python3 participant/pingpang/integrity.py --verify

# 2. NA03: 在 4090 官方容器内产出分段 Profiling 基线
python3 dev_pingpang/profile_runtime.py --max-videos 15

# 3. NA10/NA11: 5-Fold 长周期训练 TrackNetV5 (768x432)
for f in 0 1 2 3 4; do
  python3 dev_pingpang/train_ball_tracknetv5.py --fold $f --width 768 --height 432 --epochs 30 --batch-size 16
done

# 4. NA38 & NA23: 导出简化与 FP16 数值对拍门禁
python3 dev_pingpang/onnx_audit_and_sim.py out/tracknetv5_fold0/tracknetv5.onnx --write-dir out/tracknetv5_fold0/sim
python3 dev_pingpang/verify_fp16_precision.py out/tracknetv5_fold0/sim/tracknetv5.onnx --shape 1 13 432 768

# 5. NA01: 最终打包与断网只读容器验收
python3 dev_pingpang/package_runtime.py
```
