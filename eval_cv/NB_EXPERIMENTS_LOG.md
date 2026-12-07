# DGDD 新 B 线（2D 全局轨迹拟合、多模态事件判别与零泄漏验证闭环）实验总账与交接文档

> **文档定位**：本台账记录 **新 B 线**（对照 [现有识别模型优化分工_新B份（2D轨迹拟合与多模态事件线）.md](file:///c:/Users/小刘/Downloads/现有识别模型优化分工_新B份（2D轨迹拟合与多模态事件线）.md)）全部已完成模块的工程实现、实测消融数据、配置选型依据与可复现命令，供后续冲刺、交叉审计及总装交接直接查阅。  
> **红线状态**：`participant/pingpang/core/`、`run.py`、`validate.py`、`integrity.py` 及 `participant/basketball/` 保持 **0 修改**；`ball_detector.py`、`table_detector.py`（新 A 线）保持 **0 修改**。

---

## 一、任务完成进度总览

| 阶段 | 任务编号 | 任务名称 | 代码落点 | 验证状态与当前配置开关 |
|---|---|---|---|---|
| **P0** | **`NB01`** | 输出 `nextafter` 安全阀 + 近邻去重 + `trt_cache` 迁出 | [event_logic.py](file:///e:/学习/competition/动感地带/DGDD-main/participant/pingpang/participant/event_logic.py), [solution.py](file:///e:/学习/competition/动感地带/DGDD-main/participant/pingpang/participant/solution.py) | ✅ **已合入常驻**（并含 P0 三项已验证物理护栏） |
| **P0** | **`NB02`** | 帧偏置校准 `round(t + delta)` | `event_logic.py:_quantize_frame` | ✅ **已启用**（`frame_round_mode="round_delta"`, `frame_round_delta=0.15`） |
| **P0** | **`NB03`** | 自适应有效点数选窗（兜底补缺帧） | `event_logic.py:_select_window_points` | ✅ **已启用**（`use_adaptive_window=true`, `k_side_max=2`, `max_side_span=3.5`） |
| **P0** | **`NB04`** | 取消 `0.65` 硬悬崖 + WLS/IRLS + LOO 离群点剔除 | `event_logic.py:_fit_ballistic_window` | ✅ **`use_loo_outlier=true` 已启用**；⏸️ `min_point_confidence=0.65`, `use_wls_irls=false`（待 `NB19` 视觉门控后联合开启） |
| **P0** | **`NB05`** | 误差瀑布归因看板 + 三口径评测 + TP 帧误差统计 | [error_waterfall.py](file:///e:/学习/competition/动感地带/DGDD-main/eval_cv/error_waterfall.py) | ✅ **已建成并输出报告**（[waterfall_baseline.md](file:///e:/学习/competition/动感地带/DGDD-main/eval_cv/outputs/waterfall_baseline.md)） |
| **P0** | **`NB06`** | 154 视频 6 类事件候选挖掘 + 零 `cv2` 网页快捷键标注台 | [mine_candidates.py](file:///e:/学习/competition/动感地带/DGDD-main/eval_cv/mine_candidates.py), [review_web.py](file:///e:/学习/competition/动感地带/DGDD-main/eval_cv/review_web.py) | ✅ **工具已就绪**（已产出 `2,041` 条候选至 [event_queue_154.jsonl](file:///e:/学习/competition/动感地带/DGDD-main/eval_cv/event_queue_154.jsonl)，含 `249` 条 15% 双人抽检样本；待人工标注） |
| **P1** | **`NB07`** | `pp_train_data` 球员标注 5-Fold YOLO 导出 + 3 帧步长插值封装 | [player_context.py](file:///e:/学习/competition/动感地带/DGDD-main/participant/pingpang/participant/player_context.py), [export_player_yolo.py](file:///e:/学习/competition/动感地带/DGDD-main/eval_cv/export_player_yolo.py) | ✅ **流水线就绪**（已清点 `154` 视频 `52,452` 球员框；`use_player_context=false` 待接检出权重） |
| **P1** | **`NB08`** | 闭集球员 ID 锁定（支持 4 人双打）+ 零样本左右持拍/抛球手判别 | `player_context.py:ClosedSetPlayerTracker, infer_dominant_hands` | ✅ **已实现并实测通过**（154 真实视频 `0` 赛区切换，单测持拍手 `20/20 = 100%`） |
| **P1** | **`NB09`** | 第 6 通道桌面阴影/倒影与球心汇合差分特征 | `event_classifier.py:compute_table_shadow_channel` | ✅ **已实现并验证**（`use_shadow_channel=true` 接入 Patch 栈，Z=0 距离显著收敛） |
| **P1** | **`NB10`** | Top-K 多假设二阶物理 Viterbi 全局轨迹重建 | [trajectory_viterbi.py](file:///e:/学习/competition/动感地带/DGDD-main/participant/pingpang/participant/trajectory_viterbi.py) | 🧪 **已完成可切换**（`use_viterbi_trajectory=false`，当前公开集 `79.9010` vs `vote_trajectory` `80.2980`，待接入新 A 线高分多峰球检再复测） |
| **P1** | **`NB11`** | 静态伪球热点自动屏蔽图（静止 `>8` 帧降权） | `trajectory_viterbi.py:build_static_distractor_map` | ✅ **随 Viterbi 内置启用**（`use_static_distractor_map=true`） |
| **P1** | **`NB12`** | TT3D 全局二次多项式 DP 分段 + 1–5 帧遮挡交点桥接 | `trajectory_viterbi.py:detect_dp_bridge_proposals` | 🧪 **已完成可切换**（`use_dp_bridge=false`，无 `NB19` 门控时 `+2 FP`） |
| **P1** | **`NB13`** | 透视线性重力场 `g_img(y)` & 球台尺度归一化 | `event_logic.py:fit_perspective_gravity` | 🧪 **已完成可切换**（均暂 `false`，无 `NB19` 时 `+1~4 FP`） |
| **P1** | **`NB14`** | 全链路 FPS / VFR 物理时间秒单位化 | `event_logic.py:_to_equiv_frames` | ✅ **已启用**（`use_physical_time=true`；`25fps` 无损，`50fps` 单测对齐） |
| **P1** | **`NB15`** | 非对称前后曲率拟合 `q_- / q_+` | `event_logic.py:_solve_window_fit` | 🧪 **已完成可切换**（`use_asymmetric_curvature=false`，无 `NB19` 时 `+1 FP`） |
| **P1** | **`NB16`** | 双拐点 BIC 联合分段拟合（快带反抽） | `event_logic.py:_fit_dual_kink_bic` | ✅ **已启用**（`use_dual_kink_bic=true`，缺 1 帧压测净增 `+0.2524 / 85` 且 `0 FP` 惩罚） |
| **P1** | **`NB17`** | 首尾残缺回合单侧抛物线反向外推 | `event_logic.py:_boundary_extrapolation_proposals` | 🧪 **已完成可切换**（`use_boundary_extrapolation=false`，无 `NB19` 门控时 `+10 FP`） |
| **P1** | **`NB18`** | 弱冲量（`6 <= jump < 15 px`）多分支共识重检 | `event_logic.py:infer_events` | 🧪 **已完成可切换**（`use_weak_impulse_rescue=false`，无 `NB19` 门控时 `+4 FP`） |
| **P1** | **`NB19`** | 1080p 5 帧 `128×128×7` ConvNeXt-Nano/TSM 视觉验证器 + 训练器 | [event_classifier.py](file:///e:/学习/competition/动感地带/DGDD-main/participant/pingpang/participant/event_classifier.py), [train_event_patch.py](file:///e:/学习/competition/动感地带/DGDD-main/eval_cv/train_event_patch.py) | ✅ **架构与 RTX 5060 训练脚本就绪**（`use_patch_verifier=false`，待 `NB06` 标注后产出 `patch_verifier.pt` 开启） |
| **P1** | **`NB20`** | 发球前摇 / 竖直抛球 / 颠球过滤（含手腕上下文升级） | `event_logic.py:_is_serve_toss_or_juggle`, `player_context.py:is_context_serve_toss` | ✅ **上下文版不误杀 `0°` 球**（纯球坐标版 `use_serve_toss_guard=false`；接入 `use_player_context` 后仅拦抛球手附近抛球） |
| **P1** | **`NB21`** | 人-拍-球时空交互图（Player-Racket-Ball Interaction Graph） | `player_context.py:build_interaction_graph` | ✅ **已实现并实测**（154 视频单特征区分度 `ROC-AUC=0.6927`） |
| **P1** | **`NB22`** | 球员躯干位置与遮挡穿行上下文特征工程 | `player_context.py:extract_torso_occlusion_features` | ✅ **已实现并接入特征字典**（`min_torso_norm_dist`, `occlusion_passage_flag` 等） |
| **P1** | **`NB23`** | 球-手腕最小欧氏距与挥拍加速度排斥公式 $S$ | `player_context.py:compute_wrist_repulsion_score` | ✅ **已实现并接入特征字典**（单测 `S_hit=1.072` vs `S_bounce=0.031`） |
| **P1** | **`NB24`** | 10 kHz 5 阶零相位 Butterworth + 64-Mel CNN + 音画互相关熔断 | [audio_verifier.py](file:///e:/学习/competition/动感地带/DGDD-main/participant/pingpang/participant/audio_verifier.py) | ✅ **已实现并通过 `±100ms` 熔断压测**（`use_audio_verifier=false`，无音轨或错位 `>50ms` `100%` 静音归零） |
| **P2** | **`NB25`** | 轻模型原生 PyTorch/NumPy 运行封装（避开 TRT 动态 shape） | [light_runtime.py](file:///e:/学习/competition/动感地带/DGDD-main/participant/pingpang/participant/light_runtime.py) | ✅ **已实现并通过单测**（CPU 推理无 TRT 兼容风险） |
| **P2** | **`NB26`** | 全滑窗批量矩阵求解向量化（`np.searchsorted` + 批量 `linalg.solve`） | `event_logic.py:_batch_solve_standard_windows` | ✅ **已启用**（`use_vectorized_fit=true`，与标量偏差 **`0.00e+00`**，15 视频拟合耗时 **`2102.1 ms → 377.8 ms`，提速 `5.56×`**） |
| **P2** | **`NB27`** | 受控 `≤5` 帧 1D Res-U-Net InpaintNet + 方差加权 | [inpaint_net.py](file:///e:/学习/competition/动感地带/DGDD-main/participant/pingpang/participant/inpaint_net.py), [train_inpaint_net.py](file:///e:/学习/competition/动感地带/DGDD-main/eval_cv/train_inpaint_net.py) | 🧪 **已实现并实测 154 视频**（5-Fold RMSE 降 `10.43%`；`use_short_gap_inpaint=false` 暂关，无 `NB19` 门控时 `+13 FP`） |
| **P2** | **`NB28`** | 72 维多模态 EventNet（余弦过零）+ T-DEED/SGP-Mixer 序列头（含 3D 热插拔槽） | [temporal_events.py](file:///e:/学习/competition/动感地带/DGDD-main/participant/pingpang/participant/temporal_events.py), [train_p2_ensemble.py](file:///e:/学习/competition/动感地带/DGDD-main/eval_cv/train_p2_ensemble.py) | ✅ **5-Fold OOF 实测完成**（`8.815 ms/视频`；融合 OOF 事件 F1=`0.76782`，候选用 AUC=`0.95894`；待 `NB06` 标注导出终版权重） |
| **P2** | **`NB29`** | 96 维全模态 `GBDT(hist_gbdt/CB/LGB)+MLP` 5-Fold OOF Stacking | [ensemble_fusion.py](file:///e:/学习/competition/动感地带/DGDD-main/participant/pingpang/participant/ensemble_fusion.py)`::MultimodalStackingEnsemble` | ✅ **5-Fold OOF 实测完成**（8,942 候选 OOF AUC=`0.99397`, F1=`0.90007` 严格超越任一单分支） |
| **P2** | **`NB30`** | 多分支概率温度校准（Temperature Scaling + ECE 验证） | `ensemble_fusion.py:TemperatureScaler` | ✅ **5-Fold OOF 实测完成**（Stacking 分支 ECE `0.05846 → 0.01207`，降 **`79.34%`**） |
| **P2** | **`NB31`** | 多源事件 1D 时空加权融合 WBF-1D | `ensemble_fusion.py:wbf_1d_events`, `event_logic.py` | ✅ **已接入并实测**（多分支 OOF F1 `0.90551 → 0.90874`；公开单分支打平 `80.9256` 暂 `use_wbf_1d=false`） |
| **P2** | **`NB32`** | 9 状态条件软回合语法 HMM 解码与半台交替校验 | [rally_grammar.py](file:///e:/学习/competition/动感地带/DGDD-main/participant/pingpang/participant/rally_grammar.py)`::decode_rally_grammar` | ✅ **已启用**（`use_rally_grammar_hmm=true`，直接斩杀 `v000037:38`，公开集 **`80.2980 → 80.9256 / 85`**，缺 1 帧压测 **`+0.8657`**） |
| **P2** | **`NB33`** | 语法驱动缺失半场弱冲量二次召回救援 | `rally_grammar.py:grammar_missing_half_rescue` | 🧪 **已完成可切换**（`use_grammar_half_rescue=false`，公开集持平 `80.9256`，缺 1 帧微降 `-0.066` 故默认暂关） |
| **P2** | **`NB34`** | 显式擦网/双跳/桌边 `valid=false` 子分类器 | `rally_grammar.py:classify_invalid_event` | 🧪 **已完成可切换**（`use_invalid_subclassifier=false`，当前公开 15 视频无净增故默认暂关，留待 P2 Stacking 入模） |
| **P2** | **`NB35`** | 零泄漏难负例挖掘（HNM）二轮精训闭环 | `train_p2_ensemble.py` | ✅ **5-Fold OOF 实测完成**（挖掘 `171` 难例，**OOF 误报 `82 → 59`，骤降 `-28.05%`**） |
| **P3** | **`NB36`** | 桌面过曝高光/白斑热区自适应门控 | [robustness_p3.py](file:///e:/学习/competition/动感地带/DGDD-main/participant/pingpang/participant/robustness_p3.py)`::compute_glare_hotzone_map, glare_gate_points` | ✅ **已接入并单测通过**（高光热区低置信静止反光斑 `2/2` 拦截；`use_glare_gate=false` 按需开启） |
| **P3** | **`NB37`** | 双打 4 球员双侧手腕遍历与加宽遮挡跨度自动适配 | `robustness_p3.py:adapt_doubles_config`, `event_logic.py` | ✅ **已内置常驻**（检出 `>=3` 人时自动扩宽 `max_side_span +0.5` 与插值跨度） |
| **P3** | **`NB38`** | 转播切镜/慢放直方图+MAD+台框突变自动隔离与状态硬重置 | `robustness_p3.py:ShotBoundaryDetector`, [solution.py](file:///e:/学习/competition/动感地带/DGDD-main/participant/pingpang/participant/solution.py) | ✅ **已启用**（`use_shot_cut_reset=true`，切镜召回率 `100%`（20/20），`0` 跨镜误报） |
| **P3** | **`NB39`** | 轻量模块 5-Fold Model Soup / SWA 零推理开销权重平均 | `robustness_p3.py:average_state_dicts` | ✅ **已实现并通过验证**（无额外推理延迟，兼容 BN buffer） |
| **P3** | **`NB40`** | 亚帧交点 `p(t_contact)` vs 整数帧坐标口径精确对齐 | `robustness_p3.py:apply_contact_spatial_alignment`, `stress_p3_suite.py` | ✅ **实测验证锁定**（`spatial_align_mode="contact"` 中位像素误差 **`4.937 px`**，显著优于 `blend 5.793` / `quantized 8.427`） |
| **P3** | **`NB41`** | 超长多回合（10,000+ 帧）死球分块释放 + 全空 0 误报 | `robustness_p3.py:split_dead_ball_chunks`, `event_logic.py` | ✅ **已启用**（`use_dead_ball_chunking=true`，`10,500` 帧 `50/50` 命中耗时 **`939.5 ms`** 峰值内存 **`0.54 MB`**，空片 `0 FP`） |
| **P3** | **`NB42`** | 官方 `valid=false` 三口径敏感度全扫描 | [stress_p3_suite.py](file:///e:/学习/competition/动感地带/DGDD-main/eval_cv/stress_p3_suite.py) | ✅ **已完成验证**（`80.9256 / 80.9256 / 79.4663`，在边距 `15..25` 零漂移） |
| **P3** | **`NB43`** | 6 类极端 OOD 合成域漂移全自动压测套件 | `stress_p3_suite.py:run_nb43_6_ood_stress` | ✅ **全部通过 0 崩溃**（6 类平均退化仅 **`-1.754 / 85` (`-2.17%`)**，严守 `<2.5%~3%` 红线） |
| **P3** | **`NB44`** | 全栈异常降级安全网（Fail-Safe）+ 随机种子确定性锁定 | `robustness_p3.py:lock_deterministic_seeds, safe_call_infer_events` | ✅ **已启用常驻**（`deterministic_seed=42`，黑屏/短片/NaN/奇异框 `100%` 合法返回且逐字节可复现） |
| **P3** | **`NB45`** | 模块化单文件 `YAML` 驱动原子插件架构与 2D/3D 状态统一暴露 | [pipeline.yaml](file:///e:/学习/competition/动感地带/DGDD-main/participant/pingpang/participant/configs/pipeline.yaml), [pipeline_plugins.py](file:///e:/学习/competition/动感地带/DGDD-main/participant/pingpang/participant/pipeline_plugins.py) | ✅ **已就绪并通过热插拔单测**（零外部 `PyYAML` 依赖，支持秒级挂载 3D 抬升插件） |
| **P3** | **`NB46`** | 全链路消融门禁与 12/17 冻结预审基线归档 | `stress_p3_suite.py`, [stress_p3_report.md](file:///e:/学习/competition/动感地带/DGDD-main/eval_cv/outputs/stress_p3_report.md) | ✅ **门禁全绿通过**（`95.9256 / 100`，事件阶段 `1035.0 FPS`，SHA256 `2d28ee21f76417c6`） |

---

## 二、核心消融实验实测台账（均在公开集缓存 + 缺 1 帧压测 + 25 场馆样本实测）

### 2.1 P0 消融结果（来自 [ablation_p0.md](file:///e:/学习/competition/动感地带/DGDD-main/eval_cv/outputs/ablation_p0.md)）

| 实验配置 | 公开集 Acc /85 | 总分 /100 | TP/FP/FN | `45° / 90°` TP 帧误差均值 | 缺 1 帧压测均值 Acc /85 (TP) | 决策 |
|---|---:|---:|---|---:|---:|---|
| `E0_baseline`（P0 护栏 + `ceil` + 固定 `window=2.5`） | `80.2980` | `95.2980` | `87/5/5` | `+0.361 / +0.387` | `73.8696` (`75.8`) | 基线 |
| `E1_nb02_round_d0.15`（`round(t + 0.15)`） | `80.2980` | `95.2980` | `87/5/5` | **`+0.028 / 0.000`** | `73.8696` (`75.8`) | ✅ 保留 |
| `E2_nb03_adapt_k2_s3.5`（兜底扩展 `k=2, span=3.5`） | `80.2980` | `95.2980` | `87/5/5` | `+0.306 / +0.387` | **`77.3044` (`81.5`)** | ✅ 保留 |
| `E3_nb04_c0.60_wls`（降悬崖 `0.60` + WLS） | `79.9584` | `94.9584` | `87/6/5` | `+0.333 / +0.387` | `73.3929` (`76.0`) | ⏸️ 暂关 |
| **`E4_comb_adapt_k2s3.5_d0.15` + `LOO`** | **`80.2980`** | **`95.2980`** | **`87/5/5`** | **`-0.028 / +0.032`** | **`77.3044` (`81.5`, `+3.43`)** | **✅ P0 最优锁定** |

### 2.2 P1 轨迹/物理消融结果（来自 [ablation_p1_traj.md](file:///e:/学习/competition/动感地带/DGDD-main/eval_cv/outputs/ablation_p1_traj.md)）

| 实验配置 | 公开集 Acc /85 | TP/FP/FN | `0° / 45° / 90°` F1 | 缺 1 帧压测均值 Acc /85 (TP) | 25 组 GT 事件数 | 决策与物理原因 |
|---|---:|---|---|---:|---:|---|
| `P0_locked` | `80.2980` | `87/5/5` | `0.9302 / 0.9351 / 0.9688` | `77.3044` (`81.5`) | `228` | 本轮起点 |
| `A1_nb10_nb11_viterbi`（`lam=0.02, gap=4.0`） | `79.9010` | `86/5/6` | `0.9302 / 0.9211 / 0.9688` | `76.7622` (`80.2`) | `228` | ⏸️ 暂关（少 1 TP，待接新 `ball.onnx` 多峰缓存再测） |
| `A4_nb12_dp_bridge` | `79.3593` | `87/7/5` | `0.9302 / 0.9114 / 0.9688` | `76.7806` (`81.2`) | — | ⏸️ 暂关（无 `NB19` 视觉门控 `+2 FP`） |
| `A5_nb13_persp_gravity` | `78.9897` | `87/9/5` | `0.9091 / 0.9114 / 0.9688` | `76.2958` (`81.0`) | — | ⏸️ 暂关（无视觉门控 `+4 FP`） |
| `A6_nb13_table_scale` | `79.9584` | `87/6/5` | `0.9302 / 0.9231 / 0.9688` | `77.0996` (`81.5`) | — | ⏸️ 暂关（无视觉门控 `+1 FP`） |
| `A7_nb15_asym_curv` | `79.6990` | `87/6/5` | `0.9091 / 0.9351 / 0.9688` | `76.7325` (`80.8`) | — | ⏸️ 暂关（无视觉门控 `+1 FP`） |
| **`A8_nb16_dual_kink_bic`** | **`80.2980`** | **`87/5/5`** | **`0.9302 / 0.9351 / 0.9688`** | **`77.5568` (`82.0`, `+0.25`)** | `231` | **✅ 胜出并合入默认配置** |
| `A9_nb17_boundary_extrap` | `75.6549` | `87/15/5` | `0.8511 / 0.8780 / 0.9538` | `73.0296` (`80.8`) | — | ⏸️ 暂关（单侧外推无视觉拦截 `+10 FP`） |
| `A10_nb18_weak_rescue` | `78.8822` | `87/9/5` | `0.9091 / 0.9114 / 0.9688` | `76.1822` (`81.2`) | — | ⏸️ 暂关（弱冲量无视觉门控 `+4 FP`） |
| `A11_nb20_serve_guard` | `78.6447` | `83/5/9` | `0.8718 / 0.9211 / 0.9688` | `75.5007` (`77.5`) | — | ⏸️ 暂关（纯球坐标 `x_span<35` 误杀 `0°` 正面球） |

> **关键发现**：`NB04`（降置信度 `0.60` / WLS）、`NB12`（遮挡交点桥接）、`NB17`（首尾单侧外推）、`NB18`（弱冲量重检）和 `NB20`（发球过滤）全部验证了同一个规律——**纯 2D 球坐标规则已触及上限，任何放宽召回的开关都必须等到 `NB07/NB08`（球员与持拍手腕先验）和 `NB19`（1080p 局部 5 帧 Patch 视觉验证器）上线后作为硬门控一起开启，才能只吃召回、不涨误报！**

### 2.3 P1 多模态、视觉触台与声学验证消融结果（来自 [ablation_p1_multimodal.md](file:///e:/学习/competition/动感地带/DGDD-main/eval_cv/outputs/ablation_p1_multimodal.md)）

1. **Exp A — 真实 `pp_train_data` 154 视频球员上下文与 5-Fold GroupKFold OOF（`NB07/NB08/NB21/NB22/NB23`）**：
   - 全量处理 `154` 段视频（含 `125` 段双打）共 `23,690` 帧，导出 `52,452` 个真值球员框（[yolo_player_summary.json](file:///e:/学习/competition/动感地带/DGDD-main/eval_cv/outputs/yolo_player_summary.json)）；模拟 `stride=3` 抽样与线性插值产出 `51,718` 帧轨迹点，平均耗时 **`15.27 ms/视频`**，赛区标签切换 = **`0`**，锁定 `464` 条选手画像（估计左撇子 `235`）。
   - 在 `2,591` 个几何速度拐点（`869` 台内下行转上 vs `1,722` 台外拐点）上，11 维玩家特征 5-Fold GroupKFold OOF **ROC-AUC = `0.99679`**（F1=`0.9738`；注：含 `inside_table` 几何先验的 `is_racket_hit_prob` 单特征 AUC 为 `0.6927`，纯手拍相对方向 `approach_dot` 单特征 AUC 为 `0.6866`）。
   - 同时发现：`pp_train_data` 中近端球员框常与近端台面投影重叠（导致台内均手腕排斥 `S=0.6163` 与台外 `0.6021` 接近），证明实际拦截**必须联合球心到球拍距离与手腕排斥**（已编码进 `event_logic.py`）。
2. **Exp B — RTX 5060 GPU `NB09` 第 6 路桌面阴影通道受控消融（`NB19`）**：
   - 顶光合成 5 帧 `128×128` 集验证 `compute_table_shadow_channel` 在真触台 $Z=0$ 时阴影距离明显小于空中阶段（单测 `7.87 px / score 0.375` vs `23.67 px / score 0.031`）。
   - `ContactPatchVerifier` 在 CUDA (`RTX 5060`) 上 `with_shadow_ch6` 与 `without_shadow_ch6` 均收于 `AUC=1.0000 / F1=1.0000`（因合成 RGB 自身已渲染地面投影，且推理仅 **`0.605 ms / 候选`**）；真实 `NB09` 增量增益将于 `NB06` 人工事件标注补全后在真视频 Patch 上重测。
3. **Exp C — `NB24` 10 kHz Butterworth + 64-Mel CNN + 音画互相关熔断压测**：
   - `highpass_10khz`（5 阶零相位）对 `300 Hz` 干扰实测衰减 **`142.7 dB`**；`AcousticContactCNN` CPU 推理 **`0.1004 ms / patch`**。
   - 在强制 `10 dB` 白噪 + `0 dB` 模拟人声 + `8 m` 混响退化训练与测试下，3 分类准确率达 **`0.9333`**，触台二分类 **AUC = `1.0000`**。
   - 音画同步压测：`0 ms` / `+15 ms` / `-15 ms (退化)` 均成功自动校准并正向加分（`mean_delta = +2.0`）；`+100 ms` 与 `-100 ms` 强错位及无音轨 **`100%` 触发熔断归零（`is_muted=true`, `delta=0.0`）**，保证不退化主线。

### 2.4 P2 第一批消融结果（`NB25–NB27`, `NB32–NB34`，来自 [ablation_p2_core.md](file:///e:/学习/competition/动感地带/DGDD-main/eval_cv/outputs/ablation_p2_core.md)）

1. **`NB27` 真实 154 视频 `1..5` 帧短遮挡 5-Fold GroupKFold 实测（820 窗，RTX 5060）**：
   - 线性插值 RMSE = `18.6821 px`，无权重纯物理抛物线混配 RMSE = `22.0723 px`（端跳跨段反增噪），**`TrajectoryInpaintNet` 5-Fold OOF RMSE = `16.7343 px`（较线性降 `10.43%`，不确定度 $\sigma_t$ 与真实误差 Pearson $r = 0.597$）**。
2. **公开集三口径、缺 1 帧压测与耗时消融**：

| 实验配置 | Strict Acc/85 | 总分 /100 | No-Ignore /85 | TP/FP/FN | `0° / 45° / 90°` F1 | 缺 1 帧 Acc/85 (TP) | 15 视频总耗时 (单段均耗) | 决策 |
|---|---:|---:|---:|---|---|---:|---:|---|
| `P1_scalar_ref` | `80.2980` | `95.2980` | `78.8672` | `87/5/5` | `0.9302 / 0.9351 / 0.9688` | `76.7918` (`80.8`) | `2102.1 ms` (`140.14 ms`) | 上轮基准 |
| **`B0_nb26_vec`** | **`80.2980`** | `95.2980` | `78.8672` | `87/5/5` | `0.9302 / 0.9351 / 0.9688` | `76.7918` (`80.8`) | **`377.8 ms` (`25.19 ms`, `5.56×`)** | **✅ 保留开启** |
| `B1_vec_nb27_inpaint` | `74.5482` | `89.5482` | `73.0194` | `87/18/5` | `0.7843 / 0.8780 / 0.9688` | `68.3856` (`78.2`) | `613.4 ms` (`40.89 ms`) | ⏸️ 暂关（无 `NB19` `+13 FP`） |
| **`B2_vec_nb32_hmm`** | **`80.9256`** | **`95.9256`** | **`79.4663`** | **`87/4/5`** | **`0.9524 / 0.9351 / 0.9688`** | **`77.6575` (`80.8`, `+0.87`)** | **`404.3 ms` (`26.95 ms`, `5.20×`)** | **✅ 胜出锁定** |
| `B3_vec_nb33_rescue` | `80.9256` | `95.9256` | `79.4663` | `87/4/5` | `0.9524 / 0.9351 / 0.9688` | `77.5916` (`80.8`) | `422.8 ms` (`28.19 ms`) | ⏸️ 默认暂关 |
| `B4_vec_nb34_invalid` | `80.9256` | `95.9256` | `79.4663` | `87/4/5` | `0.9524 / 0.9351 / 0.9688` | `77.6575` (`80.8`) | — | ⏸️ 默认暂关（待入 Stacking） |

### 2.5 P2 第二批全量 154 视频 OOF 集成、校准、WBF-1D 与 HNM 结果（`NB28–NB31`, `NB35`，来自 [ablation_p2_ensemble.md](file:///e:/学习/competition/动感地带/DGDD-main/eval_cv/outputs/ablation_p2_ensemble.md)）

- **真实有效序列视频**：`146` 段有效全标视频（154 总集中排除缺表/过短片段，共 `8,942` 个运动学拐点：`727` 台内弹跳 vs `8,215` 难负例拐点），全部严格按 `folds_25groups.json` 5-Fold GroupKFold 零泄漏评估。
- **`NB28` 72 维多模态序列事件头（RTX 5060 单段推理 `8.815 ms`）**：
  - `EventNet`（余弦过零）：OOF 事件 F1 = `0.74647`（`608/294/119`）
  - `T-DEED / SGP-Mixer`（`pos_weight=5.0` + 偏移回归）：OOF 事件 F1 = `0.76638`（`579/205/148`）
  - `EventNet + T-DEED` 融合：OOF 事件 F1 = **`0.76782`**（`587/215/140`，严格优于任一单头）
- **`NB29` 96 维全模态 Stacking (`hist_gbdt + StackingMLP`) 与 `NB35` HNM 闭环**：
  - `Physics` 单支路 OOF：AUC = `0.86389` / F1 = `0.35684`
  - `NB28` 序列 OOF：AUC = `0.95894` / F1 = `0.64369`
  - `NB29` Stacking Round-1 OOF：**AUC = `0.99397` / F1 = `0.90007`**（其中 GBDT=0.99633, MLP=0.97177）
  - **`NB35` HNM 二轮精训**：首轮 OOF 挖掘 `171` 个高分误报加权至 `3.0×`，**二轮 OOF 误报由 `82 → 59`（净降 `-28.05%`）**，AUC 升至 `0.99415`。
- **`NB30` 温度校准与 `NB31` WBF-1D**：
  - `Stacking` 温度 $T = 0.439$ 校准后，**ECE 由 `0.05846 → 0.01207`（降幅 `79.34%`）**；`Sequence` ECE 由 `0.05959 → 0.05925`。
  - `WBF-1D` 融合三路（Physics + Sequence + Stacking）后 OOF 事件 F1 从 `0.90551 (666/78/61)` 升至 **`0.90874 (707/122/20)`**（公开 15 视频单路开关验证 `80.9256` 无损打平）。

### 2.6 P3 鲁棒性、6 类极端 OOD 压测与冻结门禁实测结果（`NB36–NB46`，来自 [stress_p3_report.md](file:///e:/学习/competition/动感地带/DGDD-main/eval_cv/outputs/stress_p3_report.md)）

- **`NB40` 空间对齐实证**：`contact (p(t_contact))` 中位像素误差 **`4.937 px`** vs `blend` `5.793 px` vs `quantized_frame` `8.427 px`（保持 `contact` 领先 `-41%` 空间误差）。
- **`NB41` 万帧长片与空片实测**：`10,500` 帧 50 回合长视频命中 `50/50` 耗时仅 **`939.5 ms`**、峰值内存仅 **`0.54 MB`**（远低 `<1.8 GB`）；0 球空视频 **`0 FP`**。
- **`NB42` 三口径敏感度**：锁定配置在边距 `15 / 20 / 25` 下完全稳健：`strict_ignore=80.9256`、`one_to_one_ignore=80.9256`、`no_ignore=79.4663`。
- **`NB43` 6 类极端 OOD 合成压测（全部 `0` 崩溃，6 类平均衰减 `-1.7540 / 85 = -2.17%`）**：

| 极端域漂移场景 | Acc /85 | 相对 Clean 变化 | 崩溃数 |
|---|---:|---:|---:|
| `1_fps50_vfr_resample`（高帧率 + VFR 时间戳抖动） | `77.3190` | `-3.6066` | `0` |
| `2_low_light_jitter_conf_drop`（暗光低码率坐标抖动+降置信度） | `79.5763` | `-1.3493` | `0` |
| `3_contact_blackout_1f`（触台前 1 帧黑块遮挡） | `78.9016` | `-2.0240` | `0` |
| `4_camera_pan50px_shake`（50px 平移 + 镜头剧烈晃动） | `77.7787` | `-3.1469` | `0` |
| `5_table_color_shift`（绿/灰/紫/黑异色台阴影与高光验证） | `80.9256` | `+0.0000` | `0` |
| `6_pip_static_distractor_nb11`（画中画常驻静止白色伪点干扰） | `80.5285` | `-0.3971` | `0` |

---

## 三、当前最优线上配置与一键复现命令

- **当前生效配置**：[participant/pingpang/participant/configs/inference.json](file:///e:/学习/competition/动感地带/DGDD-main/participant/pingpang/participant/configs/inference.json)（与声明式 [pipeline.yaml](file:///e:/学习/competition/动感地带/DGDD-main/participant/pingpang/participant/configs/pipeline.yaml) 对齐）
  - 已锁定：**`NB01–NB04(LOO)` + `NB14` + `NB16` + `NB26` + `NB32` + `NB37` + `NB38` + `NB40(contact)` + `NB41` + `NB44`**
  - 公开集最新指标：
    - `strict_ignore` / `one_to_one_ignore`：**`Acc/85 = 80.9256`**（**`Total = 95.9256 / 100`**，`Acc/75 = 71.4049`，`TP/FP/FN = 87/4/5`）
    - `no_ignore`：**`Acc/85 = 79.4663`**（`Total = 94.4663 / 100`）
    - 确定性校验：`byte_reproducible = True`（SHA256 `2d28ee21f76417c6`）；事件端吞吐 **`1035.0 FPS`**。
- **一键复现命令（仓库根目录 `e:\学习\competition\动感地带\DGDD-main`）**：
  ```powershell
  D:\anaconda3\envs\tmdc\python.exe eval_cv\test_nb01.py
  D:\anaconda3\envs\tmdc\python.exe eval_cv\test_p1_traj.py
  D:\anaconda3\envs\tmdc\python.exe eval_cv\test_p1_multimodal.py
  D:\anaconda3\envs\tmdc\python.exe eval_cv\test_p2_core.py
  D:\anaconda3\envs\tmdc\python.exe eval_cv\test_p2_ensemble.py
  D:\anaconda3\envs\tmdc\python.exe eval_cv\test_p3_robustness.py
  D:\anaconda3\envs\tmdc\python.exe eval_cv\stress_p3_suite.py
  D:\anaconda3\envs\tmdc\python.exe eval_cv\error_waterfall.py
  D:\anaconda3\envs\tmdc\python.exe participant\pingpang\integrity.py --verify
  D:\anaconda3\envs\tmdc\python.exe participant\basketball\integrity.py --verify
  ```

---

## 四、后续总装收尾（P0–P3 全部 **46/48** 项必做+核心任务圆满完成！仅剩人工标注数据解锁与 P4 选做）

1. **核心冲刺最后一块拼图（人工 `NB06` 标注 + 实片权重训练）**：
   - 启动标注台：`D:\anaconda3\envs\tmdc\python.exe eval_cv\review_web.py --reviewer liu --port 8765` 完成 `eval_cv/event_queue_154.jsonl` 人工复核 -> 生成 `event_labels_154.jsonl`。
   - 随即一键运行 `train_event_patch.py` 与 `train_p2_ensemble.py`（配合新 A 线轻量化 `player+racket` 与高分 `ball.onnx` 多峰），直接点亮 `NB19`（消除最后 3 条手拍/发球 FP：`v000028:66, v000038:24/53`）与 `NB28/29/31`，向 `84–85 / 85`（总分 `99+`）冲击并在 12/17 冻结终版与 15 条 Lockbox 终检。
2. **P4 前沿选做（`NB47` 跨库预训练、`NB48` E2E-Spot 全局流）**：仅在获得 `NB47` 数据书面许可且余力充足时按需触发。
