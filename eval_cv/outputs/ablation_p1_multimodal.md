# P1 Multimodal Ablation Report (`NB07-NB09`, `NB19`, `NB21-NB24`)

## Exp A: Real `pp_train_data` 154 Videos (`NB07/NB08/NB21/NB22/NB23`, 5-Fold GroupKFold OOF)

- **Videos / Frames**: `154` videos (`125` doubles), `23690` frames
- **3-Frame Stride Interpolation**: `51718` track-frame boxes (`15.27 ms/video`, `0` court-side switches)
- **Handedness profiles locked**: `464` (`235` left-dominant estimated)
- **Kinematic Kinks Mined (zero leakage)**: `2591` (`869` in-table downward-upward vs `1722` outside-table)
- **5-Fold GroupKFold OOF AUC (11 player-context features)**: **`0.99679`** (F1=`0.9738`)
- **Mean `NB23` Wrist Repulsion `S`**: in-table=`0.6163` vs outside-table=`0.6021`

| Single Feature | OOF \|ROC-AUC\| |
|---|---:|
| `is_racket_hit_prob` | `0.6927` |
| `approach_dot` | `0.6866` |
| `in_torso_bbox` | `0.5583` |
| `occlusion_passage_flag` | `0.5568` |
| `ball_to_racket_dist_norm` | `0.5406` |
| `min_toss_wrist_norm_dist` | `0.5404` |
| `wrist_swing_accel_norm` | `0.5332` |
| `min_torso_norm_dist` | `0.5318` |
| `min_wrist_norm_dist` | `0.5053` |
| `wrist_repulsion_score` | `0.5045` |
| `torso_overlap_ratio` | `0.5036` |

## Exp B: GPU Controlled Ablation of `NB09` Shadow Convergence Channel in `NB19` `ContactPatchVerifier`

| Variant | Device | Val ROC-AUC | Val F1 | Val Latency (ms/cand) |
|---|---|---:|---:|---:|
| `without_shadow_ch6` | `cuda` | `1.0` | `1.0` | `0.891` |
| `with_shadow_ch6` | `cuda` | `1.0` | `1.0` | `0.605` |

## Exp C: `NB24` 10 kHz Butterworth + 64-Mel `AcousticContactCNN` + Desync Mute Stress

- **CPU Inference**: `0.1004 ms / patch` (`12.05 ms / 120 patches`)
- **3-Class Acc (Clean / Degraded 10dB+0dB+8m)**: `0.7083` / `0.9333` (Degraded Bounce AUC=`1.0`)

| Sync Scenario | Muted | Reason | Est Offset (ms) | Mean Delta |
|---|---|---|---:|---:|
| `sync_0ms_clean` | `False` | `synced` | `5.0` | `2.0` |
| `sync_plus15ms_clean` | `False` | `synced` | `20.0` | `2.0` |
| `sync_minus15ms_degraded` | `False` | `synced` | `3.0` | `2.0` |
| `desync_plus100ms` | `True` | `desync_exceeds_50ms` | `105.0` | `0.0` |
| `desync_minus100ms` | `True` | `desync_exceeds_50ms` | `-95.0` | `0.0` |
