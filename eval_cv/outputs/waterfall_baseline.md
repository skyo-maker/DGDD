# NB05 Error Waterfall Report (Public Set Cached Evaluation)

## 1. Three-Mode `valid=false` Metrics

| Mode | Acc /75 | Acc /85 | Total (+15 FPS) | 0° F1 | 45° F1 | 90° F1 |
|---|---:|---:|---:|---:|---:|---:|
| `strict_ignore` | 71.4049 | **80.9256** | **95.9256** | 0.9524 (20/1/1) | 0.9351 (36/3/2) | 0.9688 (31/0/2) |
| `one_to_one_ignore` | 71.4049 | **80.9256** | **95.9256** | 0.9524 (20/1/1) | 0.9351 (36/3/2) | 0.9688 (31/0/2) |
| `no_ignore` | 70.1173 | **79.4663** | **94.4663** | 0.9302 (20/2/1) | 0.9351 (36/3/2) | 0.9394 (31/2/2) |

## 2. False Negatives Waterfall (Total FN = 5)

| Cause | Count | Items |
|---|---:|---|
| `weak_impulse_or_high_fit_err` | 2 | `v000094 f=79` (45度), `v000106 f=158` (90度) |
| `ball_missing_gap` | 1 | `v000028 f=35` (0度) |
| `boundary_start_end` | 1 | `v000066 f=2` (45度) |
| `low_conf_cliff_0.65` | 1 | `v000106 f=7` (90度) |

## 3. False Positives Waterfall (Total FP = 4)

| Cause | Count | Items |
|---|---:|---|
| `racket_hit_or_serve_toss_visual_needed` | 3 | `v000028 f=66` (0度), `v000038 f=24` (45度), `v000038 f=53` (45度) |
| `near_valid_false_boundary` | 1 | `v000066 f=24` (45度) |

## 4. TP Signed Frame & Pixel Error Distribution (pred - gt)

| Angle | TP | Frame Err Mean | Hist (-1 / 0 / +1) | Pixel Err Median |
|---|---:|---:|---|---:|
| 0度 | 20 | `-0.2500` | `7 / 11 / 2` | 4.74 px |
| 45度 | 36 | `+0.0000` | `1 / 34 / 1` | 5.64 px |
| 90度 | 31 | `+0.0323` | `1 / 28 / 2` | 4.43 px |
