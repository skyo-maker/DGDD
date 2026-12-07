# P3 Verification, 6-Category OOD Stress & Lockbox Freeze Audit (`NB40`, `NB42`, `NB43`, `NB46`)

## 1. `NB40` Sub-Frame Contact vs Quantized Spatial Alignment

| Mode | Strict Acc/85 | No-Ignore /85 | Mean Median Pixel Err |
|---|---:|---:|---:|
| `contact` | `80.9256` | `79.4663` | `4.937 px` |
| `blend` | `80.9256` | `79.4663` | `5.793 px` |
| `quantized_frame` | `80.9256` | `79.4663` | `8.427 px` |

## 2. `NB42` Three-Mode `valid=false` Sensitivity Sweep

| Variant | `strict_ignore` | `one_to_one_ignore` | `no_ignore` | Cross-Mode Spread |
|---|---:|---:|---:|---:|
| `locked_hmm_margin20` | `80.9256` | `80.9256` | `79.4663` | `1.4593` |
| `margin15` | `80.9256` | `80.9256` | `79.4663` | `1.4593` |
| `margin25` | `80.9256` | `80.9256` | `79.4663` | `1.4593` |
| `hmm_off` | `80.298` | `80.298` | `78.8672` | `1.4308` |

## 3. `NB43` 6-Category Extreme OOD Synthetic Stress Suite

| Scenario | Acc /85 | Delta vs Clean | Crashes |
|---|---:|---:|---:|
| `clean_reference` | `80.9256` | `+0.0000` | `0` |
| `1_fps50_vfr_resample` | `77.319` | `-3.6066` | `0` |
| `2_low_light_jitter_conf_drop` | `79.5763` | `-1.3493` | `0` |
| `3_contact_blackout_1f` | `78.9016` | `-2.0240` | `0` |
| `4_camera_pan50px_shake` | `77.7787` | `-3.1469` | `0` |
| `5_table_color_shift_green_gray_purple_black` | `80.9256` | `+0.0000` | `0` |
| `6_pip_static_distractor_nb11` | `80.5285` | `-0.3971` | `0` |

## 4. `NB46` Freeze & Reproducibility Gate Summary

- **Locked Public Score**: **`strict_ignore = 80.9256 / 85` (`Total = 95.9256 / 100`)**, **`no_ignore = 79.4663 / 85`**
- **Event Stage Throughput (15 videos / 2109 frames)**: `2037.78 ms` (**`1035.0 FPS`**)
- **Deterministic Byte Reproducibility**: `True` (SHA256 `2d28ee21f76417c6`)
