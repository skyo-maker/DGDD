# P2 Sprint 2 OOF Ensemble, Calibration, WBF-1D & HNM Report (`NB28-NB31`, `NB35`)

## 1. `NB28` Real 154-Video 5-Fold GroupKFold Sequence Heads (72-dim -> GPU)

- **Device / Latency**: `cuda`, **`8.815 ms / video`** (`< 5 ms` target)
- **`EventNet` (Cosine Zero-Crossing)**: OOF Event F1 = **`0.74647`** (`608/294/119`)
- **`T-DEED / SGP-Mixer` (5x PosWeight + Offset)**: OOF Event F1 = **`0.76638`** (`579/205/148`)
- **`EventNet + T-DEED` Blend**: OOF Event F1 = **`0.76782`** (`587/215/140`)

## 2. `NB29` 96-Dim 5-Fold OOF Stacking (`GBDT=hist_gbdt + MLP`)

- **Kink Dataset (`154` videos)**: `8942` kinks (`727` bounces vs `8215` hard negs)

| Branch | 5-Fold OOF ROC-AUC | 5-Fold OOF F1 |
|---|---:|---:|
| `Physics` | `0.86389` | `0.35684` |
| `NB28 Sequence` | `0.95894` | `0.64369` |
| `NB29 Stacking (GBDT)` | `0.99633` | — |
| `NB29 Stacking (MLP)` | `0.97177` | — |
| **`NB29 Stacking Blend R1`** | **`0.99397`** | **`0.90007`** |
| **`NB35 Stacking + HNM R2`** | **`0.99415`** | **`0.89916`** |

## 3. `NB30` Temperature Scaling ECE & `NB31` WBF-1D & `NB35` HNM

| Branch | Mean $T$ | ECE Before | ECE After | Reduction |
|---|---:|---:|---:|---:|
| `physics` | `4.176` | `0.26112` | `0.32757` | `-25.45%` |
| `sequence` | `0.97` | `0.05959` | `0.05925` | `0.58%` |
| `stacking` | `0.439` | `0.05846` | `0.01207` | `79.34%` |

- **`NB31` WBF-1D Fusion (154 OOF)**: Stacking F1=`0.90551` (`666/78/61`) vs WBF-1D F1=`0.90874` (`707/122/20`)
- **`NB31` Public Single-Branch Check**: `WBF off=80.9256` vs `on=80.9256`
- **`NB35` HNM Round-2**: mined `171` hard negs -> **OOF FP: `82 -> 59` (`-28.05%`)**, F1: `0.90007 -> 0.89916`
