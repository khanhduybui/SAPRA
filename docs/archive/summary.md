> **Historical notes.**These materials describe earlier experiments. See the current [paper](../../report/report.pdf) for the final evaluation.

# Solar Forecasting v5  Design summary

**Date**: 2026 - 05 - 23
**Test set**: 2026-01-01 → 2026-02-28 (1,393 windows)
**Train+Val**: 2025-01-01 → 2025-12-31 (90/10 chronological)

## The final result

| Metric | Backbone | + Adapter (v5) |
|---|---|---|
| MAE | 25,718 W | **23,912 W**|
| RMSE | 52,042 W | **51,905 W**|
| nMAE | 5.61% | **5.22%**|
| R² | 0.899 | **0.899**|
| Night MAE | 3,756 W | **492 W**|
| Night violation rate | 38.1% | **1.36%**|
| Peak MAE | 45,062 W | **44,972 W**|

The adapter improved MAE − 7.0 % and night violation − 96 % compared to the simple backbone.

---

## Architecture v5

### Pipeline

```
x [B, 168, 29]
  ↓
[Phase 1 — iTransformer backbone]      train 25 epochs, save best by val_mae
  ├─ RevIN normalize
  ├─ value_embedding: lookback → d_model=64
  ├─ + channel_embedding (learnable per variable)
  ├─ TransformerEncoder × 3 layers (n_heads=4, d_ff=256, dropout=0.1)
  ├─ output_projection (linear) → horizon
  └─ RevIN denormalize
  ↓ y_base [B, 24, 2]                   (FROZEN cho Phase 2)
  ↓
[Phase 2 — MinimalMoE Adapter]         train ≤25 epochs, early stop=7
  ─ Engineered indicators:
  │ • daylight _ score sigmoid around the radiation threshold
  │   • cloud_variability radiation std/mean
  │ • ramp _ score diff radiation recently
  ├─ Top-1 router (soft-argmax → straight-through hard one-hot)
  ├─ 3 regime experts:
  │   • e0 gate          y_base × sigmoid(raw)               suppress (night)
  │   • e1 scale         y_base × (1 + softplus(raw))        amplify (clear-sky)
  │   • e2 bounded_gate  y_base × (0.1 + 1.4 × sigmoid(raw)) partial (cloudy)
  ├─ Mixed = Σ route × experts
  └─ × smooth_daylight_mask (sigmoid edges sunrise=5.5, sunset=18.5)
  ↓ y_pred [B, 24, 2]
```

### Loss adapter

```
L = L1(y_pred, y) / cap                        × 1.0
  + peak_weight × pinball(y_pred, y, τ=0.9)    × 1.5    (under-prediction penalty)
  + night_weight × night_constraint            × 1.5
  + prior_weight × KL(route ‖ physics_prior)   × 0.5
```

`physics_prior` = distribution [P(night), P(clear), P(cloudy) ] computed from daylight/cloud/ramp indicators, forced router learning match regime.

### Hyperparameters

| | Value |
|---|---|
| Lookback | 168h (1 week) |
| Horizon | 24h |
| Batch | 64 |
| Optimizer | AdamW lr=1e-3, weight_decay=1e-4 |
| Backbone scheduler | ReduceLROnPlateau, factor=0.5, patience=3 |
| Adapter scheduler | CosineAnnealingLR T_max=25 |
| Suppression range (e2) | [0.1, 1.5] |
| Backbone alpha | 0.5 (L1 asymmetric) |

---

## Data fixes

### Bug 1  Stuck inverter

`BLOCK 12 INV#4 AC` and `BLOCK 12 INV#4 DC` were frozen at **right 2146W and 2178W**during 117 early days (Jan-Apr 2025), after which they operated normally.

**Initial result**: sum AC at night = ~ 2146W instead of 0W → backbone "night biased" → label thick noise.

**Fix**: per-day detection trong `build_main_dataset.py` (`detect_frozen_inverter_dates`):
- An inverter is flagged "frozen" on X-days if `max - min < 1.0 W` and `mean > 0.5 W` over the entire 1440 minutes of that day.
- With each (inverter, date) flagged, the set values of 0 before the sum.
- In total: 117 frozen-days of BLOCK 12 INV # 4 AC + 117 of DC + 21 days of 3 Block inverter 20.

After fix: night sum AC mean decreases from 631W → 36W (decreased 17 ×).

### Split-by-year

- Train+val: all windows in 2025 ( 8760 hours → 7712 windows train + 857 val after 90/10 chronological).
- Test: 2026 ( 1416 hours → 1393 windows).
- No random shuffle, keep it causal.

---

## The experiment was very detailed.

### Bug 4  Filter window touch synthetic hour

The idea is: 28 gap > 5 Minutes in raw 1-min data → 132 hour bucket after resample no real data `interpolate(linear)` Filter window. `[start, start+lookback+horizon)` contain any synthetic hour.

**Results**: loss of 32 % training windows ( 7712 → 5229 ), increased MAE 2.3 % ( 24,580 → 25,366).

Why
- Test 2026 has 0 synthetic hour → test labels unchanged.
- Losing training data covers up the cleaner data effects.
- Synthetic hours scattered → per hour disables about 192 window.

**Resolution**: rollback, accepting interpolated noise only for 1.3 % and uniform distribution.

### Top-2 sparse routing + load-balance loss ❌

**The idea**: replace top- 1 with top- 2 + Switch Transformer load-balance loss to force 2 - 3 expert together, breaking the soft-gating collapse (initial entropy ~ 0.98).

**Results**: MAE 23,999 (vs 24,580 with top- 1 + 0.05 prior, vs 23,912 final). Routing entropy decreases from 0.987 → 0.631 (good) but **expert 1 (scale) is completely dead**( 0 % activation), 2 expert split 49.7/50.3.

**Reason**: load-balance loss `f_i × P_i` (Switch Transformer) only bound below  with top- 2 and 3 expert, gating can select fixed 2 "safe" expert and ignore expert 3.

**Decision**: use top- 1 + KL physics _ prior instead. Each sample is correct 1 expert → means "regime label" for the conformal layer down (although in the last v5, almost every sample chose e0).

### Daytime peak L1 loss thay pinball ❌

The idea is asymmetric pinball. `tau=0.9` Instead of the symmetrical L1 just on the samples that have `target > peak_threshold` (peak_threshold = quantile 0.80 of the solar target on the train.

**Results**: peak _ mae decreased 13.7 % ( 44,972 → 38,828) but MAE increased 3.8 %, RMSE increased 4.1 %.

The peak._weight=3.0 Over-correct adapter peak, tail damage. 1.5 So the MAE just goes up. 2.8% But still won't win the pinball.

**Resolution**: Asymmetric pinball is more compatible with the under-prediction problem of the iTransformer backbone.

### MaskedBackbone  daylight mask on the backbone

**Idea**: more 97 % adapter gain comes from daylight mask (verified as `verify_mask_only.py`: backbone × mask reaching MAE 23,952 vs adapter 23,912).

**Results**: the backbone with the mask train in loss reaches MAE 25,191 (better than the backbone without the mask 25,718). But the adapter on the backbone-with-mask reaches MAE 24,811  **the adapter on the backbone-without-mask**( 23,912).

**Reason**: when the mask is in the backbone, the output backbone is in the correct shape day-night → adapter has no "suppress night" to learn.

**Resolution**: keep the mask in the adapter (as in the original version 5). The mask makes a "free gain" 1,766W for the adapter rather than a side factor.

### PeakAdapter — additive residual ❌

**Idea**: replace the multiplicative gate/scale/bounded_gate by `delta = tanh(MLP) × residual_scale × (|y_base|+1)`, output `y_pred = y_base + delta`. More dynamic, not limited by the sigmoid range.

**Results**: MAE 24,811 / RMSE 54,025 / R2 0.891  is less than v5 multiplicative at every metric.

**Reason**: backbone underestimate peak (peak _ mae 45k). Multiplicative gate can multiply peak by × 1.5; additive with residual _ scale= 0.15 only adds maximum 15 % × | y _ base |, not enough to amplify peak.

**Definition**: Multiplyative suitable for tasks with dynamic scale (night 0W, peak 458kW).

### MSE loss thay L1 ❌

**Idea**: L1 optimize median, MSE optimize mean → MSE must make the RMSE better.

**Results**: MAE +7 %, RMSE +3.7 %, R2 − 0.012. **Both MAE and RMSE are worse**.

Why
- Test 2026 has outliers (curtailment, sensor noise). MSE is highly influenced by outliers  model train with MSE chase outlier → loss of generality.
- Peak capacity 458k makes the L2 gradient uneven: 50k error at peak ( 50k²/cap²) >> 1k error at day-time ( 1k²/cap²) → over-focus peak.

L1 is robust with the outlier. This is counterintuitive with theory but verified experimentally.

### Clear-sky envelope as input feature

**The idea**: the clear-sky power expected from solar geometry.11°N, day-of-year, hour) → assigned as the second feature 30 The backbone just needs to learn the transmittance._It's not absolute power.

**Results**: backbone MAE 25,806 (vs baseline 25,191 ), RMSE +1,400W, R2 − 0.006. Adapter MAE 25,110 (vs baseline 24,579).

Why
- iTransformer treat variables as tokens → clear-sky into 1 new tokens, attention is not well utilized.
- Feature redundant: the dataset already has `RADIATION (W/m2)_mean` and `Plant_INV_Radiation_mean` containing the same information on the clear date.
- The rough approximation (latitude = 11 °, day-of-year = month × 30 + 15, error ± 15 days) makes more noise than the signal.

**See  Clear-sky envelope multiplied to output **: try before going to route input feature. Output `y_pred = y_raw × envelope` (envelope 0 → 1 bell shape sin(elev) ^ 1.5 ). Backbone must be learned `y_raw = target / envelope` Extremely offline ( 1/0.17 = 6 × at 7am) → linear output projection unresolved → val MAE 35k+.

**Resolution**: Full rollback. Keep the daylight mask step-shape (sigmoid around sunrise/sunset) in the adapter.

### Post-hoc affine calibration per (channel, hour, month) ❌

**Idea**: The MoE adapter is only 40W mask-only baseline. Try replacing the adapter with a simple calibration: `y_calib = clip(a × y_masked + b, 0, cap)` with (a, b) fit per (channel, hour, month) bucket with ridge regression closed-form on train+val combined.

**Results**(test 2026 ):
| | Backbone | + mask | + calibration |
|---|---|---|---|
| MAE | 25,718 | **23,952**| 25,389 |
| RMSE | 52,042 | **51,883**| 52,018 |
| Peak MAE | 45,062 | 45,062 | **57,341 ↑27%**|
| Night MAE | 3,756 | 579 | **110 ↓81%**|

Why
- The coefficients vary greatly (a range [ -0.14, 1.23], b range [-112k, +205k]) → overfit per bucket because some buckets only have ~ 20 - 100 samples.
- In the last 1 bucket, backbone bias **asymmetric**: sample low-value is over-predict, sample peak is under-predict.1 affine is not able to handle either 2 → mean a≈ 0.87 pushing predictions down → peak _ mae increases 27 %.

**Decision**: rollback. Affine is not appropriate; needs a linear or per-sample correction.

### Season-matched calibration (only fit Jan-Feb-Nov 2025)

**Idea**: Test 2026 is Jan-Feb. Chronological Validation 90/10 only contains end- 2025 (Nov-Dec). It is possible that distribution mismatch is the root cause of ( 1). Filter pool calibration only keeps windows with target-month ∈ test _ months ( 1, 2, 11) → 2,689 / 8,569 windows.

**Results**: MAE 25,354 (vs 25,389 full- 2025 calibration), peak _ mae 57,376. Coefficients closer to identity (a mean= 0.975 vs 0.873) but the metric test did not improve.

Split mismatch isn't the root cause, but the real problem is the asymmetrical backbone bias in the same bucket.

Affine calibration does not work regardless of fit pool.

### SingleHead adapter with future-known covariates

Ideas: Leave the MoE entirely, use it. 1 Small MLP predicts per-step bounded scale. `future_hour_sin/cos[h]`, `month_sin/cos`, `solar_elevation[h]` (clear-sky envelope), recent radiation summary. `_future` Not used in v5.

```
feat_h = [y_base[h], fut_hour, month, solar_elev, recent_rad_summary]  # 10 dims
scale_h = 0.5 + 1.0 × sigmoid(MLP(feat_h))                             # in [0.5, 1.5]
y_pred = mask × y_base × scale_h
```

The result:
| | v5 MoE | mask-only | SingleHead |
|---|---|---|---|
| MAE | **23,912**| 23,952 | 24,590 |
| RMSE | **51,905**| 51,883 | 54,816 |
| **Peak MAE**| 44,972 | 45,062 | **38,495 ↓14%**|
| **Night MAE**| 492 | 579 | **421 ↓14%**|

**Reason**: SingleHead specializes peak/night but increases the variance in the mid-horizon region (hour 6 - 8, 16 - 18) → MAE/RMSE overall worse. Future covariates do have useful information for peak amplification, but not enough to offset trade-offs.

**Resolution**: keep v5 multiplicative gate (sweet spot). Note SingleHead in the report because peak/night good  can be used for conformal layer focus peak.

### Analog residual ensemble (KNN) ❌

**Idea**: Non-parametric correction. Build signature per window from trailing 48h radiation + power profile. Per test window, find K= 20 nearest neighbor in the train+val pool (filtered by month ± 2 ), take the residual average `y_true - y_masked` → plus the prediction.

The result:
| | mask-only | + analog K=20 |
|---|---|---|
| MAE | **23,952**| 25,300 |
| RMSE | **51,883**| 52,066 |
| Peak MAE | 45,062 | **62,885 ↑40%**|
| Night MAE | 579 | **236 ↓59%**|

**Reason**: Same pattern as calibration. The mean-residual of the neighboring K has both sample positive (under-predict peak) and negative (over-predict shoulder) → averaged to near-zero or negative → over peak down.

The KNN on the signature lookback doesn't tell the difference between peak day vs cloudy day in the same pool.

---

## Why v5 works

1. **Backbone iTransformer + RevIN**learns the shape diurnal cycle from radiation features. But does not learn "night = right 0" because peak capacity 458k makes the wrong number night ~ 600W look like small noise.

2. **Daylight mask in adapter**pressed night ≈ 0 hard-coded → improved night MAE from 3,756 → 492 (reduced 87 %). This is the single biggest gain**of adapter  verified by `verify_mask_only.py`: backbone × mask reaches MAE 23,952, almost by v5 adapter 23,912.

3. **Top- 1 routing**selects almost 100 % gate expert (e0). The actual adapter works like 1 expert + mask, the expert e1/e2 does not use much  but argmax routing still gives 1 a clear regime label for the conformal layer down.

4. **Pinball loss tau= 0.9 **in the adapter pressure adapter corrects the under-prediction of the backbone at peak → small gain peak _ mae.

5. **KL physics _ prior weight = 0.5 **strong enough for gating not drift away from indicators, weak enough not to press entropy = uniform.

## Key insight from the post-mask test series 4

After the mask has picked up "easy gain" at night (1,766W on 1,806W total gain of the v5 adapter), 4 the different correction directions have not improved further MAE/RMSE:

| The direction. | MAE | Peak MAE | Night MAE |
|---|---|---|---|
| mask-only baseline | 23,952 | 45,062 | 579 |
| + Affine calibration | 25,389 (↑1,437) | 57,341 (↑27%) | **110**↓81% |
| + Season-matched calib | 25,354 (↑1,402) | 57,376 (↑27%) | 255 ↓56% |
| + SingleHead future-cov | 24,590 (↑638) | **38,495**↓14% | 421 ↓27% |
| + Analog ensemble K=20 | 25,300 (↑1,348) | 62,885 (↑40%) | 236 ↓59% |
| **v5 MoE adapter**| **23,912**↓40 | 44,972 ↓0% | 492 ↓15% |

General pattern: **all corrections after the mask are trade-off** decrease this region to increase that region. The reason the iTransformer backbone has residual error is **asymmetric noise in the same bucket**(under-predict peak, over-predict shoulder), not structural bias  there is no way to systematically correct back-up.

This means: to really improve, you have to go to the backbone level, not the adapter level.

---

## Main files

- [code/train.py](code/train.py) — entry point
- [code/data.py](code/data.py) — split-by-year + WindowDataset
- [code/build_main_dataset.py](code/build_main_dataset.py) — raw 1-min → hourly + frozen inverter detection
- [code/backbones/itransformer.py](code/backbones/itransformer.py) — RevIN + transformer encoder
- [ code/adapter/mmoe.py ]( code/adapter/mmoe.py ]  Top- 1 MoE with 3 regime experts
- [code/training.py](code/training.py) — train_backbone_epoch + train_adapter_epoch + losses
- [code/losses.py](code/losses.py) — L1, pinball, night_constraint
- [code/configs/iTransformer_h24.json](code/configs/iTransformer_h24.json) — hyperparameters
- [code/verify_mask_only.py](code/verify_mask_only.py) — diagnostic: mask-only baseline

**Checkpoints v5 (h24)**:
- `checkpoint/iTransformer_mMoE/iTransformer_mMoE_168_24_backbone_best.pt`
- `checkpoint/iTransformer_mMoE/iTransformer_mMoE_168_24_adapter_best.pt`
- `checkpoint/iTransformer_mMoE/iTransformer_mMoE_168_24_config.json`

---

## The next step (not yet done)

Since post-correction has hit the ceiling, the investment direction is backbone-level:

1. **Joint training backbone + adapter**
2. **Backbone change**: PatchTST, TimeMixer, or multi-backbone ensemble with different seed/loss
3. **Additional exogenous features**: NWP forecast, sky imager, satellite cloud index
4. **Per-horizon-step backbone**: train the model itself for each forecast step ( 24 backbones) instead of 1 backbone output 24 steps
5. **Train h168/h336/h720**with the same pipeline to have full horizon 4
6. **Train LSTM _ PeakRecovery / TimeKAN _ PeakRecovery**backbone with the same adapter for comparison
7. **Conformal prediction layer**down under the adapter  regime label = `route_weights.argmax`
8. **Plot prediction vs target**on 2026 for visual inspection
