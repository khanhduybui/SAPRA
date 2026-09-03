# Solar Forecasting v5 — Tóm tắt thiết kế

**Ngày**: 2026-05-23
**Test set**: 2026-01-01 → 2026-02-28 (1,393 windows)
**Train+Val**: 2025-01-01 → 2025-12-31 (90/10 chronological)

## Kết quả cuối cùng

| Metric | Backbone | + Adapter (v5) |
|---|---|---|
| MAE | 25,718 W | **23,912 W** |
| RMSE | 52,042 W | **51,905 W** |
| nMAE | 5.61% | **5.22%** |
| R² | 0.899 | **0.899** |
| Night MAE | 3,756 W | **492 W** |
| Night violation rate | 38.1% | **1.36%** |
| Peak MAE | 45,062 W | **44,972 W** |

Adapter cải thiện MAE −7.0% và night violation −96% so với backbone đơn thuần.

---

## Kiến trúc v5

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
  ├─ Engineered indicators (causal từ lookback radiation):
  │   • daylight_score   sigmoid quanh ngưỡng radiation
  │   • cloud_variability radiation std/mean
  │   • ramp_score       diff radiation gần đây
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

`physics_prior` = phân phối [P(night), P(clear), P(cloudy)] tính từ daylight/cloud/ramp indicators, ép router học match regime.

### Hyperparameters

| | Value |
|---|---|
| Lookback | 168h (1 tuần) |
| Horizon | 24h |
| Batch | 64 |
| Optimizer | AdamW lr=1e-3, weight_decay=1e-4 |
| Backbone scheduler | ReduceLROnPlateau, factor=0.5, patience=3 |
| Adapter scheduler | CosineAnnealingLR T_max=25 |
| Suppression range (e2) | [0.1, 1.5] |
| Backbone alpha | 0.5 (L1 đối xứng) |

---

## Data fixes

### Bug 1 — Stuck inverter (giữ lại)

`BLOCK 12 INV#4 AC` và `BLOCK 12 INV#4 DC` bị frozen ở **đúng 2146W và 2178W** trong 117 ngày đầu (Jan-Apr 2025), sau đó hoạt động bình thường.

**Hậu quả ban đầu**: sum AC ban đêm = ~2146W thay vì 0W → backbone học "đêm có bias dương" → label noise dày đặc.

**Fix**: per-day detection trong `build_main_dataset.py` (`detect_frozen_inverter_dates`):
- Một inverter được flag "frozen" trong ngày X nếu `max - min < 1.0 W` và `mean > 0.5 W` trên toàn 1440 phút của ngày đó.
- Với mỗi (inverter, date) flagged, set giá trị về 0 trước khi sum.
- Tổng cộng: 117 frozen-days của BLOCK 12 INV#4 AC + 117 của DC + 21 days của 3 inverter Block 20.

Sau fix: night sum AC mean giảm từ 631W → 36W (giảm 17×).

### Split-by-year

- Train+val: tất cả windows trong 2025 (8760 giờ → 7712 windows train + 857 val sau 90/10 chronological).
- Test: 2026 (1416 giờ → 1393 windows).
- Không random shuffle, giữ tính causal.

---

## Thử nghiệm đã làm — chi tiết

### Bug 4 — Filter window đụng synthetic hour ❌

**Ý tưởng**: 28 gap > 5 phút trong raw 1-min data → 132 hour bucket sau resample không có dữ liệu thật → bị `interpolate(linear)` fill ra giá trị giả. Filter window `[start, start+lookback+horizon)` chứa bất kỳ synthetic hour nào.

**Kết quả**: mất 32% training windows (7712 → 5229), MAE tăng 2.3% (24,580 → 25,366).

**Lý do**: 
- Test 2026 có 0 synthetic hour → test labels không thay đổi.
- Mất training data che mất hiệu ứng dữ liệu sạch hơn.
- Synthetic hours rải rác → mỗi hour làm vô hiệu khoảng 192 window.

**Quyết định**: rollback, chấp nhận noise interpolated chỉ chiếm 1.3% và phân bố đều.

### Top-2 sparse routing + load-balance loss ❌

**Ý tưởng**: thay top-1 bằng top-2 + Switch Transformer load-balance loss để buộc 2-3 expert cùng hoạt động, phá soft-gating collapse (entropy ~0.98 ban đầu).

**Kết quả**: MAE 23,999 (vs 24,580 với top-1+0.05 prior, vs 23,912 final). Routing entropy giảm từ 0.987 → 0.631 (tốt) nhưng **expert 1 (scale) chết hoàn toàn** (0% activation), 2 expert chia 49.7/50.3.

**Lý do**: load-balance loss `f_i × P_i` (Switch Transformer) chỉ bound dưới — với top-2 và 3 expert, gating có thể chọn cố định 2 expert "an toàn" và bỏ qua expert 3.

**Quyết định**: dùng top-1 + KL physics_prior thay thế. Mỗi sample đúng 1 expert → có ý nghĩa "regime label" cho conformal layer xuống dưới (dù trong v5 cuối, gần như mọi sample chọn e0).

### Daytime peak L1 loss thay pinball ❌

**Ý tưởng**: pinball asymmetric `tau=0.9` ép upward bias toàn horizon. Thay bằng symmetric L1 chỉ trên samples có `target > peak_threshold` (peak_threshold = quantile 0.80 của target dương trong train).

**Kết quả**: peak_mae giảm 13.7% (44,972 → 38,828) nhưng MAE tăng 3.8%, RMSE tăng 4.1%.

**Lý do**: peak_weight=3.0 quá mạnh ép adapter "over-correct" peak, hỏng tail. Giảm xuống 1.5 thì MAE chỉ tăng 2.8% nhưng vẫn không thắng pinball.

**Quyết định**: pinball asymmetric phù hợp hơn với under-prediction problem của backbone iTransformer.

### MaskedBackbone — daylight mask vào backbone ❌

**Ý tưởng**: hơn 97% adapter gain đến từ daylight mask (verified bằng `verify_mask_only.py`: backbone × mask đạt MAE 23,952 vs adapter 23,912). Chuyển mask vào backbone → chỉ cần backbone, bỏ adapter.

**Kết quả**: backbone với mask train trong loss đạt MAE 25,191 (tốt hơn backbone không mask 25,718). Nhưng adapter trên backbone-with-mask đạt MAE 24,811 — **kém adapter trên backbone-without-mask** (23,912).

**Lý do**: khi mask đã trong backbone, output backbone đã đúng shape ngày-đêm → adapter không có "việc dễ" (suppress night) để học. Adapter rơi vào collapse routing → identity → không thêm gain.

**Quyết định**: giữ mask trong adapter (như v5 ban đầu). Mask làm "free gain" 1,766W cho adapter chứ không phải hệ số phụ.

### PeakAdapter — additive residual ❌

**Ý tưởng**: thay multiplicative gate/scale/bounded_gate bằng `delta = tanh(MLP) × residual_scale × (|y_base|+1)`, output `y_pred = y_base + delta`. Linh hoạt hơn, không bị giới hạn bởi sigmoid range.

**Kết quả**: MAE 24,811 / RMSE 54,025 / R² 0.891 — kém v5 multiplicative ở mọi metric.

**Lý do**: backbone underestimate peak (peak_mae 45k). Multiplicative gate có thể nhân peak lên ×1.5; additive với residual_scale=0.15 chỉ thêm tối đa 15% × |y_base|, không đủ amplify peak.

**Quyết định**: multiplicative phù hợp cho task có scale dynamic (đêm 0W, đỉnh 458k W).

### MSE loss thay L1 ❌

**Ý tưởng**: L1 optimize median, MSE optimize mean → MSE phải làm RMSE tốt hơn.

**Kết quả**: MAE +7%, RMSE +3.7%, R² −0.012. **Cả MAE lẫn RMSE đều tệ hơn**.

**Lý do**: 
- Test 2026 có outliers (curtailment, sensor noise). MSE bị outliers ảnh hưởng cực mạnh — model train với MSE chase outlier → mất generality.
- Peak capacity 458k làm gradient L2 không đều: lỗi 50k ở peak (∝ 50k²/cap²) >> lỗi 1k ở day-time (∝ 1k²/cap²) → over-focus peak.

**Quyết định**: L1 robust với outlier. Đây là counterintuitive với lý thuyết nhưng được verify thực nghiệm.

### Clear-sky envelope như input feature ❌

**Ý tưởng**: tính clear-sky power expected từ solar geometry (latitude=11°N, day-of-year, hour) → cấp như feature thứ 30 cho backbone. Backbone chỉ phải học transmittance (= power / clear_sky), không phải absolute power.

**Kết quả**: backbone MAE 25,806 (vs baseline 25,191), RMSE +1,400W, R² −0.006. Adapter MAE 25,110 (vs 24,579 baseline).

**Lý do**:
- iTransformer treat variables as tokens → clear-sky thành 1 token mới, attention không tận dụng được tốt.
- Feature redundant: dataset đã có `RADIATION (W/m2)_mean` và `Plant_INV_Radiation_mean` chứa thông tin tương tự ở ngày clear.
- Approximation thô (latitude=11°, day-of-year = month×30+15, sai số ±15 ngày) làm noise hơn signal.

**Phụ — Clear-sky envelope multiplied vào output ❌❌**: thử trước khi đi route input feature. Output `y_pred = y_raw × envelope` (envelope 0→1 dạng bell sin(elev)^1.5). Backbone phải học `y_raw = target / envelope` cực kỳ phi tuyến (1/0.17 = 6× ở 7h sáng) → linear output projection không xử nổi → val MAE 35k+.

**Quyết định**: rollback hoàn toàn. Giữ daylight mask step-shape (sigmoid quanh sunrise/sunset) trong adapter.

### Post-hoc affine calibration per (channel, hour, month) ❌

**Ý tưởng**: Adapter MoE chỉ hơn mask-only baseline 40W. Thử thay adapter bằng calibration đơn giản: `y_calib = clip(a × y_masked + b, 0, cap)` với (a, b) fit per (channel, hour, month) bucket bằng ridge regression closed-form trên train+val combined.

**Kết quả** (test 2026):
| | Backbone | + mask | + calibration |
|---|---|---|---|
| MAE | 25,718 | **23,952** | 25,389 |
| RMSE | 52,042 | **51,883** | 52,018 |
| Peak MAE | 45,062 | 45,062 | **57,341 ↑27%** |
| Night MAE | 3,756 | 579 | **110 ↓81%** |

**Lý do**:
- Coefficients dao động lớn (a range [-0.14, 1.23], b range [-112k, +205k]) → overfit per-bucket vì một số bucket chỉ có ~20-100 samples.
- Trong cùng 1 bucket, backbone bias **asymmetric**: sample low-value bị over-predict, sample peak bị under-predict. 1 affine không xử được cả 2 → mean a≈0.87 ép predictions xuống → peak_mae tăng 27%.

**Quyết định**: rollback. Affine không phù hợp; cần phi tuyến hoặc per-sample correction.

### Season-matched calibration (chỉ fit Jan-Feb-Nov 2025) ❌

**Ý tưởng**: Test 2026 là Jan-Feb. Validation chronological 90/10 chỉ chứa cuối-2025 (Nov-Dec). Có thể distribution mismatch là root cause của (1). Filter pool calibration chỉ giữ windows có target-month ∈ test_months (1, 2, 11) → 2,689/8,569 windows.

**Kết quả**: MAE 25,354 (vs 25,389 full-2025 calibration), peak_mae 57,376. Coefficients gần identity hơn (a mean=0.975 vs 0.873) nhưng test metric không cải thiện.

**Lý do**: Split mismatch **không phải** root cause. Vấn đề thực sự vẫn là backbone bias asymmetric trong cùng bucket.

**Quyết định**: bỏ giả thuyết split mismatch. Affine calibration không work bất kể fit pool.

### SingleHead adapter với future-known covariates ❌

**Ý tưởng**: Bỏ MoE hoàn toàn, dùng 1 MLP nhỏ predict per-step bounded scale. Feature input bao gồm `future_hour_sin/cos[h]`, `month_sin/cos`, `solar_elevation[h]` (clear-sky envelope), recent radiation summary. Đây là fix bug `_future` chưa được dùng trong v5.

```
feat_h = [y_base[h], fut_hour, month, solar_elev, recent_rad_summary]  # 10 dims
scale_h = 0.5 + 1.0 × sigmoid(MLP(feat_h))                             # in [0.5, 1.5]
y_pred = mask × y_base × scale_h
```

**Kết quả**:
| | v5 MoE | mask-only | SingleHead |
|---|---|---|---|
| MAE | **23,912** | 23,952 | 24,590 |
| RMSE | **51,905** | 51,883 | 54,816 |
| **Peak MAE** | 44,972 | 45,062 | **38,495 ↓14%** |
| **Night MAE** | 492 | 579 | **421 ↓14%** |

**Lý do**: SingleHead specialize peak/night nhưng tăng variance ở vùng giữa horizon (hour 6-8, 16-18) → MAE/RMSE tổng thể tệ hơn. Future covariates đúng là có thông tin hữu ích cho peak amplification, nhưng chưa đủ để bù trade-off.

**Quyết định**: giữ v5 multiplicative gate (sweet spot). Note SingleHead trong báo cáo vì peak/night tốt — có thể dùng cho conformal layer focus peak.

### Analog residual ensemble (KNN) ❌

**Ý tưởng**: Non-parametric correction. Build signature per window từ trailing 48h radiation + power profile. Per test window, tìm K=20 láng giềng gần nhất trong train+val pool (filtered theo month ±2), lấy residual trung bình `y_true - y_masked` → cộng vào prediction.

**Kết quả**:
| | mask-only | + analog K=20 |
|---|---|---|
| MAE | **23,952** | 25,300 |
| RMSE | **51,883** | 52,066 |
| Peak MAE | 45,062 | **62,885 ↑40%** |
| Night MAE | 579 | **236 ↓59%** |

**Lý do**: Cùng pattern với calibration. Mean-residual của K láng giềng có cả sample positive (under-predict peak) và negative (over-predict shoulder) → trung bình hóa thành near-zero hoặc negative → đè peak xuống.

**Quyết định**: rollback. KNN trên signature lookback không đủ phân biệt "peak day vs cloudy day" trong cùng pool.

---

## Tại sao v5 work

1. **Backbone iTransformer + RevIN** học được shape diurnal cycle từ radiation features. Nhưng không học được "đêm = đúng 0" vì peak capacity 458k làm sai số night ~600W trông như noise nhỏ.

2. **Daylight mask trong adapter** ép night ≈ 0 hard-coded → cải thiện night MAE từ 3,756 → 492 (giảm 87%). Đây là **single biggest gain** của adapter — verified bằng `verify_mask_only.py`: backbone × mask đạt MAE 23,952, gần như bằng v5 adapter 23,912.

3. **Top-1 routing** chọn gần như 100% gate expert (e0). Adapter thực tế hoạt động như 1 expert + mask, các expert e1/e2 không được dùng nhiều — nhưng routing argmax vẫn cho 1 regime label rõ ràng cho conformal layer xuống dưới.

4. **Pinball loss tau=0.9** trong adapter ép adapter sửa under-prediction của backbone ở vùng peak → gain nhỏ peak_mae.

5. **KL physics_prior weight=0.5** đủ mạnh để gating không drift xa khỏi indicators, đủ yếu để không ép entropy = uniform.

## Insight quan trọng từ chuỗi 4 thử nghiệm hậu-mask

Sau khi mask đã nhặt được "easy gain" ở night (1,766W trên 1,806W tổng gain của v5 adapter), 4 hướng correction khác nhau đều không cải thiện thêm MAE/RMSE:

| Hướng | MAE | Peak MAE | Night MAE |
|---|---|---|---|
| mask-only baseline | 23,952 | 45,062 | 579 |
| + Affine calibration | 25,389 (↑1,437) | 57,341 (↑27%) | **110** ↓81% |
| + Season-matched calib | 25,354 (↑1,402) | 57,376 (↑27%) | 255 ↓56% |
| + SingleHead future-cov | 24,590 (↑638) | **38,495** ↓14% | 421 ↓27% |
| + Analog ensemble K=20 | 25,300 (↑1,348) | 62,885 (↑40%) | 236 ↓59% |
| **v5 MoE adapter** | **23,912** ↓40 | 44,972 ↓0% | 492 ↓15% |

Pattern chung: **mọi correction sau mask đều trade-off** — giảm vùng này tăng vùng kia. Lý do là backbone iTransformer có residual error là **noise asymmetric trong cùng bucket** (under-predict peak, over-predict shoulder), không phải bias structural — không có cách nào sửa systematic được sau-hoc.

Điều này có nghĩa: muốn cải thiện thật, phải đi vào **backbone level**, không phải adapter level.

---

## Files chính

- [code/train.py](code/train.py) — entry point
- [code/data.py](code/data.py) — split-by-year + WindowDataset
- [code/build_main_dataset.py](code/build_main_dataset.py) — raw 1-min → hourly + frozen inverter detection
- [code/backbones/itransformer.py](code/backbones/itransformer.py) — RevIN + transformer encoder
- [code/adapter/mmoe.py](code/adapter/mmoe.py) — Top-1 MoE với 3 regime experts
- [code/training.py](code/training.py) — train_backbone_epoch + train_adapter_epoch + losses
- [code/losses.py](code/losses.py) — L1, pinball, night_constraint
- [code/configs/iTransformer_h24.json](code/configs/iTransformer_h24.json) — hyperparameters
- [code/verify_mask_only.py](code/verify_mask_only.py) — diagnostic: mask-only baseline

**Checkpoints v5 (h24)**:
- `checkpoint/iTransformer_mMoE/iTransformer_mMoE_168_24_backbone_best.pt`
- `checkpoint/iTransformer_mMoE/iTransformer_mMoE_168_24_adapter_best.pt`
- `checkpoint/iTransformer_mMoE/iTransformer_mMoE_168_24_config.json`

---

## Bước tiếp theo (chưa làm)

Vì hậu-hoc correction đã chạm trần, hướng đáng đầu tư là backbone-level:

1. **Joint training backbone + adapter** (không freeze backbone) — chưa thử
2. **Đổi backbone**: PatchTST, TimeMixer, hoặc ensemble nhiều backbone với seed/loss khác nhau
3. **Thêm exogenous features**: NWP forecast, sky imager, satellite cloud index
4. **Per-horizon-step backbone**: train riêng model cho mỗi forecast step (24 backbones) thay vì 1 backbone output 24 steps
5. **Train h168 / h336 / h720** với cùng pipeline để có 4 horizon đầy đủ
6. **Train LSTM_PeakRecovery / TimeKAN_PeakRecovery** backbone với cùng adapter để so sánh
7. **Conformal prediction layer** xuống dưới adapter — regime label = `route_weights.argmax`
8. **Plot prediction vs target** trên 2026 cho visual inspection
