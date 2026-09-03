# Đề xuất nghiên cứu: Regime-Conditioned Trust MoE cho dự báo công suất điện mặt trời có NWP

## 1. Tóm tắt ý tưởng

Đề xuất này hướng tới một publication về một adapter nhẹ, model-agnostic, có thể gắn sau các backbone dự báo chuỗi thời gian để cải thiện dự báo công suất điện mặt trời.

Điểm mới không phải là tạo thêm một backbone end-to-end. Điểm mới là:

> Mô hình hóa việc kết hợp SCADA history và NWP như một bài toán Mixture-of-Experts có điều kiện theo regime vật lý, trong đó router học khi nào nên tin backbone, khi nào nên tin NWP, và regime nào cần dạng correction riêng.

Hướng này giữ được tinh thần MoE ban đầu, nhưng bổ sung NWP một cách tự nhiên:

- Backbone/SCADA expert học dynamics và calibration của nhà máy từ lịch sử.
- NWP/physics expert cung cấp thông tin thời tiết tương lai, đặc biệt radiation và cloud.
- Regime experts học các kiểu pha trộn khác nhau giữa backbone và NWP.
- Router học trọng số expert theo từng forecast step và theo regime vật lý.

Tên phương pháp đề xuất:

```text
Regime-Conditioned NWP Trust MoE Adapter
```

Tên ngắn trong paper có thể là:

```text
SolarTrust-MoE
```

## 2. Vì sao cần đổi từ scalar trust gate sang Regime Trust MoE

Kết quả hiện tại với `NWPTrustGatedAdapter` đã chứng minh một điều quan trọng:

```text
y_hat = lambda * y_base + (1 - lambda) * y_nwp + delta
```

Trong đó:

- `y_base` là dự báo từ frozen backbone chỉ nhìn SCADA/history.
- `y_nwp` là NWP-derived physics prior.
- `lambda` là trust gate học độ tin cậy tương đối giữa hai nguồn.

Đây đã là một dạng 2-source MoE tối giản. Tuy nhiên, nếu dùng nó làm method chính, contribution MoE có thể bị reviewer nhìn thành:

> "Chỉ là learned blending giữa backbone và NWP."

Vì vậy, proposal mới nâng scalar trust gate thành một **Regime-Conditioned Trust MoE**:

```text
Không chỉ học một lambda chung,
mà học nhiều expert nhỏ, mỗi expert biểu diễn một source-reliability pattern khác nhau.
```

Cách này giữ hệ thống đơn giản nhưng làm rõ hai đóng góp độc lập:

1. **NWP quan trọng** vì cung cấp future weather signal mà SCADA-only backbone không có.
2. **MoE quan trọng** vì một global blend không đủ; mỗi regime cần luật tin cậy khác nhau giữa backbone và NWP.

## 3. Kiến trúc đề xuất

### 3.1. Tổng quan

Với mỗi forecast origin, frozen backbone tạo dự báo nền:

```text
y_base = f_backbone(X_scada)
```

NWP branch tạo một dự báo vật lý đơn giản:

```text
y_nwp = g_phys(X_nwp)
```

Adapter nhận `y_base`, `y_nwp`, NWP features và regime features để tạo output cuối:

```text
y_hat_h = daylight_mask_h * sum_k w_{h,k} E_{h,k}
```

Trong đó:

- `h` là forecast step.
- `E_{h,k}` là output của expert `k` tại step `h`.
- `w_{h,k}` là routing weight từ router, thỏa `sum_k w_{h,k} = 1`.
- `daylight_mask_h` đảm bảo ràng buộc vật lý ban đêm.

### 3.2. Source experts

Có hai nguồn dự báo chính:

| Source | Ký hiệu | Vai trò |
|---|---|---|
| SCADA-history backbone expert | `y_base` | Calibration plant-specific, dynamics từ lịch sử, clipping/curtailment patterns |
| NWP-derived physics expert | `y_nwp` | Future radiation/weather signal, morning ramp, clear-sky/peak correction |

Điểm quan trọng: NWP không chỉ là input feature. NWP branch tạo một forecast riêng, nên nó là một expert source thật.

### 3.3. Regime experts

Để tránh over-engineering, setting chính dùng **4 expert nhỏ**:

| Expert | Regime dự kiến | Vai trò dự kiến |
|---|---|---|
| `E_night` | Ban đêm / very low radiation | Physical envelope, power gần 0 |
| `E_ramp` | Ramp / transition | NWP-aware correction khi history không đủ thông tin tương lai |
| `E_clear` | Clear/noon/high radiation | Backbone-heavy calibration, peak correction |
| `E_cloud` | Cloudy/uncertain | Robust correction khi NWP có signal nhưng cloud timing nhiễu |

Các expert này không cần là neural network lớn. Mỗi expert chỉ là một blend/correction head rất nhỏ:

```text
E_{h,k}
  = lambda_{h,k} * y_base_h
  + (1 - lambda_{h,k}) * y_nwp_h
  + delta_{h,k}
```

Trong đó:

- `lambda_{h,k}` là expert-specific trust weight.
- `delta_{h,k}` là correction nhỏ, khởi tạo gần 0.
- `lambda_{h,k}` và `delta_{h,k}` được sinh từ một MLP rất nhỏ hoặc learned affine head.

Output cuối:

```text
w_h = softmax(router(z_h))
y_hat_h = daylight_mask_h * sum_k w_{h,k} E_{h,k}
```

Với:

```text
z_h = [
  y_base_h,
  y_nwp_h,
  |y_base_h - y_nwp_h|,
  NWP radiation_h,
  NWP cloud_h,
  NWP precipitation_h,
  hour_sin_h,
  hour_cos_h,
  daylight_h,
  ramp_indicator_h
]
```

### 3.4. Vì sao không over-engineered

Thiết kế này vẫn nhẹ vì:

- backbone frozen;
- chỉ thêm 4 expert head nhỏ;
- router là MLP nhỏ theo từng horizon;
- không thêm attention/transformer mới;
- không fine-tune backbone trong claim chính;
- số parameter dự kiến chỉ ở mức vài nghìn đến vài chục nghìn.

Nó mạnh hơn scalar gate nhưng vẫn đơn giản hơn một full MoE forecasting model.

## 4. Quan hệ với hệ thống hiện tại

Hệ thống hiện tại `NWPTrustGatedAdapter` nên được giữ lại như một baseline quan trọng:

```text
Scalar Source Trust MoE:
  y_hat = lambda*y_base + (1-lambda)*y_nwp + delta
```

Vai trò của nó trong paper:

- chứng minh NWP source expert có signal;
- chứng minh learned trust gate tốt hơn fixed blending;
- là baseline mạnh để kiểm tra Regime Trust MoE có thật sự cần thiết không.

Method chính của publication nên là:

```text
Regime-Conditioned Trust MoE:
  y_hat = sum_k w_k E_k(y_base, y_nwp, z)
```

Nếu Regime Trust MoE thắng scalar trust gate, claim MoE sẽ rất chắc.

Nếu Regime Trust MoE chỉ ngang scalar trust gate, vẫn có thể báo kết quả trung thực:

> Scalar source trust already captures most of the benefit, while regime-conditioned MoE improves interpretability and selected regimes.

Nhưng để paper mạnh, mục tiêu thực nghiệm nên là:

```text
Full Regime Trust MoE > Scalar Trust Gate > Mask-only > Backbone
```

## 5. Training objective

Loss chính nên giữ đơn giản:

```text
L_total =
    L_mae
  + alpha_peak * L_peak
  + alpha_night * L_night
  + alpha_noharm * L_noharm
  + alpha_entropy * L_router
```

### 5.1. Forecasting loss

```text
L_mae = MAE(y_true, y_hat)
```

Metric primary cho paper nên là AC power MAE.

### 5.2. Peak-aware loss

Để giảm under-estimation tại peak:

```text
L_peak = mean(peak_mask * asymmetric_error)
```

Trong đó under-estimation bị phạt mạnh hơn over-estimation.

### 5.3. Night physical loss

```text
L_night = mean(night_mask * ReLU(y_hat - epsilon))
```

Mục tiêu là giảm night positive leakage, nhưng không biến toàn bộ contribution thành "chỉ mask ban đêm".

### 5.4. No-harm / gain loss

Để adapter không phá các điểm backbone đã dự báo tốt:

```text
L_noharm = mean(ReLU(|y_hat - y| - |y_base_or_mask - y| - margin))
```

Loss này đặc biệt hữu ích khi NWP nhiễu trong partly cloudy regime.

### 5.5. Router regularization

Router cần tránh collapse nhưng không nên ép uniform quá mạnh:

```text
L_router = weak entropy or load-balancing regularization
```

Trong paper, entropy chỉ nên là regularization phụ, không nên là claim chính.

## 6. NWP provenance và cách viết an toàn

NWP hiện tại đến từ Open-Meteo Historical Forecast API. Đây là các trường từ numerical weather forecast model, không phải đo đạc tại nhà máy. Tuy nhiên, CSV hiện tại không lưu `forecast_run_time` hoặc `forecast_hour`.

Vì vậy, paper không nên claim:

```text
strict operational day-ahead NWP backtest
```

Trừ khi rebuild dữ liệu với metadata run-time.

Cách viết an toàn:

```text
We use archived GFS model-weather fields from Open-Meteo Historical Forecast API.
The current CSV does not preserve model run time and forecast-hour metadata;
therefore, the experiments should be interpreted as archived model-weather
fusion rather than a strict point-in-time operational NWP backtest.
```

Sanity check radiation:

```text
NWP GHI vs SCADA radiation:
  corr ≈ 0.72
  R2 ≈ 0.52
```

Diễn giải:

- NWP có signal nhưng không bám sát đo đạc.
- Không giống reanalysis hoặc measurement leakage.
- Nhưng sanity check không thay thế được run-time provenance.

## 7. Thiết kế thực nghiệm

### 7.1. Setting chính

Setting chính:

- horizon: 24h;
- target: AC power primary;
- backbone frozen;
- backbones: iTransformer, LSTM, DLinear;
- test split: 2026;
- NWP: 24 future valid-time offsets, 13 variables per offset.

### 7.2. Baselines cần có

| ID | Variant | Ý nghĩa |
|---|---|---|
| A | Backbone only | Baseline gốc |
| B | Backbone + daylight mask | Kiểm tra improvement do physical mask |
| C | NWP standalone / NWP MLP | Đo chất lượng NWP riêng |
| D | Fixed blend lambda=0.9 | Blend đơn giản, không router |
| E | Scalar Source Trust Gate | NWPTrustGatedAdapter hiện tại |
| F | Regime MoE no NWP | Kiểm tra MoE không có future weather |
| G | Full Regime Trust MoE | Method chính |

Hai so sánh quan trọng nhất:

```text
G > E  => MoE regime specialization có giá trị ngoài scalar trust.
G > F  => NWP có giá trị ngoài MoE thuần.
```

### 7.3. Metrics

Metric chính:

- AC MAE;
- AC RMSE;
- AC R2.

Metric solar-specific:

- Night MAE;
- Day MAE;
- Peak MAE;
- Morning ramp MAE;
- Cloud-regime MAE;
- router weights by regime.

### 7.4. Regime analysis

Cần báo cáo ít nhất:

| Regime | Mục đích |
|---|---|
| Night | Kiểm tra physical envelope |
| Morning ramp | Limitation/tuning target hiện tại |
| Noon/peak | Chứng minh peak correction |
| Evening ramp | Regime MoE thắng mạnh nhất hiện tại |
| Clear | NWP radiation đáng tin |
| Partly/cloudy | NWP có noise và cloud timing uncertainty |

Điểm narrative nên nhấn:

```text
NWP không được tin uniformly vào ban ngày.
Router học khi nào NWP đáng tin hơn backbone.
Evening ramp là bằng chứng mạnh nhất cho contribution hiện tại của MoE.
Morning ramp hiện còn yếu và nên được báo như limitation/tuning target.
```

## 8. Theoretical motivation

### 8.1. Optimal trust weight

Giả sử trong regime `R`:

```text
y_base = y + eps_base
y_nwp  = y + b_R + eps_nwp
```

Với:

```text
Var(eps_base | R) = sigma_base^2(R)
Var(eps_nwp  | R) = sigma_nwp^2(R)
```

Blend predictor:

```text
y_hat = lambda*y_base + (1-lambda)*y_nwp
```

MSE-optimal trust weight:

```text
lambda*(R)
  = (sigma_nwp^2(R) + b_R^2)
    /
    (sigma_base^2(R) + sigma_nwp^2(R) + b_R^2)
```

Ý nghĩa:

- Nếu NWP đáng tin trong regime đó, `lambda*` giảm.
- Nếu NWP bias/noise cao, `lambda*` tăng.
- Vì reliability thay đổi theo regime, một global lambda là suboptimal.

### 8.2. Regime-conditioned MoE dominance

Nếu mỗi regime có optimal blending khác nhau:

```text
sum_k pi_k MSE_k(lambda*_k)
<=
sum_k pi_k MSE_k(lambda*_global)
```

Strict inequality xảy ra khi `lambda*_k` khác nhau giữa các regime có xác suất dương.

Đây là justification toán học cho router MoE:

```text
Regime-conditioned router approximates lambda*(R, x, h).
```

## 9. Claim chính cho paper

Claim nên dùng:

> We propose a lightweight Regime-Conditioned Trust MoE Adapter that fuses SCADA-history and NWP-derived physics experts through interpretable regime-dependent routing. The method improves over daylight masking and scalar trust blending across multiple frozen backbones, while revealing when NWP contributes most to solar forecasting.

Claim phụ:

- NWP/MoE giúp thật sự ở ban ngày, rõ nhất ở evening ramp, clear-sky và selected peak regimes.
- Morning ramp hiện còn là limitation.
- MoE giúp vì source reliability thay đổi theo regime; fixed or scalar blending không đủ.
- Adapter model-agnostic và nhẹ, không cần sửa backbone.
- Router weights có diễn giải vật lý.

Claim không nên dùng:

- Không claim NWP là strict operational nếu chưa rebuild point-in-time.
- Không claim cloud regime đã được giải quyết hoàn toàn.
- Không claim MoE tự động thắng mọi backbone/mọi metric.
- Không claim improvement chỉ dựa vào night MAE.

## 10. Đóng góp kỳ vọng

1. Một Regime-Conditioned Trust MoE Adapter cho solar forecasting.
2. Một NWP-derived physics expert kết hợp với SCADA-history backbone expert.
3. Một expert-routing mechanism học source reliability theo horizon/regime.
4. Ablation tách riêng giá trị của NWP và giá trị của MoE.
5. Regime analysis cho thấy NWP giúp ở đâu, không giúp ở đâu.

## 11. Tên bài báo khả dĩ

Tiêu đề mạnh nhất:

```text
SolarTrust-MoE: Regime-Conditioned Expert Routing for NWP-Aware Solar Power Forecasting
```

Các lựa chọn khác:

- Regime-Conditioned Trust Mixture-of-Experts for NWP-Aware Solar Power Forecasting
- NWP-Aware Trust-Gated Mixture-of-Experts Adapters for Solar Power Forecasting
- Learning When to Trust Weather Forecasts: A Regime-Aware MoE Adapter for Solar Power Prediction

## 12. Bước tiếp theo

Thứ tự nên làm:

1. Implement `RegimeTrustMoEAdapter` như một extension nhỏ của `NWPTrustGatedAdapter`.
2. Giữ scalar trust gate hiện tại làm baseline E.
3. Chạy iTransformer trước để kiểm tra G > E.
4. Nếu ổn, chạy LSTM và DLinear.
5. Thêm ablation `Regime MoE no NWP`.
6. Cập nhật bảng paper với:
   - mask-only;
   - scalar source trust;
   - regime MoE no NWP;
   - full regime trust MoE.

Go/no-go:

```text
Nếu Full Regime Trust MoE thắng Scalar Trust Gate trên MAE hoặc Peak/Morning regime,
thì proposal mới rất đáng đẩy thành paper.

Nếu không thắng global MAE nhưng thắng morning/peak và routing dễ diễn giải,
có thể vẫn dùng làm method chính nhưng phải viết claim thận trọng.
```
