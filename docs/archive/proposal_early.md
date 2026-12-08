> **Historical notes.**These materials describe earlier experiments. See the current [paper](../../report/report.pdf) for the final evaluation.

# Proposal for study: Regime-Conditioned Trust MoE for forecasting solar power with NWP

## 1 Summarize the idea

This proposal is aimed at a publication on a lightweight, model-agnostic adapter, which can be attached to the backbone of time series prediction to improve solar power prediction.

The new point is not to create an end-to-end backbone.

> Modeling the combination of SCADA history and NWP as a Mixture-of-Experts conditioned physical regime problem, in which the router learns when to trust the backbone, when to trust the NWP, and which regime needs its own form of correction.

This direction retains the original MoE spirit, but adds NWP naturally:

- Backbone/SCADA Experts study the dynamics and calibration of plants from history.
- NWP/physics The expert provides future weather information, especially radiation and cloud.
- Regime experts study different mixing styles between the backbone and the NWP.
- The router learns the expert's weight by each forecast step and by the physical regime.

Name of the proposed method:

```text
Regime-Conditioned NWP Trust MoE Adapter
```

The acronym in the paper can be:

```text
SolarTrust-MoE
```

## 2. Why change from scalar trust gate to Regime Trust MoE

The current results with `NWPTrustGatedAdapter` proved one important thing:

```text
y_hat = lambda * y_base + (1 - lambda) * y_nwp + delta
```

In which:

- `y_base` is predicted from frozen backbone only viewing SCADA/history.
- `y_nwp` is NWP-derived physics prior.
- `lambda` is the trust gate theory of relative reliability between two sources.

This is already a simple form of 2 -source MoE. However, if used as the primary method, the contribution MoE can be viewed by the reviewer as:

> "Just learned blending between backbone and NWP".

So the new proposal is to raise the scalar trust gate to a regime-conditioned trust MoE:

```text
Not just learning a common lambda,
It's a lot of small experts, and each expert has a different source-reliability pattern.
```

This keeps the system simple but clarifies two independent contributions:

1. The NWP is important because it provides a future weather signal that the SCADA-only backbone doesn't have.
2. **MoE is important**because a global blend is not enough; each regime needs different trust rules between the backbone and the NWP.

## 3 Proposed architecture

### 3.1. General

For each origin forecast, the frozen backbone generates a background forecast:

```text
y_base = f_backbone(X_scada)
```

The NWP branch creates a simple physical prediction:

```text
y_nwp = g_phys(X_nwp)
```

The adapter receives `y_base`, `y_nwp`, NWP features and regime features to create the final output:

```text
y_hat_h = daylight_mask_h * sum_k w_{h,k} E_{h,k}
```

In which:

- `h` is the forecast step.
- `E_{h,k}` is the output of the expert `k` at step `h`.
- `w_{h,k}` is the routing weight from the router, satisfactory `sum_k w_{h,k} = 1`.
- `daylight_mask_h` ensures physical restraint at night.

### 3.2. Source experts

There are two main sources of prediction:

| Source | Signals | Role |
|---|---|---|
| SCADA-history backbone expert | `y_base` | Plant-specific calibration, dynamics from history, clipping/curtailment patterns |
| NWP-derived physics expert | `y_nwp` | Future radiation/weather signal, morning ramp, clear-sky/peak correction |

Important point: NWP is not just an input feature. The NWP branch creates its own forecast, so it's a real expert source.

### 3.3. Regime experts

To avoid over-engineering, the main setting uses **4 small expert**:

| Expert | The expected regime | Expected role |
|---|---|---|
| `E_night` | Very low radiation at night. | Physical envelope, near power 0 |
| `E_ramp` | Ramp / transition | NWP-aware correction when history does not provide sufficient information about the future |
| `E_clear` | Clear/noon/high radiation | Backbone-heavy calibration, peak correction |
| `E_cloud` | Cloudy/uncertain | Robust correction when NWP has a signal but cloud timing interferes |

These experts don't have to be a huge neural network. blend/correction The head is very small:

```text
E_{h,k}
  = lambda_{h,k} * y_base_h
  + (1 - lambda_{h,k}) * y_nwp_h
  + delta_{h,k}
```

In which:

- `lambda_{h,k}` is expert-specific trust weight.
- `delta_{h,k}` is a minor correction, starting near 0.
- `lambda_{h,k}` and `delta_{h,k}` were born from a very small MLP or learned affine head.

The final output:

```text
w_h = softmax(router(z_h))
y_hat_h = daylight_mask_h * sum_k w_{h,k} E_{h,k}
```

With:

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

### 3.4. Why not over-engineered

This design is still light because:

- backbone frozen;
- only adding 4 small expert head;
- The router is a small MLP per horizon;
- no new addition attention/transformer;
- no fine-tune backbone in the main claim;
- The number of parameters is expected to be in the range of a few thousand to tens of thousands.

It's more powerful than the scalar gate but still simpler than a full MoE forecasting model.

## 4. Relation to the current system

The current system `NWPTrustGatedAdapter` should be kept as an important baseline:

```text
Scalar Source Trust MoE:
  y_hat = lambda*y_base + (1-lambda)*y_nwp + delta
```

Its role in the paper:

- demonstrate that the NWP source expert has a signal;
- demonstrate that learned trust gate is better than fixed blending;
- It's a strong baseline to check if the Regime Trust MoE is really necessary.

The main method of publication should be:

```text
Regime-Conditioned Trust MoE:
  y_hat = sum_k w_k E_k(y_base, y_nwp, z)
```

If the Regime Trust MoE wins the scalar trust gate, the claim MoE will be very secure.

If the Regime Trust MoE points to the scalar trust gate, it can still report honest results:

> Scalar source trust already captures most of the benefit, while regime-conditioned MoE improves interpretability and selected regimes.

But for the paper to be strong, the goal of the experiment should be:

```text
Full Regime Trust MoE > Scalar Trust Gate > Mask-only > Backbone
```

## 5. Training objective

Loss itself should be kept simple:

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

The primary metric for paper should be AC power MAE.

### 5.2. Peak-aware loss

To reduce under-estimation at peak:

```text
L_peak = mean(peak_mask * asymmetric_error)
```

In which under-estimation is punished more severely than over-estimation.

### 5.3. Night physical loss

```text
L_night = mean(night_mask * ReLU(y_hat - epsilon))
```

The goal is to reduce the night positive leakage, but not make the entire contribution a "night mask".

### 5.4. No-harm / gain loss

So the adapter doesn't break the well-foreseen backbone points:

```text
L_noharm = mean(ReLU(|y_hat - y| - |y_base_or_mask - y| - margin))
```

This loss is particularly useful when NWP interferes in the partly cloudy regime.

### 5.5. Router regularization

The router should avoid collapse but should not press the uniform too tightly:

```text
L_router = weak entropy or load-balancing regularization
```

In paper, entropy should only be a secondary regularization, not a primary claim.

## 6 NWP provenance and safe writing

The current NWP comes from the Open-Meteo Historical Forecast API. These are fields from the numerical weather forecast model, not measured at the plant. However, the current CSV is not stored `forecast_run_time` or `forecast_hour`.

So the paper shouldn't claim:

```text
strict operational day-ahead NWP backtest
```

Unless we rebuild the data with run-time metadata.

How to write safe:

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

The explanation:

- NWP has a signal but does not stick to the measurement.
- Not like reanalysis or measurement leakage.
- But sanity checks don't replace run-time provenance.

## 7. Experimental design

### 7.1. Main setting

The main setting:

- horizon: 24h;
- target: AC power primary;
- backbone frozen;
- backbones: iTransformer, LSTM, DLinear;
- test split: 2026;
- NWP: 24 future valid-time offsets, 13 variables per offset.

### 7.2 Baselines needed

| ID | Variant | What it means |
|---|---|---|
| A | Backbone only | The original baseline |
| B | Backbone + daylight mask | Check for improvement by physical mask |
| C | NWP standalone / NWP MLP | Measure the proper quality of the NWP |
| D | Fixed blend lambda=0.9 | Simple blend, no router |
| E | Scalar Source Trust Gate | NWPTrustGatedAdapter is up and running |
| F | Regime MoE no NWP | MoE test has no future weather. |
| G | Full Regime Trust MoE | The main method |

The two most important comparisons:

```text
G > E => MoE regime specialization has value beyond the scalar trust.
G > F => NWP has value outside of pure MoE.
```

### 7.3. Metrics

The main metric:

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

Report at least:

| Regime | Purpose |
|---|---|
| Night | Check the physical envelope |
| Morning ramp | Limitation/tuning current target |
| Noon/peak | Proof of peak correction |
| Evening ramp | The MoE regime is the strongest winner right now. |
| Clear | NWP radiation is reliable |
| Partly/cloudy | NWP has noise and cloud timing uncertainty. |

The narrative point should be emphasized:

```text
NWP is not uniformly believed during the day.
The router learns when the NWP is more reliable than the backbone.
The evening ramp is the strongest evidence for the current contribution of the MoE.
The morning ramp is currently weak and should be reported as a limitation/tuning target.
```

## 8. Theoretical motivation

### 8.1. Optimal trust weight

Suppose in the regime `R`:

```text
y_base = y + eps_base
y_nwp  = y + b_R + eps_nwp
```

With:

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

It means:

- If the NWP was credible in that regime, `lambda*` it decreased.
- If the NWP bias/noise is high, `lambda*` it increases.
- Because reliability varies with the regime, a global lambda is suboptimal.

### 8.2. Regime-conditioned MoE dominance

If each regime has different optimal blending:

```text
sum_k pi_k MSE_k(lambda*_k)
<=
sum_k pi_k MSE_k(lambda*_global)
```

Strict inequality occurs when `lambda*_k` differences between regimes have a positive probability.

Here's the mathematical justification for the MoE router:

```text
Regime-conditioned router approximates lambda*(R, x, h).
```

## 9 Main claim for paper

Claim should be used:

> We propose a lightweight Regime-Conditioned Trust MoE Adapter that fuses SCADA-history and NWP-derived physics experts through interpretable regime-dependent routing. The method improves over daylight masking and scalar trust blending across multiple frozen backbones, while revealing when NWP contributes most to solar forecasting.

Sub-claims:

- NWP/MoE It really helps during the day, most notably at evening ramps, clear-sky and selected peak regimes.
- The morning ramp is still a limitation.
- MoE helps because source reliability varies with regime; fixed or scalar blending is not enough.
- The adapter is model-agnostic and lightweight, with no need to repair the backbone.
- Router weights have a physical interpretation.

Claims should not be used:

- No claim that NWP is strictly operational unless rebuilt point-in-time.
- No claim cloud regime has been fully resolved.
- Avoid claiming that the mixture of experts improves every metric for every backbone.
- No claim improvement based solely on night MAE.

## 10. Contribution of expectations

1. A Regime-Conditioned Trust MoE Adapter for solar forecasting.
2. A NWP-derived physics expert combined with a SCADA-history backbone expert.
3. An expert-routing mechanism studies source reliability according to horizon/regime.
4. Ablation separates the value of NWP from the value of MoE.
5. Regime analysis shows where the NWP helps, where it doesn't.

## 11. Possible article name

The strongest title:

```text
SolarTrust-MoE: Regime-Conditioned Expert Routing for NWP-Aware Solar Power Forecasting
```

Other options:

- Regime-Conditioned Trust Mixture-of-Experts for NWP-Aware Solar Power Forecasting
- NWP-Aware Trust-Gated Mixture-of-Experts Adapters for Solar Power Forecasting
- Learning When to Trust Weather Forecasts: A Regime-Aware MoE Adapter for Solar Power Prediction

## 12 The next step

The order should be:

1. Implement `RegimeTrustMoEAdapter` as a small extension of `NWPTrustGatedAdapter`.
2. Keep the current scalar trust gate as baseline E.
3. Run the iTransformer first to check G > E.
4. If it's okay, run LSTM and DLinear.
5. Added ablation `Regime MoE no NWP`.
6. Update the paperwork with:
   - mask-only;
   - scalar source trust;
   - regime MoE no NWP;
   - full regime trust MoE.

Go/no-go:

```text
If the Full Regime Trust MoE wins the Scalar Trust Gate over the MAE or Peak/Morning regime,
The new proposal would be worth pushing into paper.

If it doesn't win the global MAE but it wins morning/peak and routing is easy to interpret,
You can still use it as the main method, but you have to write carefully.
```
