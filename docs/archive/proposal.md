# Research Proposal: Physics-Guided MoE Adapter for Solar Power Forecasting Backbones

## 1. Motivation

This proposal targets a publication direction that introduces an effective, model-agnostic technique for solar power forecasting, rather than a full proprietary forecasting architecture.

The commercial forecasting system can remain closed-source and maintained as a product for industrial partners. The research contribution proposed here is a lightweight module that can be attached to existing time-series forecasting backbones such as PatchTST, iTransformer, TimesNet, TimeKAN, TimeXer, TSMixer, TiDE, and DLinear.

The central idea is that photovoltaic power generation is not governed by a single homogeneous temporal regime. Instead, the plant operates under multiple physical regimes:

- night-time zero or near-zero generation;
- morning ramp-up and evening ramp-down;
- clear-sky high-radiation generation;
- cloudy or intermittent-radiation periods;
- high-temperature efficiency degradation;
- possible inverter derating or abnormal operation.

Generic time-series models often learn an averaged representation across these regimes. This causes common forecasting failures: non-zero night predictions, peak underestimation, poor ramp tracking, and unstable forecasts during cloudy conditions.

The proposed publication direction is therefore:

> A physics-guided mixture-of-experts adapter that improves existing forecasting backbones by specializing forecast correction across solar operating regimes.

## 2. Core Design Decisions

Before implementation, two technical decisions should be fixed early because they affect the entire experimental design.

### 2.1. Adapter Attachment: Post-Hoc Correction

The recommended design is a post-hoc correction adapter:

```text
X -> Backbone -> Y_base
X, P_physics -> MoE Adapter -> Delta_Y
Y_pred = Y_base + Delta_Y
```

This is the cleanest design for the intended publication positioning.

Advantages:

- the backbone is not structurally modified;
- the method remains genuinely model-agnostic;
- the same adapter interface can be used for PatchTST, iTransformer, TimesNet, TimeKAN, TimeXer, TSMixer, TiDE, and DLinear;
- reviewers cannot object that some backbones do not expose compatible hidden states;
- released research code can remain independent from the proprietary commercial architecture.

This means the adapter only needs:

- the input window `X`;
- physics-aware features `P_physics`;
- the baseline forecast `Y_base`.

It does not require internal hidden states from the backbone.

### 2.2. Backbone Training Protocol: Frozen vs Joint Fine-Tuning

The main scientific question is whether the improvement comes from the adapter itself or from additional training of the backbone.

Therefore, the experiments should report two settings:

| Setting | Description | Role in Paper |
|---|---|---|
| Frozen Backbone + Adapter | Train the baseline first, freeze it, then train only the adapter | Cleanest evidence that the adapter adds value |
| Joint Fine-Tuning + Adapter | Fine-tune backbone and adapter together | Measures best achievable performance |

The primary claim should rely on the frozen-backbone setting. Joint fine-tuning can be reported as an upper-bound or practical deployment setting.

This separation makes the result easier to defend:

- if frozen-backbone performance improves, the adapter is genuinely useful;
- if joint fine-tuning improves further, the adapter is also useful in production-oriented training;
- reviewers can see that the method is not simply benefiting from extra fine-tuning.

One edge case should be noted in the paper: for very simple backbones such as DLinear, the difference between frozen-backbone and joint fine-tuning may be small because the backbone itself is only a lightweight linear projection. Similar results across the two settings for DLinear should therefore not be interpreted as a failure of the adapter.

### 2.3. Number of Experts: Start With 3

Given roughly 7,000 training samples, the recommended default is 3 experts rather than 5.

Three experts map cleanly to the most physically distinct regimes:

| Expert | Physical Trigger | Interpretation |
|---|---|---|
| Night Expert | Radiation near zero; night-time hour encoding | Suppress positive night predictions and handle auxiliary consumption |
| Clear-Sky Expert | High radiation mean, low radiation standard deviation | Stable radiation-power mapping |
| Transient Expert | High radiation standard deviation, fast radiation change, or transition hours | Handle cloud intermittency, volatile output, and morning/evening ramps |

This setting has several advantages:

- lower overfitting risk;
- lower probability of router collapse;
- easier routing-weight visualization;
- cleaner post-hoc physical interpretation;
- enough capacity to test the regime-specialization hypothesis.

A 5-expert version can be included later as an ablation, but the first implementation and main paper setting should use 3 experts.

### 2.4. Router Input Design: Hybrid Physics Features

The router input is the most important technical detail behind the phrase "physics-guided".

There are three possible designs:

| Option | Description | Trade-off |
|---|---|---|
| Raw features | Feed `P_physics` directly into an MLP router | Simple, easy to implement, but weaker physical justification |
| Engineered regime indicators | Build explicit indicators such as `daylight_mask`, `cloud_index`, and `ramp_indicator` | More physically interpretable, but more feature-engineering dependent |
| Hybrid | Use raw physics features plus a small number of engineered indicators | Best balance between simplicity, performance, and interpretability |

The recommended choice is the hybrid design.

The router should receive raw physical variables:

- radiation mean/max/std from available radiation sources;
- hour and month cyclic features;
- module temperature and air temperature;
- humidity and wind speed;
- baseline forecast summary statistics from `Y_base`.

Including `Y_base` gives the router information about what the backbone already predicts. However, this creates a dependency on baseline forecast quality. For weaker backbones such as DLinear, `Y_base` may be noisy and can potentially mislead the router. Therefore, the experiments should include an ablation without `Y_base` in the router input.

It should also receive a small number of engineered regime indicators:

| Indicator | Suggested Definition | Purpose |
|---|---|---|
| `daylight_score` | Soft function of radiation mean/max or solar elevation proxy | Separates night from daytime |
| `cloud_variability_score` | Normalized radiation standard deviation or coefficient of variation | Detects intermittent cloud conditions |
| `ramp_score` | Gradient of radiation over the last N hours of the lookback window, combined with hour cyclic features | Detects morning/evening ramps without using future information |

The `ramp_score` must be computed only from the historical lookback window, not from the forecast horizon. This keeps the method fully causal and avoids data leakage, especially for long horizons such as 96H and 168H.

This design keeps the method easy to reproduce while making the routing mechanism physically meaningful enough to support the paper's main claim.

### 2.5. Expert Architecture: Residual MLP

Each expert predicts a correction term `Delta_Y`, not a full forecast. Since the correction is usually smaller than the baseline forecast, the expert should be lightweight and stable.

Three candidate expert architectures are:

| Option | Description | Trade-off |
|---|---|---|
| Shallow MLP | Two-layer MLP with ReLU or GELU | Simple and parameter-efficient |
| Residual MLP | MLP correction block with skip-friendly initialization | Stable for learning small corrections |
| Lightweight Attention | Attention over patches of `Y_base` or input summaries | More expressive, but higher overfitting risk |

The recommended default is Residual MLP.

The reason is that the adapter should improve the baseline without damaging strong backbone predictions. A residual expert can more easily learn near-zero correction when the baseline is already good:

```text
Delta_Y_i = Expert_i(X_summary, Y_base_summary)
Y_pred = Y_base + sum_i g_i * Delta_Y_i
```

Implementation details:

- use a small 2-layer or 3-layer MLP per expert;
- use GELU or ReLU activation;
- use dropout for regularization;
- initialize the final projection near zero so the adapter starts close to `Y_pred = Y_base`;
- keep all experts parameter-matched when comparing 3-expert and 5-expert variants.

Lightweight attention can be tested as a later ablation, but it should not be the first implementation because the dataset is small and the adapter's role is correction rather than full temporal modeling.

## 3. Proposed Technique

### 3.1. High-Level Concept

The proposed method is not a full model architecture. It is an adapter placed on top of, or alongside, an existing forecasting backbone.

Given an input time series `X`, a baseline model first produces an initial forecast:

```text
Y_base = Backbone(X)
```

A lightweight Mixture-of-Experts adapter then predicts a correction term:

```text
Delta_Y = MoE_Adapter(X, P, Y_base)
Y_pred = Y_base + Delta_Y
```

where `P` denotes physics-aware routing features derived from solar and weather variables, such as radiation, radiation variability, hour of day, module temperature, humidity, wind speed, and daylight indicators.

This design keeps the backbone unchanged. The contribution is a plug-in technique that can be applied consistently across multiple models.

### 3.2. Physics-Guided Router

The router decides how much each expert contributes to the final correction. Instead of relying only on latent neural features, the router receives physically meaningful features:

- `RADIATION_mean`, `RADIATION_max`, `RADIATION_std`;
- `Global Radiation_mean/max/std`;
- `Plant_INV_Radiation_mean/max/std`;
- `hour_sin`, `hour_cos`;
- daylight mask or solar elevation proxy;
- `Plant_Module_Temp_mean`;
- `Global Temperature_mean`;
- `Global Humidity_mean`;
- `Global Wind Speed_mean`;
- optional clear-sky index if site coordinates and clear-sky irradiance are available.

The routing weights are computed as:

```text
g = softmax(Router(P))
```

The final correction is:

```text
Delta_Y = sum_i g_i * Expert_i(X, Y_base)
```

A top-k routing variant can also be tested:

```text
Delta_Y = sum_{i in TopK(g)} g_i * Expert_i(X, Y_base)
```

For this dataset size, the main setting should use 3 experts. A 5-expert version can be tested only as an ablation.

### 3.3. Candidate Expert Specialization

The experts are not manually hard-coded, but the routing features encourage interpretable specialization.

Possible operating regimes:

| Expert | Intended Regime | Physical Pattern |
|---|---|---|
| Night Expert | Night or very low radiation | Power should be zero or slightly negative due to auxiliary consumption |
| Clear-Sky Expert | High radiation, low radiation variance | Stable radiation-power mapping |
| Transient Expert | High radiation standard deviation, fast radiation change, or transition hours | Intermittent cloud cover, volatile output, and fast ramping |

The paper should avoid claiming that experts are strictly assigned by rules. Instead, it should show post-hoc analysis that learned routing weights correlate with physical regimes.

## 4. Training Objective

The adapter can be trained with a composite objective. The goal is to improve normal error metrics while reducing physically implausible predictions.

### 4.1. Forecasting Loss

Use a standard forecasting loss such as MAE, Huber, or L1:

```text
L_forecast = MAE(Y_true, Y_pred)
```

MAE is preferable to MSE because photovoltaic power contains many zero-valued night samples and sharp daytime peaks.

### 4.2. Peak-Aware Asymmetric Loss

To reduce peak underestimation, add an asymmetric penalty:

```text
e = Y_true - Y_pred
L_asym = mean(max(alpha * e, (alpha - 1) * e))
```

With `alpha > 0.5`, underestimation is penalized more heavily than overestimation. For example, `alpha = 0.8` penalizes underestimation about four times more strongly than overestimation.

The asymmetric term can be applied only during daylight or high-radiation periods:

```text
L_peak = w_peak * L_asym
```

where `w_peak` increases when radiation or true power is high.

### 4.3. Night-Time Physical Constraint

To reduce physically invalid night predictions:

```text
L_night = mean(mask_night * ReLU(Y_pred - epsilon))
```

where `mask_night = 1` when radiation is near zero or solar elevation is below the horizon, and `epsilon` is a small tolerance.

This does not need to force all night values to exactly zero, since small negative values may appear due to auxiliary consumption.

### 4.4. AC/DC Consistency Loss

If the model predicts both AC and DC targets, add a physical consistency term:

```text
L_acdc = mean(|AC_pred - eta * DC_pred|)
```

where `eta` can be:

- a learned bounded efficiency factor;
- a fixed empirical average;
- a time-varying estimate derived from historical AC/DC ratio.

The constraint should allow tolerance because real inverter behavior includes measurement noise, curtailment, auxiliary consumption, and derating.

### 4.5. Router Regularization

To prevent routing collapse, add a load-balancing or entropy regularization term:

```text
L_balance = balance_loss(g)
```

The full objective:

```text
L_total = L_forecast
        + lambda_peak * L_peak
        + lambda_night * L_night
        + lambda_acdc * L_acdc
        + lambda_balance * L_balance
```

The exact weighting coefficients should be selected on the validation set.

## 5. How This Differs From a Full Proposed Model

This proposal deliberately avoids introducing a new end-to-end forecasting model as the main contribution.

Instead, the contribution is:

- a lightweight adapter;
- a physics-guided routing mechanism;
- a solar-specific training objective;
- a model-agnostic improvement framework;
- an evaluation protocol that measures physical forecast quality.

This allows the publication to demonstrate scientific value without disclosing the proprietary commercial architecture.

The commercial product may still use a stronger private model internally, but the publication can remain centered on the adapter and training framework.

## 6. Experimental Design

### 6.1. Dataset

Use the processed hourly dataset:

```text
final_dataset_hourly_2025_2026_timefeatures.csv
```

Dataset summary:

- frequency: 1 hour;
- duration: 01/01/2025 00:00 to 28/02/2026 23:00;
- total samples: 10,176;
- features: 29;
- targets: `sum AC_mean`, `sum DC_mean`, and optionally max/min/std variants.

Use chronological splitting:

| Split | Ratio | Purpose |
|---|---:|---|
| Train | 70% | Model fitting |
| Validation | 10% | Hyperparameter and loss weight selection |
| Test | 20% | Final future-period evaluation |

No shuffle should be used.

### 6.2. Forecast Horizons

Evaluate multiple horizons:

- 24H;
- 48H;
- 96H;
- 168H.

The long-horizon setting is especially important because physical constraints and regime specialization may provide stronger benefits as the prediction horizon increases.

### 6.3. Backbones

Apply the proposed adapter to several existing models:

| Baseline | Comparison |
|---|---|
| PatchTST | PatchTST vs PatchTST + proposed adapter |
| iTransformer | iTransformer vs iTransformer + proposed adapter |
| TimesNet | TimesNet vs TimesNet + proposed adapter |
| TimeKAN | TimeKAN vs TimeKAN + proposed adapter |
| TimeXer | TimeXer vs TimeXer + proposed adapter |
| TSMixer | TSMixer vs TSMixer + proposed adapter |
| DLinear | DLinear vs DLinear + proposed adapter |

The main claim should be based on relative improvement over each model's own baseline, not only absolute ranking.

### 6.4. Metrics

Use standard forecasting metrics:

- MAE;
- RMSE;
- nMAE normalized by peak plant capacity;
- R2.

Add solar-specific physical metrics:

| Metric | Purpose |
|---|---|
| Night Violation Rate | Measures non-zero positive predictions at night |
| Night MAE | Measures night-time forecast quality |
| Peak Underestimation Error | Measures errors on top-power periods |
| Ramp MAE | Measures morning/evening transition performance |
| Cloudy-Hour MAE | Measures performance when radiation variability is high |
| AC/DC Consistency Error | Measures physical consistency between predicted AC and DC |

These additional metrics are important because a model can have good global MAE while still producing physically poor solar forecasts.

## 7. Ablation Study

A good publication needs ablations that isolate the value of each component.

Suggested ablations:

| Variant | Purpose |
|---|---|
| Baseline only | Original model |
| Baseline + frozen post-hoc adapter | Tests adapter value without modifying the backbone |
| Baseline + joint fine-tuned adapter | Tests best achievable performance |
| Baseline + generic MoE | Tests whether MoE alone helps |
| Baseline + physics-guided router | Tests value of physical routing features |
| Baseline + peak-aware loss | Tests peak correction |
| Baseline + night constraint | Tests night violation reduction |
| Baseline + AC/DC consistency | Tests multi-target physical consistency |
| 3 experts vs 5 experts | Tests whether additional regimes help or overfit |
| Full proposed framework | Final method |

This design can show that the improvement is not only due to additional parameters, but due to physics-guided specialization.

## 8. Expected Contributions

The paper can claim the following contributions:

1. A model-agnostic Physics-Guided MoE Adapter for photovoltaic power forecasting.
2. A routing mechanism that uses solar operating conditions to specialize forecast correction.
3. A composite training objective that addresses peak underestimation, night-time violations, and AC/DC consistency.
4. A systematic evaluation across modern time-series forecasting backbones.
5. Solar-specific metrics that expose physical forecast failures hidden by generic MAE/RMSE.

## 9. Candidate Paper Titles

Possible titles:

- Physics-Guided Mixture-of-Experts Adapters for Solar Power Forecasting
- Solar-MoE: Regime-Aware Forecast Correction for Photovoltaic Power Prediction
- Model-Agnostic Physics-Guided Adapters for Solar Time-Series Forecasting
- Improving Time-Series Forecasting Backbones with Solar Regime-Aware Expert Routing

The strongest and clearest title is:

```text
Physics-Guided Mixture-of-Experts Adapters for Solar Power Forecasting
```

## 10. Publication Positioning

The paper should be positioned carefully:

- Do not present the commercial system as the proposed model.
- Do not disclose the full production architecture.
- Present the adapter as a general enhancement method.
- Demonstrate improvements on public or anonymized industrial data.
- Emphasize compatibility with existing state-of-the-art forecasting backbones.

Suggested framing:

> Rather than proposing another standalone forecasting backbone, this work studies how physical operating regimes in solar generation can be used to improve existing time-series forecasting models through a lightweight expert-routing adapter.

## 11. Risks and Mitigation

| Risk | Mitigation |
|---|---|
| Dataset is small for MoE | Use small experts, correction-only adapter, and regularization |
| Router collapse | Add entropy/load-balancing loss |
| Improvement is attributed to backbone fine-tuning | Make frozen-backbone results the primary claim |
| MoE improvement due only to more parameters | Compare with parameter-matched generic MLP adapter |
| Physical regimes are not cleanly separated | Use soft routing and post-hoc analysis instead of hard labels |
| Proprietary leakage | Publish adapter framework only, not production architecture |
| Reviewers ask for public reproducibility | Use at least one public PV dataset if possible, or release sanitized preprocessing/adapter code |

## 12. Recommended Next Step

The next practical step is to implement the adapter as a wrapper around one baseline first, preferably PatchTST or iTransformer:

```text
Baseline
Baseline + generic MLP adapter
Baseline + generic MoE adapter
Baseline + physics-guided MoE adapter
Baseline + full physics-guided MoE adapter and composite loss
```

The first implementation should use:

- post-hoc correction;
- frozen backbone as the primary setting;
- 3 experts;
- 24H and 168H horizons first.

If this shows consistent improvement, expand to other backbones and prepare the full benchmark.
