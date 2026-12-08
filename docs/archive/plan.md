> **Historical notes.**These materials describe earlier experiments. See the current [paper](../../report/report.pdf) for the final evaluation.

# Publication Plan: SolarTrust-MoE

## 1. Objective

New publication objectives:

> SolarTrust-MoE is a Regime-Conditioned Trust Mixture-of-Experts Adapter for solar forecasting, combining SCADA-history backbone expert and NWP-derived physics expert with a router learning source reliability according to horizon/regime.

Point to prove:

- It's not just a daylight mask.
- It's not just an additional NWP feature.
- It's not just scalar blending between the backbone and the NWP.
- MoE has a real role: regime-specific experts are better than scalar trust gates or at least significantly improved on morning/peak/cloud regimes.
- NWP has a real role: full NWP-aware MoE is better than Regime MoE without NWP.

## 2. Method Framing

### 2.1. Current baseline

The current adapter is scalar source-trust MoE:

```text
y_base = frozen_backbone(X_scada)
y_nwp  = NWP physics prior
lambda = trust_gate(y_base, y_nwp, X_nwp)
y_hat  = daylight_mask * [lambda*y_base + (1-lambda)*y_nwp + delta]
```

Role in the paper:

- strong baseline;
- demonstrate that the NWP source expert has a signal;
- Prove learned trust is better than fixed blending.

### 2.2. Proposed main method

The main method should be Regime-Conditioned Trust MoE:

```text
For each horizon h:
  z_h = [y_base_h, y_nwp_h, |y_base_h-y_nwp_h|,
         NWP radiation/cloud/rain, time/daylight/ramp features]

  w_h = softmax(router(z_h))       # K regime expert weights

  E_{h,k} = lambda_{h,k}*y_base_h
          + (1-lambda_{h,k})*y_nwp_h
          + delta_{h,k}

  y_hat_h = daylight_mask_h * sum_k w_{h,k} E_{h,k}
```

Recommended K:

| Expert | Regime | Expected behavior |
|---|---|---|
| `E_night` | night / very low radiation | physical envelope, near-zero power |
| `E_ramp` | morning or transition | NWP-heavy correction |
| `E_clear` | clear/noon/high radiation | backbone-heavy plant calibration |
| `E_cloud` | cloudy/uncertain | robust no-harm correction |

Keep it light:

- 4 expert heads only.
- Each expert is a tiny blend/correction head.
- Backbone frozen for primary claim.
- No new temporal backbone.

## 3. Current Evidence

### 3.1. Scalar trust gate results

Current `NWPTrustGatedAdapter` already beats mask-only across 3 backbones at h24.

AC-only results from `result_4.2.txt`:

| Backbone | Mask-only | Scalar Trust | Gain vs Mask | Day gain | Peak gain | lambda gap |
|---|---:|---:|---:|---:|---:|---:|
| iTransformer | 24,541 | 23,218 | -5.4% | -4.6% | -3.5% | 0.527 |
| LSTM | 25,671 | 24,067 | -6.2% | -5.9% | -5.2% | 0.607 |
| DLinear | 25,548 | 25,016 | -2.1% | -2.1% | -12.3% | 0.334 |

Stability from `result_4.3.txt`:

- iTransformer: 23,236 +/- 9 W.
- LSTM: 24,046 +/- 32 W.
- DLinear: 24,591 +/- 67 W.
- Full Trust beats mask-only under mean + 2 std for all 3 backbones.

Earlier scalar-trust regime result from `result_4.4.txt`:

- Morning ramp is strongest daytime gain:
  - iTransformer: +13.9%.
  - LSTM: +17.3%.
  - DLinear: +4.5%.
- Trust pattern is physically meaningful:
  - night < morning < evening < noon.
- Cloud adaptation is positive but still modest.

### 3.2. Interpretation

Current results are strong enough to justify NWP-aware source trust.

But for a MoE-centered paper, next step is to show:

```text
Regime-conditioned MoE adds value beyond scalar source trust.
```

## 4. NWP Provenance

Status from `result_4.1.txt`:

- Current NWP source: Open-Meteo Historical Forecast API, GFS fields.
- The data are archived numerical weather model fields, not SCADA measurements.
- Current CSV does not include `forecast_run_time`, `model_run_time`, or `forecast_hour`.
- Historical Forecast API is a stitched valid-time forecast-model series.
- Therefore current results should be framed as archived model-weather assisted forecasting, not strict operational point-in-time NWP backtesting.

Paper-safe wording:

```text
We use archived GFS model-weather fields from Open-Meteo Historical Forecast API.
The current CSV does not preserve model run time and forecast-hour metadata;
therefore, the experiments should be interpreted as archived model-weather
fusion rather than a strict point-in-time operational NWP backtest.
```

Sanity check:

- NWP GHI vs SCADA radiation: corr ≈ 0.72, R2 ≈ 0.52.
- This is informative but imperfect.
- It is not suspiciously close to measured radiation.
- It does not prove strict run-time validity.

Open decision:

- Cautious route: keep current results and use careful wording.
- Strict route: rebuild NWP with explicit `model_run_time` and `forecast_hour`.

## 5. Required Experiments

### 5.1. Implement Regime Trust MoE

Target file:

- `code/adapter/regime_trust_moe.py`

Factory/API:

- `RegimeTrustMoEConfig`
- `RegimeTrustMoEAdapter`
- `RegimeTrustMoEOutput`
- `build_regime_trust_moe_adapter`

Acceptance criteria:

- [x] Supports frozen backbone input like current NWP adapter.
- [x] Uses 24 x 13 NWP features for h24.
- [x] Supports `horizon <= nwp_lead_times`.
- [x] Outputs prediction, router weights, routed trust weights, expert lambdas, residuals.
- [x] Has clear config for `num_experts=4`.
- [x] Parameter count remains lightweight.

Status:

- Implemented in `code/adapter/regime_trust_moe.py`.
- Smoke test passed: forward, backward, route-weight normalization and gradient flow.
- Registered in `code/adapter/__init__.py`.
- Output includes both `route_weights` for MoE analysis and `trust_weights = sum_k w_k lambda_k` for scalar trust diagnostics.
- Existing NWP ablation scripts still need explicit Regime Trust MoE variants for Section 5.2.

### 5.2. Ablation Table For MoE Contribution

Minimum variants:

| ID | Variant | Purpose |
|---|---|---|
| A | Backbone only | original baseline |
| B | Backbone + daylight mask | "just physical mask" baseline |
| C | NWP standalone / NWP MLP | NWP signal alone |
| D | Fixed blend lambda=0.9 | simple non-router fusion |
| E | Scalar Source Trust Gate | current `NWPTrustGatedAdapter` |
| F | Regime MoE no NWP | MoE without future weather |
| G | Full Regime Trust MoE | proposed method |

Core comparisons:

- `E > B`: NWP source trust improves over mask.
- `G > E`: Regime MoE improves over scalar trust.
- `G > F`: NWP matters beyond MoE structure.
- `F > B` or `F ~= B`: tells how much MoE alone contributes.

Acceptance criteria:

- [x] Full Regime Trust MoE beats scalar trust on at least one primary axis:
  - global AC MAE, or
  - Peak MAE, or
  - Morning ramp MAE.
- [x] Full Regime Trust MoE does not significantly harm Day MAE.
- [x] Full Regime Trust MoE beats Regime MoE no NWP.
- [x] If scalar trust remains best on global MAE, report honestly and use regime-specific gains if strong.

Status:

- Completed in `result_5.2.txt`.
- PASS after symmetry-breaking Regime Trust MoE update.
- Full MoE beats Scalar Trust on global MAE: 22,789 vs 23,238 (+449 W, +1.9%).
- Full MoE beats Scalar Trust on Day MAE: 45,263 vs 46,512 (+1,249 W, +2.7%).
- Full MoE beats Scalar Trust on Peak MAE: 49,613 vs 51,855 (+2,242 W, +4.3%).
- Full MoE beats Scalar Trust on RMSE and R2: 48,863 / 0.910 vs 51,038 / 0.902.
- Router is no longer uniform:
  - Night route: night expert 0.503.
  - Day route: clear+cloud experts 0.775.
- Caveat: Full MoE is worse on Night MAE: 471 vs 124.
- Paper claim should emphasize daytime/peak improvement beyond scalar trust while reporting the Night trade-off honestly.

### 5.3. Multi-Backbone Run

Backbones:

- iTransformer first.
- LSTM second.
- DLinear third.

Run order:

1. iTransformer h24 smoke test. Done.
2. iTransformer h24 full ablation. Done: Full MoE beats Scalar Trust.
3. LSTM h24 full method and key baselines. Done: Full MoE beats Scalar Trust.
4. DLinear h24 full method and key baselines. Done: Full MoE beats Scalar Trust.
5. Multi-seed after regime analysis.

Acceptance criteria:

- [x] Main method beats mask-only for all 3 backbones.
- [x] Main method beats scalar trust for at least 2/3 backbones or gives clear regime gains.
- [x] DLinear can be described as "modest but consistent" if gain is small.

Status:

- Completed in `result_5.3.txt`.
- Full MoE beats Scalar Trust on all three backbones:
  - iTransformer: 23,238 -> 22,789 (+1.9%).
  - LSTM: 24,075 -> 23,495 (+2.4%).
  - DLinear: 25,018 -> 22,431 (+10.3%).
- DLinear benefits most, suggesting explicit regime/source routing helps simple backbones with less built-in regime capacity.
- Router behavior is physically meaningful across all backbones:
  - night expert dominates at night;
  - clear/cloud experts dominate daytime routing.
- Caveat: Night MAE remains a weak point for Full MoE in some backbones because night expert route weight is not 100%.

### 5.4. Regime Analysis

Must report:

| Regime | Why |
|---|---|
| Night | physical envelope |
| Morning ramp | limitation/tuning target for current MoE |
| Noon/peak | peak correction |
| Evening ramp | strongest current MoE win |
| Clear | NWP radiation reliable |
| Partly/cloudy | cloud timing uncertainty |

Metrics:

- AC MAE.
- Peak MAE.
- Morning ramp MAE.
- Router weights `w_k`.
- Expert trust weights `lambda_{k}`.

Acceptance criteria:

- [x] Router weights correlate with intended regimes.
- [x] Morning ramp result is reported honestly, even though it regresses.
- [x] Cloud-regime limitation is stated honestly.

Status:

- Completed in `result_5.4.txt`.
- Evening ramp is the strongest MoE win:
  - iTransformer: +12.5%.
  - LSTM: +12.5%.
  - DLinear: +22.9%.
- Morning ramp regresses:
  - iTransformer: -9.6%.
  - LSTM: -8.7%.
  - DLinear: -2.2%.
- Noon/peak is consistently positive: +1.2% to +3.4%.
- Clear-sky is consistently positive across all backbones: +3.1% to +11.0%.
- Cloud regimes are mixed, especially partly/mostly cloudy, due to cloud timing uncertainty.
- Router behavior is interpretable:
  - night expert dominates night (64-88%);
  - clear/cloud experts dominate noon/day (82-91%);
  - ramp expert is active in morning (30-46%) but not yet effective enough.
- Important caveat: night expert lambda can collapse toward trusting the backbone, especially for iTransformer/LSTM. This explains Night MAE regression and should be reported as a training-dynamics limitation.

### 5.5. Multi-Seed Stability

Status:

- Completed in `result_5.5.txt`.
- PASS across 3 seeds x 3 backbones.
- Full MoE beats Scalar Trust with conservative `mean + 2*std` on every backbone:
  - iTransformer: 22,646 +/- 69, and 22,784 < 23,238.
  - LSTM: 23,481 +/- 161, and 23,803 < 24,075.
  - DLinear: 22,899 +/- 326, and 23,551 < 25,018.
- Router behavior is stable:
  - `w_night(night)` = 0.69-0.82 with std 0.05-0.08.
  - `w_clear+cloud(day)` = 0.63-0.69 with std 0.01-0.07.
- Night regression is systematic:
  - iTransformer: 438 +/- 9 W.
  - LSTM: 385 +/- 3 W.
  - DLinear: 348 +/- 5 W.
- Interpretation: SolarTrust-MoE is stable enough for paper; Night regression should be reported as a limitation or addressed with a small optional loss ablation.

- Seeds: 42, 123, 456.
- Backbones: iTransformer, LSTM, DLinear.

Report:

- MAE mean +/- std.
- Peak MAE mean +/- std.
- Morning ramp MAE mean +/- std.
- Router regime-weight mean +/- std.

Acceptance criteria:

- [x] Gains are not seed artifacts.
- [x] Router behavior is stable enough for interpretation.

## 6. Theory Section

### Theorem 1: optimal trust under regime-dependent reliability

Within regime `R`:

```text
y_base = y + eps_base
y_nwp  = y + b_R + eps_nwp
```

MSE-optimal scalar trust:

```text
lambda*(R)
  = (sigma_nwp^2(R) + b_R^2)
    /
    (sigma_base^2(R) + sigma_nwp^2(R) + b_R^2)
```

Interpretation:

- If NWP is reliable, trust shifts toward NWP.
- If NWP is noisy or biased, trust shifts toward backbone.
- Since reliability changes by regime, global lambda is suboptimal.

### Theorem 2: regime-conditioned expert routing dominance

Let `lambda*_k` minimize risk in regime `k`, and `lambda*_global` minimize pooled risk:

```text
sum_k pi_k MSE_k(lambda*_k)
<=
sum_k pi_k MSE_k(lambda*_global)
```

Strict inequality when optimal trust differs across regimes.

Paper interpretation:

```text
The MoE router approximates regime-conditioned optimal source trust.
```

## 7. Paper Claims

### Main claim

> SolarTrust-MoE improves solar forecasting by learning regime-conditioned expert routing between SCADA-history and NWP-derived physics experts, outperforming daylight masking and scalar source trust under multiple backbones.

### Claims to support with experiments

- NWP provides useful but imperfect future weather signal.
- Scalar trust gate already improves over mask-only.
- Regime MoE adds value by specializing source trust patterns.
- Evening ramp is the strongest current MoE-specific win, while clear/noon regimes are consistently positive.
- Morning ramp remains a limitation/tuning target.
- Cloudy/partly cloudy regimes remain difficult due to cloud timing uncertainty.

### Claims to avoid

- Do not claim strict operational NWP unless rebuilt with run metadata.
- Do not claim cloud regime is solved.
- Do not claim day average lambda should always favor NWP.
- Do not claim MoE wins every metric unless the final table proves it.

## 8. Paper Outline

1. Introduction
   - SCADA-only forecasting lacks future weather.
   - Mask-only fixes night but not daytime uncertainty.
   - Need to learn when to trust SCADA vs NWP.

2. Related Work
   - Solar forecasting with NWP.
   - Model output statistics and NWP bias correction.
   - Physics-guided forecasting.
   - Mixture-of-Experts and adapter-based time-series forecasting.

3. Method
   - Frozen backbone.
   - NWP-derived physics expert.
   - Scalar trust gate baseline.
   - Regime-conditioned Trust MoE.
   - Losses and physical constraints.

4. Theory
   - Optimal trust weight.
   - Regime-conditioned dominance.

5. Experiments
   - Dataset.
   - NWP provenance.
   - Baselines.
   - Main table.
   - Ablation.
   - Regime analysis.
   - Multi-seed stability.

6. Discussion
   - Where NWP helps.
   - Why scalar trust is strong.
   - Why MoE is still valuable.
   - Cloud timing limitation.

7. Limitations
   - NWP run-time provenance.
   - Single plant.
   - h24 primary.
   - Weather regimes in dry season.

8. Conclusion

## 9. Figures And Tables

Must-have:

- Architecture diagram: backbone expert, NWP expert, regime router, expert heads.
- Main multi-backbone table.
- Ablation table A-G.
- Morning/peak/cloud regime table.
- Router weight visualization by regime.
- Example forecast for morning ramp.

Nice-to-have:

- NWP GHI vs SCADA radiation scatter.
- Per-lead-time MAE.
- Expert lambda heatmap by hour and cloud cover.

## 10. Risk Register

| Risk | Severity | Mitigation |
|---|---|---|
| NWP point-in-time leakage suspicion | High | Use cautious provenance wording or rebuild with run metadata |
| Regime MoE does not beat scalar trust globally | High | Report scalar trust as strong baseline; emphasize regime gains only if real |
| MoE seems over-engineered | Medium | Keep 4 tiny experts, frozen backbone, small parameter count |
| NWP dominates contribution | Medium | Include Regime MoE no NWP and scalar trust baselines |
| Gains still partly night-driven | Medium | Always compare against mask-only; emphasize day/morning/peak metrics |
| Cloud routing weak | Medium | Treat as limitation and future work |
| Single plant | Medium | Position as industrial case study |

## 11. Immediate Next Steps

1. Start paper drafting:
   - Methods section for SolarTrust-MoE.
   - Experiments section with main table, ablation, regime analysis and stability.
   - Limitations section with NWP provenance and Night/Morning trade-offs.
2. Create method diagram:
   - frozen backbone expert;
   - NWP physics expert;
   - regime router;
   - four expert heads;
   - routed output.
3. Decide whether to tune night behavior as an optional ablation:
   - add light night no-harm, or
   - increase night router prior, or
   - leave as reported trade-off if tuning hurts Day/Peak.
4. Decide whether to tune morning ramp as an optional ablation:
   - separate morning/evening ramp priors, or
   - report morning ramp regression as limitation.
5. Replace unfair no-NWP baseline if the paper needs a cleaner NWP contribution ablation:
   - use y_base-only residual MoE, or
   - use time-of-day/daylight climatology as non-NWP prior.
6. Freeze paper narrative as SolarTrust-MoE > Scalar Trust across 3 backbones with stable routing, evening-ramp strength and night/morning trade-offs.

## 12. Done Criteria Before Manuscript

- [x] Scalar NWP trust gate beats mask-only across 3 backbones.
- [x] NWP provenance written with cautious wording.
- [x] Current multi-seed scalar trust result is stable.
- [x] Current regime analysis identifies morning ramp as strongest NWP/daytime gain.
- [x] Full MoE regime analysis identifies evening ramp as strongest MoE-specific gain.
- [x] Regime Trust MoE implemented.
- [x] Ablation includes scalar trust vs Regime Trust MoE.
- [x] Ablation includes Regime MoE no NWP.
- [x] Final claims calibrated after seeing whether Regime MoE beats scalar trust.
- [x] Multi-backbone Full MoE beats Scalar Trust.
- [x] Multi-seed Full MoE stability confirmed.
- [ ] Method diagram sketched.
