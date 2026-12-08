> **Historical notes.**These materials describe earlier experiments. See the current [paper](../../report/report.pdf) for the final evaluation.

# Read the Slide SolarTrust-MoE

This document explains the details of each slide in the file. `slide.html`, which helps the reader understand the contents, formulas, tables and diagrams on each slide. 1 Come on. 15 To capture the whole story of the research.

---

## Slide 1  Title

**Content on the slide:**Method names, short descriptive sentences, key parameters ( 458 kWp, 84.620 parameters, 4 expert branches), and a simple predictive flow diagram.

**Flow diagram reading:**This diagram summarizes the whole idea in 3 steps. Top row: SCADA history goes into the background model (frozen) → gives y _ base (the forecast has been adjusted according to the factory characteristics). Below: NWP prediction (radiation, clouds, temperature) → through the transition layer → gives y _ nwp (preliminary weather power prediction). These two sources converge into the "Trusted by Mode MoE" block where the router selects the right expert to mix. Here's the whole spirit of the method: two sources, a smart mix.

**Meaning of the figures:**458 kWp is the peak power of the Site VN plant at Ninh Thuận  a medium-sized plant. 84.620 is the total parameter of the  adapter very small compared to the backbone (usually from 200K to several million parameters). 4 The corresponding expert branch to 4 the physics mode will be explained in the following slides.

---

## Slide 2 Research engine

**Content on slide:**Two power comparison tables and blinds of the SCADA backbone and NWP forecast. A logic bar in the middle: "SCADA understands plant characteristics + NWP sees the future weather → Requires reliable mode routing".

**Reads two tables:**These are two symmetrical tables  each with columns "Strong" (blue) and "Blind" (red). Let's cross-read: the strength of SCADA is the blind spot of the NWP. And vice versa: the power of the NWP is the blind spot of SCADA. This symmetry shows that the two sources are perfectly complementary and that no source can replace the other source.

**The "low 3.200W at night" problem:**When the SCADA backbone is not masked during the day, it forecasts positive power at night  average around 3.200W. This is a physical error: at night GHI = 0 and right power = 0.

**The problem "NWP predicts GHI, not power":**GHI has a unit W/m², while we need to predict power with a unit W. The conversion from GHI to power is not simply multiplied by the area of the battery, but also depends on performance (temperature variation), angle of approach, wear, and inverter characteristics. So we need a calibration layer and this is why we can't use NWP alone.

**By logic:**These three logical steps are the "story" of the entire article: ( 1 ] SCADA understands the factory, ( 2 ] NWP sees the future weather, ( 3 ] therefore needs a mechanism to decide **when to believe who** and the answer depends on the physical mode (night ≠ noon ≠ many clouds).

---

## Slide 3  NWP data

**Content on slide:**Table of technical parameters of NWP data (left) and table 13 of weather variables (right).

**How to read the data tables:**
- **Open-Meteo Historical Forecast API**: This is a free API, which provides stored forecast data. Not real-time data.
- **GFS (Global Forecast System) **: the global forecast model of NOAA (US), running 4 times a day, with a resolution of ~ 0.25 ° (about 27 km at the equator).
- **24 lead times**: each time the forecast is given 24 steps, each step is separated 1 hours. Lead time 1 = forecast for 1 hours after, lead time 24 = forecast for 24 hours after.
- **Condition 11.64 °N, 108.94 °E**: the exact location of the Site VN plant, Ninh Thuận. Open-Meteo intrusion from the GFS grid at this point.

**Alert on provenance:**This is the key point for the article. The data are "archived forecast fields" i.e. forecast fields that have been stored from the past, not reanalysis data such as ERA5. The current CSV has no column `forecast_run_time`  i.e. it is not known exactly when the forecast was initiated. This means: **can't claim this is an operational day-ahead forecast backtest**. Use caution in your article.

**Table readings 13 change the weather:**
- Go away. 1-4GHI is the most important component. GHI is the total solar energy to the horizontal plane, directly proportional to the capacity. DNI is the direct radiation component when the sun is shining. Diffuse is the radiation diffusion important when there are thin clouds.
- From 5 to 8: cloud coverage. There are 4 indicators: total, low, medium, high. Low-level clouds are the fastest and strongest sunscreen. High-level clouds (ear clouds) have less effect on GHI. Having enough 3 clouds allows the model to distinguish between "thin clouds that do not have much effect" and "thick clouds that cover all the sun".
- Changes 9 - 13: additional weather variables. Temperature affects battery performance (high intensity → decreased performance). Humidity and rain signals bad weather.

**Total column number:**13 variable × 24 lead times = 312 NWP column. These columns are stored from position 29 onwards in the CSV (after 29 SCADA column).

---

## Slide 4  NWP: Instructions & Connection

**Content on slide:**Linked rule diagram (left) and visual chart GHI + Cloud Cover (right).

This is the most important logic of how data is organized. For every T hour, we take the NWP record with the same timestamp. NWP(T, h) contains forecasts for the time T+h. For example, at 08:00, the NWP forecasts GHI at 09:00 (lead 1), 10:00 (lead 2),..., 08:00 the next day (lead 24). SCADA provides history 24 hours earlier (from 08:00 the day before to 08:00 the present). Replace: 29 the SCADA column (past) + 312 the NWP column (future) = 341 the column for 1 the sample.

**For example:**4 The illustration line.1) using lead. 1  forecast immediately after the original time. ŷ(T+6) when 14:00 Use lead. 6 This is the sun's peak, the most important.12) when 20:00 Use lead. 12 It's late at night.24) using lead. 24 The farthest forecast.

**Reading the GHI chart.** Each bar shows predicted irradiance at a lead from 1 to 24 hours. Yellow and orange indicate high irradiance, while gray indicates low irradiance around dawn, dusk, and at night. GHI is near zero overnight, rises toward a noon peak of about 900 W/m², and drops again in the afternoon.

**Shadow cover chart reader:**The same column structure. Dark blue = thick clouds. Light blue = few clouds. This chart shows clouds that do not move in a fixed cycle  have moments when clouds rise suddenly (e.g. lead 11 - 14). This is the signal that the SCADA backbone **no** backbone only sees the past, does not know the cloud is coming.

---

## Slide 5  SCADA data

**Content on slide:**The subgroup table 29 features SCADA (left) and the data set parameters table merged_scada_nwp.csv (right).

**SCADA table readings:**Data is organized into 5 groups:
- **Radiation ( 12 column):**3 measurement source × 4 statistics (mean, max, min, std). The three sources are RADIATION, Global Radiation, and Plant _ INV _ Radiation  These are different sensors at the plant, each with its own characteristics.
- **AC and DC power (each type) 4 column:**AC is the power behind the inverter. DC is the power before the inverter. Both are targets. 102 The inverter is reconstituted.
- **Thermal-performance group ( 5 column):**Battery module temperature (directly affecting performance), ambient temperature, humidity, wind speed.
- **Cyclic time ( 4 column):**hour _ sin, hour _ cos, month _ sin, month _ cos  encodes cyclic time, which helps the model to be cyclic.

**Data processing:**Three important steps. (1) Detection of "frozen inverter"  inverter stuck at a fixed value throughout the day (possibly due to sensor error or maintenance) → zero out before the total. This step reduces the night sum AC mean from 631W to 36W. (2) Resample from 1 -minute to 1 -hour. (3) Fixes humidity error > 100 % and internal NaN deficiency.

**How to read the data sheet:**
- **10.152 stream**from 2025 - 01 to 2026 - 02, frequency 1 hours.
- **341 column**= 29 SCADA + 312 NWP.
- **Split-by-year**: Train over 2025 (slide window 7.841), Val over month 12/2025 (window 872), Test over 2026 (window 1.369).
- **Lookback L= 24, Horizon H= 24 **: each sample needs 48 hours of continuous data ( 24 past hours to make input + 24 future hours as a target).

---

## Slide 6  Method: Architecture

**Content on slide:**Detailed architectural diagram (left) and description section + formula + expert panel (right).

**How to read architectural diagrams (read from top to bottom):**

**In "Source 1: operational data":**This is the SCADA branch. The data 29 characteristic × 24 hour goes into the "Fixed Background Model"  backbone which has been pre-trained and frozen. The output is y _ base (batch size, 24, 2 ]  24 predicted step, 2 AC and DC channel). The backbone could be iTransformer, LSTM, DLinear, or any architecture the adapter doesn't care about.

**The "Source" brand 2: weather forecast":**This is the NWP branch. Data 13 The variable x 24 Lead times pass through "NWP → Primary Power"  a common linear plane. This plane is mapped from NWP space 312 direction to the power space 48 Afternoon24 Step by step 2 So the output is y._nwp  forecast raw power from the weather.

**The "two predicted sources go into the same correction layer":**This is the convergence point. Both y _ base and y _ nwp go into the same MoE block.

**The module "MoE dependable by mode · 84.620 parameter":**This is the heart of the method. Inside there are 3 components:
- **Router:**gives the weight w _ h,k to each expert at each stage of the forecast.
- **4 expert (Experts):**each expert receives y _ base and y _ nwp, born E _ h,k.
- **Daylight mask:**times the weighted total to press on 0 at night.

**4 color tags:**Night (short), Move (cam), Quang (green), Cloud (purple)  These are 4 specialists, each with their own mixing strategy.

**How to read the core formula (right):**

The first formula: **E_{h,k} = λ_{h,k} · y_base_h + (1−λ_{h,k}) · y_nwp_h + δ_{h,k}**. This is the expert output of k at the prediction step h. It is a linear combination with the weight of y._base and y_nwp, plus a minor correction δ. λ as close as possible 1 → the closer the expert believes the backbone. 0 → experts increasingly believe in NWP.

The second formula: **ŷ _ h = m _ h · Σ _ k w _{h,k} · E _{h,k} **. The final prediction is the weighted sum of 4 experts, then multiplied by the date mask m _ h.

**Sign:**w _ h,k is the router weight (total is 1 ). λ _ h,k is the backbone charge level (between 0 - 1). δ _ h,k is the balance adjustment (small, starting near 0). m _ h is the daytime mask (≈ 0 at night, ≈ 1 during the day).

**4 expert card and 2 design points:**Four experts correspond to the 4 mode. Two key design points are emphasized: ( 1) no backbone retraining  this is an important "model-agnostic" claim; ( 2) no hard switch  routers using softmax, each expert always has a voice, only a different weight.

---

## Slide 7  Linearity: The mathematical formula

**Slide content:**The four steps of the router: context vector, MLP, physics prior, softmax.

**Step 1  Vector context z _ h (dimensional 12):**

This is the input of the router. Each dimension is carefully standardized for MLP training.

- **( 1 )-( 3 ): Signals from two predictive sources.**y _ base, y _ nwp, and the difference between them. When | y _ base − y _ nwp | is large → two sources of disagreement → the router needs to decide who to trust. This is probably the most important signal.
- **( 4 )-( 6 ): Raw NWP signal.**GHI indicates day or night. Cloud indicates weather. Precip indicates rain.
- **( 7 ): Standardization forecast step.**h/H indicates forecasting is far or near. The farther the forecast, the less accurate the NWP → router can learn this.
- **( 8 )-( 9 ): Time of day format sin/cos.**Encodes the 24-hour cycle, letting the router know whether it is morning, noon, afternoon or evening.
- **(10) Daylight score.** The smooth daytime mask distinguishes steps near dawn or dusk from steps near midday.
- **( 11 ): Cloud dynamics.**Standard deviation of cloud cover in 24 steps. High → unstable weather → router should be distributed evenly or tend to expert Multi-Cloud.
- **( 12 ): Radiation gradient.**| ΔGHI |  GHI's function. High at dawn and sunset  This is the signal for the Transition specialist.

**Step 2  Router MLP:**A simple network 2 layer: 12 → 96 → 4. The SiLU (Swish) activation mode was chosen instead of ReLU because it was smooth and not "dead" in the audio area.

**Step 3  Physics Prior:**Four formulae calculate prior scores for each expert based on physics. Prior _ night high when daylight _ score low (at night). Prior _ ramp high when radiation gradient is large (continuous motion). Prior _ clear high when GHI is high and cloud low. Prior _ cloud high when cloud thick. α is the strength coefficient (default 1.0). Important: this is the soft prior MLP router that can learn override. The main goal is to break the symmetry when you start.

Step by step 4 — Softmax:**w_{h,k} = exp(logits_k + prior_k) / Σ_Just make sure that you're safe. 4 Positive weight and total = 1.

---

## Slide 8 Specialist Branch: The mathematical formula

**Content on the slide:**An expert's MLP architecture, λ formula and start, δ formula, and output E _ k.

**Step 1  Features input and trunk MLP:**

Each expert receives a vector 7 dimension: y _ base, y _ nwp, daylight _ score, GHI, cloud, sin(hour, cos(hour). This vector differs from the z _ h of the router  it focuses on the information needed to determine **reliability**and **correction**, without the need for information about the discrepancy between the two sources or cloud variability.

Trunk MLP: 7 → 96 → 96, two layers of SiLU.

**Step 2  Start λ and start asymmetric:**

λ = sigmoid ((W _ λ · h _ 2 + b _ λ). Since the sigmoid is used, λ is always ∈ ( 0,1).

Starting formula: b_λ^init = ln(λ_init / (1-λ_init)). This is the logitic inversion of  if you want λ to start = 0.10, set the bias = ln0.10/0.90) = -2.197. then sigmoid-2.197 + small interference from W_λ·h_2) ≈ 0.10.

Four values λ_init: night = 0.10 (tin NWP 90%), move = 0.35 (tin NWP 65%), Quang = 0.90 (tin backbone 90%), clouds = 0.75 (tin backbone 75%(Logic: at night NWP for GHI=0 This is very accurate → should trust the NWP. The backbone sky has good calibration → should trust the backbone.

**Why is there a need for asymmetry?**If all 4 initiators λ are identical, their output E _ k will be identical. The router will see 4 that the option does not differ → gradient from the router will not have a signal to distinguish → collapse from uniform w = [ 0.25, 0.25, 0.25, 0.25. Asymmetrical startup ensures that each expert has their own "identity" right from the start, the router has a signal to learn.

**Step 3  Output δ and range control mechanism:**

δ = spread(W _ δ · h _ 2 + b _ δ) ∈ ( -1, 1). Initial initiation b _ δ = 0 → δ ≈ 0

δ is then multiplied by γ (residual _ scale = 0.30) and ( | y _ base | + 1). Meaning: spread → [ -1,1], multiplied 0.30 → [ -0.30, 0.30], multiplied ( | y _ base | +1 ) → amplitude adjusted ratio to capacity scale. When y _ is a large base (sunlight, ~ 450kW), δ can reach ±135kW. When y _ is a small base (early morning, ~ 10kW), δ is only about ±3kW. This mechanism prevents δ from "passing" the main signal from λ.

**Step 4  Final output:**E _{h,k} = λ·y _ base + ( 1 -λ)·y _ nwp + δ. This is a convex combination between the two predicted sources, plus minor corrections.

**Explanation λ:**λ ≈ 0 → expert belief NWP (used when the backbone is uncertain: night, ramp). λ ≈ 1 → expert belief backbone (used when the backbone has good calibration: noon). δ learns subtle deviations where linear mixing is untraceable.

---

## Slide 9  Loss of cooling: The mathematical formula

**Content on slide:**5 loss component with full formula and explains the role of each component.

**1 L1 Normalized L1 Loss:**
- The formula: the sum average of | ŷ − y | / P _ peak over the entire batch, predicted step, and target channel.
- P _ peak = 458.103 W is the standardization constant, calculated from training exercises.
- Purpose: this is the main training signal, an overall accuracy measurement. Divide for P _ peak so the loss does not depend on the size of the plant (comparable between different plants).

**② Pinball Loss (τ = 0.90):**
- The formula: max(τ·e, (τ- 1 )·e) with e = (ŷ−y)/P _ peak.
- When ŷ > y (predicts higher than actual), e > 0: max( 0.9e, -0.1e) = 0.9e → slight punishment.
- When ŷ < y (predicts lower than the actual  **under-prediction**), e < 0: max( 0.9e, -0.1e) = -0.1e = 0.1 | e | → is the penalty lighter?
- For example, to test: e < 0, τ·e = 0.9 ·(((number of voices) = large voices. (τ- 1 )·e = ( -0.1 )·((((((number of voices) = small voices.
- **Correction to the earlier script.** With residual defined as observed minus predicted, pinball loss at τ = 0.90 weights underprediction by 0.90 and overprediction by 0.10. This gives a larger penalty to missing a high observed peak.
- The numerical weight 1.5: important but not overwhelming L1.

**3 Night Constraint:**
- The formula: ReLU(ŷ) × night _ mask. ReLU(x) = max( 0, x)  is activated only when ŷ > 0. night _ mask = 1 − daylight _ score  ≈ 1 at night, ≈ 0 during the day.
- Results: at night, all positive predicted values are punished. During the day, this component ≈ 0.
- The numerical weight 2.5: strong enough to press ŷ → 0 at night, but not overwhelm the signal during the day.

**4 Improvement Goals (Gain Target):**
- The formula: gain = (MAE)_base − MAE_adap) / MAE_If the adapter is better than the backbone 15%, gain = 0.15If the adapter is worse, gain < 0.
- L _ gain = ReLU( 0.10 − gain). If gain ≥ 0.10 (improved ≥ 10 % ), ReLU gives 0 → no penalty. If gain < 0.10, ReLU gives ( 0.10 − gain) > 0 → penalty.
- Weight of numbers 5.0 This is the main driver for the adapter to actually improve the backbone.
- Details: ε = 1e- 8 in the numerical sample to avoid division to 0 when MAE _ base is accidental = 0.

**5 No-Harm:**
- The formula: ReLU( | e _ adap | − | e _ base | − 500W) / P _ peak.
- Meaning: if the absolute error of the adapter is greater than the backbone error of 500W, the penalty is excess.
- Weight No. 0.5: soft binding, not wanting it to dominate the training process.

Total Loss: L_total = 1.0·L1 + 1.5·Pinball + 2.5·Night + 5.0·Gain + 0.5·NoHarm. Gain number weight (5.0It's the highest because this is the main goal: the adapter needs to improve the backbone.2.5Pinball is a good thing.1.5No-Harm, I'm not going to be able to protect you.0.5) is a sub-binding.

---

## Slide 10  Training process & Daytime mask

**Content on slide:**Two dashboards for the two training stages (left), the daytime mask formula and the progression spreadsheet 5 step (right).

**Stage 1  Training of the Model of the Self:**
- Data: only SCADA ( 29 column from main_dataset.csv). No NWP.
- 25 epoch, AdamW (lr=1e- 3, weight decay=1e- 4). Weight decay helps with overfitting.
- ReduceLROnPlateau: when the MAE val does not improve 3 consecutive epochs, the learning rate is halved.
- The loss: asymmetric L1 with α=0.5  symmetric equivalent L1 (|pred − true|Reasons for using an asymmetric framework with α=0.5 It's to code consistent between experiments.
- The checkpoint has a valve._After this stage, the entire backbone is frozen._grad=False.

**Stage 2  Correctional Stage Training:**
- Data: SCADA + NWP (from 341 column to merged_scada_nwp.csv).
- 35 - 40 epoch. AdamW with the same parameter.
- The difference: use **CosineAnnealing**instead of ReduceLROnPlateau. Cosine reduces the LR from 1e- 3 to close to 0 along the cosine curve  This schedule usually gives better convergence for fine-tuning problems.
- Early stop = 15: if 15 successive epochs do not improve the MAE valve, stop.
- Batch size 32 (smaller 64 of the backbone  because the adapter is lighter, the smaller batch helps the gradient more disturbance → regularization).
- Gradient clip = 1.0: prevent gradient explosion, especially important because loss has many components with different weights.

Masks during the day
- The formula: m _ h = σ(κ·(hour − sunrise)) · σ(κ·(sunset − hour)).
- This is the sum of two sigmoids: one sigmoid pops up at dawn (from 0 → 1 when the hour rises over 5.5 ), one sigmoid goes off at sunset (from 1 → 0 when the hour rises over 18.5).
- Sunrise= 5.5 ( 05:30 ), sunset= 18.5 ( 18:30 ), κ= 3.0 (slope).
- With κ= 3.0, the transition area is about 1 - 2 hours smooth, unbroken.
- A binary mask has a zero gradient away from the transition and is discontinuous at the transition. The preliminary variant used a smooth mask around sunrise and sunset.

I'm going to tell you 5 step (green wood):**
- Step 1: SCADA → frozen backbone → y _ base [B, 24, 2 ].
- Step 2: NWP → Linear common → y _ nwp [B, 24, 2 ].
- Step 3: Router(z _ h) → w [B, 24, 4 ].
- Step 4: 4 Expert _ k(feat, y _ base, y _ nwp) → E _ k [B, 24, 2 ] each.
- Step 5: ŷ = m  Σ w _ k · E _ k.
- Total parameters: Router ~ 6K + 4 ×Expert ~ 19K each + Shared Linear ~ 3K = 84.620.

---

## Slide 11  Key results

**Content on the slide:**The MAE comparison table of the 6 backbone (according to SCADA) with the SolarTrust-MoE, accompanied by 3 metric tabs and 2 analysis frames.

**How to read the scoreboard:**

The table has 4 columns: backbone name, pure MAE backbone (SCADA only, no mask, no NWP), MAE SolarTrust-MoE (backbone + adapter), and percentage improvement.

Let's read from the top down:

- **iTransformer:**backbone 26.133W → MoE 22.789W, improved 12,8 %. This is the second strongest backbone of the 6.
- **LSTM:**backbone 27.225W → MoE 23.495W, improved 13,7 %.
- **DLinear:**backbone 26.155W → MoE 22.431W, improved 14,2 %. DLinear has the least parameters (only 1.260) so the backbone is weaker  adapter compensates more.
- **TimeKAN:**backbone 24.652W → MoE 22.316W, improved 9,5 %. This is the strongest backbone with the lowest original MAE.
- **TiDE:**backbone 27.417W → MoE 22.930W, improved 16,4 %.
- **TSMixer:**backbone 28.034W → MoE 23.243W, improved 17,1 %. This is the weakest backbone and the most improved adapter.

**Rule:**Looking at the "Improve" column, we see a clear pattern: **backbone the stronger, the smaller the gain; the weaker the backbone, the larger the gain**. This means: adapter compensates for the weakness of the simple backbone, and less interference with the well-prepared backbone.

**Face with MoE:**MAE after installing the adapter ranges from 22.316W is coming. 23.495W only differs ~1.200W in the middle 6 While the MAE's original backbone differed from that of the MAE to that of the MAE. ~3.400W (from 24.652 Come on. 28.034The SolarTrust-MoE is following every backbone on the same plane.

**Three metric cards:**
- 6/6: All backbones are improved without exception.
- +17,1 %: The largest improvement, belonging to TSMixer.
- ≤ 1,4 %: MAE standard deviation through the steady seed adapter.

**Note below:**Backbone is clearly defined: SCADA only, no mask, no NWP, no adapter. SolarTrust-MoE = backbone + all techniques.

---

## Slide 12  Interpretable directory

**Content on the slide:**Router weighting table for 3 backbone × 4 mode (left) and interpretation section (right).

**Reading the router panel:**

The table has 9 rows of data ( 3 backbone × 3 mode). For each row, 4 columns w _ night, w _ shift, w _ optical, w _ cloud are the average weight of the router for that mode.

Let's read vertically comparing the same mode on the 3 backbone:

At night
- iTransformer: w _ night = 0,876 ( 88 % )  almost the entire weight for the Night expert.
- LSTM: w _ night = 0,727 ( 73 %).
- DLinear: w _ night = 0,640 ( 64 %).
- Pattern: Night experts always dominate at night.

In the morning
- iTransformer: w _ night= 0,333, w _ shift= 0,302  distributes evenly between Night and Continuous Shift.
- LSTM: w _ shift= 0,463 ( 46 %)  Continuous shift predominates more clearly.
- DLinear: w _ transfer= 0,336 ( 34 % )  Continuous transfer is activated, but still distributed.
- Pattern: the Continuous Shift specialist is activated in the morning, correctly designed, but not really strong ( 30 - 46 %).

Afternoon
- You too. 3 backbone: w_quang + w_The clouds. 73-90%The Night Expert is almost gone.3-8%).
- Daytime pattern taken over by the Rainbow and the Cloud.

**How to read the commentary:**
- Highlight: emphasizing that this is an important contribution that routing can interpret. Unlike attention in Transformer or deep ensemble, here we can test the router and understand its decision.
- Green o (info): router stable through the seed  std of w _ night ((night) ≤ 0,08.

---

## Slide 13  Analysis of the mode

**Content on slide:**Table % changes MAE to 4 time mode (left) and interpretation (right).

**Board reader:**

The four rows are operating regimes and the three columns are backbones. Values show the percentage reduction in MAE for SolarTrust-MoE relative to the backbone. Positive is better and negative is worse.

**Moving forward (14-18h) The most expensive:**
- iTransformer: **+12,5%**
- LSTM: **+12,5%**
- DLinear: **+22,9%**
- The backbone relies on morning history for its afternoon forecast. A change in afternoon cloud cover can cause errors. The clear-sky and cloudy experts can use NWP to adjust the forecast.
- DLinear is the most improved ( +22,9 %) because it is the simplest linear backbone, requiring the most NWP to capture the afternoon linear shift.

By noon9-14h):**
- Minor positive improvements: +1,2 % to +3,4 %.
- At noon, stable, backbone worked well → adapter only slightly adjusted.

Moving on to the light5- Nine o'clock, if you know what I mean.
- iTransformer: **− 9,6 % **(worse than the backbone)
- LSTM: **−8,7%**
- DLinear: **−2,2%**
- In the morning, power increases very rapidly (ramp-up). NWP can mis-timing the sunrise forecast sooner or later than actually a few decades. When NWP is mis-timing, the NWP signal reuse expert will give a worse forecast than the backbone. This is a limitation that needs to be reported honestly.

At night18- 5 h) If you are:**
- Relatively: − 40 % to − 274 %, it looks very bad.
- But in absolute terms: MoE 202 -306W, backbone 82 -144W. Both are very small compared to P _ peak = 458.000W ( ~ 0,05 % peak).
- The root cause: **λ of the Night Specialist being pushed back 1.0In the course of training. Start λ=0.10 (90% NWP), but the backbone did very well at night (MAE). ~100W), so the gain loss does not create enough pressure to force the Night Expert to use NWP.1).

**Two warning cells (warn):**Specify two limitations and causes.

---

## Slide 14  Stability across multiple seeds

**Content on the slide:**Multi-seed MAE table for 3 backbone (left) and 4 analysis points (right).

**Board reader:**
- Each backbone is run with 3 seeds: 42, 123, 456.
- The "MoE (mean ± std) " column: the mean value and standard deviation of MAE across 3 seeds.
- The "Scalar Trust" column: MAE of the baseline scalar trust (1 λ general)  used for comparison.
- Column "G + 2σ < E?": check whether even taking the most ambiguous value (mean + 2 ×std), MoE is even better than scalar trust.

The result:
- iTransformer: MoE 22.646 ± 69W. G+2σ = 22.784 < 23.238 (scalar trust) ✓
- LSTM: MoE 23.481 ± 161W. G+2σ = 23.803 < 24.075 ✓
- DLinear: MoE 22.899 ± 326W. G+2σ = 23.551 < 25.018 ✓
- Both 3 achieved even in the worst case scenario, the MoE was still better than the scalar trust.

**MAE std is very low:**0,3 % (iTransformer), 0,7 % (LSTM), 1,4 % (DLinear).

**Router std ≤ 0,08:**Consistent routing behavior between independent training sessions.

**Night regression is systematic:**std of very small night MAE (3 -9W)  confirms this is a loss design problem, not random fluctuations.

---

## Slide 15  Conclusion & Restricted

**Content on the slide:**Two columns: Contributions (green) and Restrictions (orange).

**How to read the contribution column:**

1. **Lightweight, model-agnostic adapter:**84K parameters, mounted behind frozen backbone. It works with LSTM, iTransformer, DLinear, TimeKAN, TiDE, TSMixer  6 various architectural mechanisms (MLP, attention, KAN, decomposition).

2. **NWP is the predictive source in expert:**Each expert learns a separate mixing. NWP is not treated as a sub-feature (as in the "input concatenation" method)  it has a distinct architectural role: being one of the two mixed sources.

3. **Router has a physical interpretation:**This is the difference from most deep learning methods for prediction.

4. **Consistent improvement:**6 backbone, 3 seed, many seeding modes are no exception.

**Restricted column reading:**

1. **NWP provenance:**This is the data limitation, not the method. NWP data from Open-Meteo is archived forecast, no forecast _ run _ time. In the article, it should be described as "archived GFS forecast fields" instead of "operational day-ahead forecast".

2. **Redirected regression:**Analyzed in the slide 13. This is the real limitation of the current method.

3. **λ at night → 1.0:**Night-specific regularization is needed. This is a clear improvement direction for future work.

4. **Single plant, single season:**Site VN, Ninh Thuận, dry season.

5. **h24 only:**Technically restricted  The current NWP dataset has only 24 lead times.

**Strategy for the article:**Presentation of early limitation (usually at the end of the Experiments section or in Discussion), honesty, with specific remedies.
