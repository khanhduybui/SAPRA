> **Earlier seminar notes.** For the final figures and experimental protocol, see the [paper](../report/report.pdf).

# SAPRA Seminar Speaker Notes

## Slide 1  Intro ( 5 seconds)
- Pause briefly on the opening slide.

---

## Slide 2  Title ( 10 seconds)
> Hello. I'm Bùi Khánh Duy from Hanoi University of Science and Technology. Today I'll present SAPRA, a lightweight post-processing adapter that uses numerical weather prediction to improve solar power forecasts.

---

## Slide 3  Contents ( 10 seconds)
> I'll start with the limitations of SCADA-only forecasts. Then I'll describe the datasets and the SAPRA method, show results across six backbones and five horizons, and close with the main findings and next steps.

---

## Slide 4  Section: MOTIVATION & APPROACH ( 3 seconds, automatically shifted)

---

## Slide 5  Three Systemic Errors of SCADA-Only Backbones (2 minutes)
Speaker cue
> "First of all, I want to talk about the problem. Backbone time-series like LSTM, Transformer, DLinear are very good at learning the specific characteristics of the factory from SCADA data. But they make 3 structural errors that can't be fixed just by adding training data".

**Block 1:**
> "The first error is the overnight positive power. The backbone predicts about 3.200 watts at night, while the physics demand accuracy of 0. Why? Because the average loss function does not press a power error of several thousand watts per 0, while the daytime error reaches tens of thousands of watts".

**Block 2:**
> "The second mistake is underestimating the peak capacity. This is a consequence of the unpredictability of the weather. At a strong sunny hour, there are daylight days for 400 kilowatts, there are cloud days for 50 kilowatts. The model does not distinguish between days and days, so it chooses a safe value in the middle to minimize expected loss. As a result, the backbone is always lower than the actual forecast at the best sunny times, exactly at the time of the most economically valuable forecast accuracy".

**Block 3:**
> "The third error blinds future weather information. The backbone only sees the past 24 to 72 hours. A cloud will appear in 2 hours? There is no trace in SCADA. Extraneous patterns from the historical cycle and delayed phases".

**Block 4:**
> "Then why not stick NWP straight into the backbone? There are 3 obstacles. A GFS grid shaft is 27 by 27 km wide, while the plant is only a few square kilometers. Two NWPs predict W radiation over a square metre, and we need two other units of W power, different in physics. You have to learn from the data to transform, because each plant has its own transformational characteristics. Each backbone has a different architecture, wanting to integrate NWP into it must be fixed individually, not shared. SAPRA writes once, attaches to every backbone".

---

## Slide 6  SAPRA: Post-Hoc Correction Adapter (1.5 minutes)
> "Our idea: instead of placing NWP in the backbone, design a post-processing adapter outside the backbone".

**Only left → right:**
> "On the left is the traditional way: NWP is the input of the backbone. You have to redesign the architecture, re-train the whole, it's hard to compare the backbones".

> "You have to go to SAPRA. The backbone is completely frozen. The NWP goes through a separate set of adjustments to reflect to the power scale. The adapter has only about 2.900 times the lighter torque parameter than the backbone 84. Two lines of inference: Keep path with 0 parameters that keep the output backbone intact, and Correct path activates corrections that have lead NWP as needed. It's common to all the backbones we've tested on 6 architecture".

**Only 3 blocks below:**
> "Three main contributions. One Source-aware: the gate gate gives the date and the lambda trust weight determines when and how much to fix. Two Backbone-agnostic: just the output of the backbone, not touching anything inside. Three Physics-guided: hard binding  night equals 0, non-negative power, pinball loss weighting the peak".

> "Bottom line: SAPRA supplements, not replaces. The backbone improves the study of plant characteristics. The adapter injects future weather information into it".

---

## Slide 7  Section: DATA & PREPROCESSING ( 3 seconds)

---

## Slide 8  Data: Dual-Window SCADA + NWP (1 minutes)
> "On the data. Site VN plant, Ninh Thuận  458 kWp, 102 inverter".

Just to the left
> "To the left is the past SCADA flow. Raw 1 minute data is compiled into 1 hours, 29 characteristic of radiation, power, weather and time. About 10 thousand samples from 1/2025 to 2/2026. months".

Just right:
> "It must be the future NWP flow. GFS through Open-Meteo, 13 variable: GHI, DNI, clouds 4 floor, temperature, humidity, wind, rain. Resolution 1 hour".

> "Double window design is key: at the time of the t forecast, SCADA provides the L-step past window. The NWP provides the H-step future window with real future information, not the NWP past stuffed into it as a proxy".

> "Database: training over the year 2025 in chronological order 90 - 10, testing over the month 1-2/2026. Uninterrupted simulation of actual deployment conditions".

---

## Slide 9  Section: SAPRA METHOD ( 3 seconds)

---

## Slide 10 — SAPRA Architecture Overview (1.5 (minutes)
> "On the SAPRA architecture, two sources of information, three blocks of processing, every decision on the day".

**Only left  Feature Extraction:**
> "Extractive mass: the context vector of the day z_d 22 The short dimensions summarize the NWP, the discrepancy between the two sources, the SCADA operating mode index, and the time encryption._Yes, I did. 8 The word for the past MLP is h._d."

**Just right  Decision pipeline:**
> "From the h_d, three linear heads give rise to three date-date decisions: gate g_Should I fix it?_What's the difference between a backbone or a NWP?_How hard is it to fix?"

> "Two experts: E _ keep simply output the backbone  0 parameter, always available. E _ corr mix the backbone and NWP according to the lambda, plus the delta residue. The final output is selective correction: backbone plus gate multiplied by the sign of correct path and backbone.

> "One decision per day plus a small percentage of the hourly rate captures both the slow and rapid changes in the weather patterns of the day".

---

## Slide 11  Hourly Residual & Physical Projection (1.5 minutes)
> "Let me go deeper into the two key components".

**Only left  Residual:**
> "Why do we need the rest? Take a specific example: the backbone predicts 300 kilowatt, the NWP predicts 350 kilowatt, but the reality outside is 420 kilowatt, both sources are low-estimated. Any mixing between 300 and 350 even if the lambda weight is chosen  also indicates the result is in the range 300 to 350. Impossible to touch 420. To get out of that gap, you need some extra grade, not mixing, but just adding in. That is the delta _ h".

> "Delta _ h is parameterized by gamma-dimensional A _ d times the diffusion output of the MLP nanoscale physical s _ h. The ultra-small MLP nanoscale  8 into, 16 hidden, 2 out, only 194 parameters".

** Only right  Physics + Loss:**
> "Physical projection: night mask from 6:00 to 6:00 a.m., ReLU guarantees no sound. This is a hard-on, no-learning bond".

> "The loss phase has 4 components. L _ forecast is pinball with peak weight with tau equal to 0.9 low forecast penalty times 9 high forecast. Hours above 70 % peak power is multiplied by weight times 5. L _ keep is the average of gate  encouraging the adapter to respect the backbone when there is no clear reason to fix".

> "Delta _ h is the most important component. Without it, the correct path is simply a complex of insufficient fungi".

---

## Slide 12  Section: EXPERIMENTAL RESULTS ( 3 seconds)

---

## Slide 13  Experimental Setup (45 seconds)
> "Experimental setup. 6 backbone  iTransformer, LSTM, DLinear, TSMixer, TimeKAN, NHiTS  covers their attention, regression, linear, MLP, KAN, and decentralized architecture. 5 horizon from 24 hours to 14 days. Two-phase training: backbone 25 epoch, then SAPRA 50 epoch with frozen backbone. AdamW, cosine annealing, early stop 12, fixed seed 42. Approximately 2.900 adapter parameters. Ratings: MAE, Peak MAE at 10 % highest sample, percentage improvement, R squared, and Night MAE".

---

## Slide 14  Main Results (1.5 minutes)
> "This is a summary of the main results, averaged over 6 the backbone".

Just one line:
> "Stay here 24 It's forecast time. 1 The days of improvement 10.6%Stay with me. 48 It's time. 29%. 72 It's time. 39%. 168 It's time. 7 The day 50%And then... 336 It's time. 14 The day 60.2%"The improvement rate increases with the horizon".

** Only observations:**
> "Five main observations. First, the MAE gain increases the NWP's unit value by the forecast range. Second, the SAPRA MAE actually decreases from 24 to 16 kilowatts as the horizon is longer, while the MAE backbone increases the efficiency of better NWP mining at a distance. Third, at H level 336, SAPRA converges to the narrow band 15 to 17 kilowatt regardless of the quality of the standardised backbone adapter output. Fourth, the peak gain 46 to 75 percent always exceeds the MAE gain. Fifth, night MAE is only 135 to 179 watts across the entire 30 configuration  which is a hard, non-learning physical bond. Gate adjusted from 0.74 at 1 days to 0.91 at 14 days".

---

## Slide 15  Ablation Study (1 minutes)
> "So what factors make up the effectiveness of SAPRA? Ablation on LSTM at H is 48".

Just the red line
> "Leaving the delta _ h the residual heat causes a catastrophic failure. MAE increases 3.2 times, Peak increases 10.9 times. The red line says it all: the seam combination cannot fix the same-dimensional error".

Just one more thing:
> "Moving the gate from the date level down to the hour makes the peak worse than the backbone 11%The weather changes with the day, not the hour. 5% The NWP adjustment: only different 118 watt to the total MAE, but decreased to 56% It's wrong in the second division. 9 Where the GHI wireless effect to capacity is most pronounced".

---

## Slide 16  Baseline Comparison (1 minutes)
> "Is it improvement or mechanism to keep adding NWP? We're comparing the 4 method at H to 48".

Just one column:
> "NWP-only MLP doesn't mess with SCADA. 5 On the top. 6 backbone. NWP cannot replace the plant's own operating history. Linear Fusion  linear composite learning  severe interference: worse 37 Come on. 121%Early-fusion pumping NWP into the backbone improves the average. 8% But it's costly. 78 A thousand parameters, multiplied. 27 The SAPRA".

Just the SAPRA column:
> "SAPRA: average 29 % improves with only 2.900 parameters. New day selection mechanism is the deciding factor, not just having NWP is automatically better".

---

## Slide 17  Statistical Significance & Error Distribution ( 45 seconds)
> "Are these improvements statistically significant? The Diebold-Mariano assessment on LSTM H is 48: DM-MSE 19, DM-MAE 53, both of which have smaller p 10 except cap 4. 33 on 48 the  69 %  prediction step achieves individual statistical significance".

Just the picture
> "Distribution of the error by hour: peak time of 10h to 14h decreased 33 % MAE. 6am  dawn  ramp  remained a common challenge. At night the error is nearly equal to 0".

> "The improvements are statistically significant and focus on the hours of highest operational value".

---

## Slide 18  Section: CONCLUSION ( 3 seconds)

---

## Slide 19  Summary & Limitations (1 minutes)
> "A total of four major contributions".

Just to the left
> "Improving consistency 10 Come on. 60 percentage of MAE above 5 The horizon, no case of regression in 30 The backbone-horizon assembly. 14 day, R squared reached. 0.96. Safe  keep path identity prevents degradation, gate self-adapts from 0.74 Get up there. 0.91It's a little bit. 2.900 It's lighter than the backbone. 84 I'm going to do it".

Just right:
> "Four simultaneous constraints are the direction of development. New to a pump plant requires multi-plant inspection. NWP recovery requires real-time pipeline. Transformation of the pump delta requires a gamma mechanism that adapts to the reliability of the NWP. And the pump ceiling horizon 336 hours should be extended to 720 hours with the NWP ensemble".

> "In summary: SAPRA suggests that post-experimental correction with a perceptual source of information is a general, lightweight, and efficient approach that doesn't have to touch the backbone".

---

## Slide 20  References ( 5 seconds)
> "Here are the main references. I'm ready to discuss further in Q & A".

---

## Slide 21  Contact (10 seconds)
> "Your contact information. I look forward to sharing more with your teachers and friends".

---

## Slide 22  Thank You ( 5 seconds)
> "Thank you, teachers, and all of you for listening.

---

## Distribution of time

| The part. | Slide number | The time |
|---|---|---|
| Open the head (title + TOC) | 3 | 0.5 minutes |
| Motivation & Ideas | 2 | 3.5 minutes |
| The data | 1 | 1 minutes |
| The SAPRA method | 2 | 3 minutes |
| Experimental results | 5 | 5 minutes |
| Conclusion | 1 | 1 minutes |
| Section dividers + Ref + Contact | 8 | 1.5 minutes |
| The whole fucking thing. | **22** | ** ~ 15.5 minutes** |
| Q & A reserve | — | ** ~ 4.5 minutes** |

## Note when presenting

- **Tone:** smooth, moderately slow. With a multi-metric slide, give the audience 5 - -10 seconds to read before speaking.
- **Only tables:** always read specific numbers + meanings.
- **Simplified:** describes 1 the x-axis, y-axis, and then into the main insight.
- Keynote: Finish each episode with a takeaway on the slide. 1--2 seconds before moving the slide.
- **Q & A:** if there is an in-depth technical question about architecture, reference can be made to the report `Report/report.tex` or `SAPRA_ARCHITECTURE.md`.
