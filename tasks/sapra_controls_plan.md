# Plan: Physics objects and pinball sensitivities for SAPRA

## Goals

Compare the raw backbone, the physically projected backbone, and SAPRA. Evaluate sensitivity to changing the pinball quantile from $\tau=0.90$ to $\tau=0.50$. Report results reproduced from the code, checkpoints, and data.

## Experimental decision making

- Use a single causal physical mask function, calculated from forecast timestamp, coordinates of location and timestamp; use no future observation power or radiation.
- `Backbone+Physics` is defined as $(1-m_{night})\operatorname{ReLU}(y_{base})$ and evaluated on SAPRA's correct test windows.
- Physics assessment across the entire 30 configuration at each location with existing checkpoints, without backbone retraining.
- Sensitivity $\tau=0.50$ uses LSTM at $H\in\{24,336\}$ on Site VN and DKASC; all other settings remain the same.
- The main reporting results were total MAE, daily MAE, Peak MAE and increased improvement levels compared to `Backbone+Physics`.

## The phases

1. Writing failed test for solar-elevation mask, projection and transmission $\tau$ to loss/training.
2. Install common masks and three-method metrics; run focused tests.
3. Create an entry point re-evaluate the checkpoint and run Physics for the 60 configuration.
4. In addition to the option $\tau$, train the four sensitivity configurations and save the results separately.
5. Update tables, interpretations and claims in `report/report.tex`; compiled PDF.
6. Check the code, results and paper; run full verification.

## Risk and control

- The old SAPRA checkpoint is trained with a mask 18:00 - -06:00: the solar-elevation mask re-evaluation results must be clearly recorded; if other significant errors occur, the relevant adapter needs to be re-trained before using the claim.
- Worktree is currently having many user changes: only directly edit the files that serve the experiment and do not commit or clear changes beyond scope.
- The experiment $H=336$ can be prolonged: reuse backbone/y-base the cache and save the output according to its own tag so that it can continue to be secure.

