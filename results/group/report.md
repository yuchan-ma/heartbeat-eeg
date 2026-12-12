# Attention to heartbeat and sound

## Question and design

Does frontocentral EEG voltage following the ECG R peak differ between heartbeat and sound attention? This exploratory reanalysis uses the healthy controls in [Stoffel et al.](https://doi.org/10.1093/braincomms/fcaf503), [Zenodo 15010968](https://doi.org/10.5281/zenodo.15010968), CC BY 4.0. The original clinical comparison is outside the primary question.

## Sample and quality

Of 40 public controls, 40 passed the signal and event checks. They contributed 16,813 beats (8,373 heartbeat, 8,440 sound). See [quality metrics](qc.csv) and the [analysis protocol](../../README.md). The five-person pilot is part of this sample.

Only intact start–stop pairs spanning 20 ± 0.25 seconds were accepted. One interrupted heartbeat block in sub-47 had no closing marker. We retained the other nine heartbeat blocks and ten sound blocks. See the [block audit](blocks.csv).

![ECG and EEG quality checks](fig1_signals.png)

Figure 1. Five seconds from sub-02. Triangles mark annotated and independently detected peaks. Spectra show channel medians. Centred traces share a voltage scale. ICA maps are scaled separately and ranked by absolute correlation with Fpz.

## Paired contrast

Using the initial full-recording precision screen instead of the task-only screen retains 38 controls and gives 0.001 µV. We revised the criterion during development after finding extra detections outside attention blocks.

The participant-weighted heartbeat minus sound contrast across FC1, FC2, FCz and Cz from 300 to 500 ms averaged **-0.005 µV** (95% t interval -0.120 to 0.110, two-sided sign-flip p = 0.9292). The interval includes zero. Before ICA, the corresponding difference on the same beats was 0.006 µV.

![Scalp and time courses](fig2_hep.png)

Figure 2. Columns run from 100–200 to 500–600 ms in 100 ms steps on a common voltage scale. Across 64 sensors and five windows, 0 sensor-window pairs passed the max-statistic correction at .05. White dots indicate surviving contrasts. Ribbons are pointwise 95% t intervals across participants. The grey band marks the analysis window.

![Individual measurements](fig3_physiology.png)

Figure 3. Lines connect paired observations and outlined points show group means. Mean instantaneous heart rate and baseline-corrected ECG and EEG amplitudes during the selected window. The ECG lead pair was selected per recording, so signed ECG levels depend on lead orientation.

## Single-heartbeat analysis

The full participant fixed-effects model estimated 0.000 µV for attention at mean RR (participant-clustered 95% interval -0.116 to 0.116). Continuous predictors were standardised within each person. [Mixed-effects sensitivity fit](mixed_model.txt) allows random intercepts and attention slopes. Near-zero variance estimates warrant caution.

![Regression estimates](fig4_models.png)

Figure 4. Error bars are participant-clustered 95% confidence intervals. Successive models add preceding RR, ECG amplitude, then the attention by RR interaction and block start time. The right panel shows other full-model coefficients.

## Transfer across participants

Mean within-person ROC AUC was 0.505 for EEG and 0.468 for ECG plus RR. These descriptive scores use block averages. Overlapping training folds and possible task-order effects limit interpretation.

![Decoding](fig5_decoding.png)

Figure 5. Thin lines show individual scores and dashed lines mark chance. Each held-out participant contributes equally. The matrix trains on one 100 ms window and tests on another. The diagonal corresponds to the central panel.

## Interpretation limits

The data isolate a task contrast. They do not establish a change in interoceptive accuracy, a cortical source, or an effect on moral choice. Heartbeat locking can retain cardiac field artefacts. ECG adjustment and automated ocular cleaning cannot rule them out. Excluding short subsequent intervals may select slower heartbeats. Independent replication should check alternative baselines, ECG morphology and task order.
