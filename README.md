# Heartbeat-Evoked Potentials During Cardiac and Auditory Attention

A Python reanalysis of simultaneous EEG and ECG recordings using heartbeat-locked averaging, single-trial regression and cross-participant decoding.

**Does attending to your heartbeat change the EEG response after each heartbeat?** Participants focused on their own heartbeat or on white noise. The noise continued during both conditions. We compared the two tasks within each participant, then tested whether EEG patterns could distinguish them in a new participant.

[Analysis report](results/group/report.md) · [Exploratory group comparison](results/interim/comparison.md) · [Reproduce the analysis](#reproduce-the-analysis) · [Source data](https://doi.org/10.5281/zenodo.15010968)

## Main findings

The primary analysis includes **40 healthy controls and 16,813 retained heartbeats**. The frontocentral heartbeat-minus-sound contrast was **−0.005 µV** (95% CI −0.120 to 0.110, two-sided sign-flip p = 0.929). Decoding performance was close to chance. These results leave room for small effects.

The final figure adds **21 participants with functional neurological disorder (FND)**. This exploratory subset follows archive order and covers 21 of 38 public patient recordings. It is not a matched sample.

## 1. Signal quality and R-peak detection

![ECG peak timing, spectral density, EEG traces and independent components](results/group/fig1_signals.png)

The two rows of triangles compare source annotations with independently detected ECG peaks. The example shows one control. Independent components are ordered by absolute correlation with Fpz.

## 2. Heartbeat-evoked potentials

![Scalp maps and frontocentral waveforms for heartbeat attention, sound attention and their difference](results/group/fig2_hep.png)

Each column spans 100 ms, from 100–200 ms on the left to 500–600 ms on the right. All maps share one voltage scale. The traces average FC1, FC2, FCz and Cz. Shading shows pointwise 95% confidence intervals and the grey band marks 300–500 ms. No sensor-window contrast survived correction across [320 tests](results/group/scalp.csv).

## 3. Cardiac physiology and individual responses

![Paired heart rate, ECG voltage and frontocentral EEG amplitude across attention conditions](results/group/fig3_physiology.png)

Lines connect measurements from the same person. Outlined points show condition means. Red indicates heartbeat attention and blue indicates sound attention. [Participant means](results/group/participant_means.csv)

## 4. Single-heartbeat models

![Attention coefficients across four models and adjusted physiological coefficients](results/group/fig4_models.png)

Models successively include the preceding RR interval, ECG voltage, the attention-by-RR interaction and block time. Error bars show participant-clustered 95% confidence intervals. [Coefficient table](results/group/models.csv) · [Mixed-effects sensitivity analysis](results/group/mixed_model.txt)

## 5. Decoding across participants

![Held-out participant AUC, time-specific decoding and a temporal generalisation matrix](results/group/fig5_decoding.png)

Each fold holds out one participant. Mean ROC AUC was **0.505 for EEG** and **0.468 for ECG plus RR**. Thin lines show individual scores. The matrix tests whether patterns learned in one time window transfer to another. [Fold scores](results/group/decoding.csv)

## 6. Exploratory comparison with FND

![Control and FND waveforms, individual condition means and the within-person attention contrasts](results/interim/fig6_comparison.png)

The unadjusted difference between groups in the attention contrast was −0.089 µV (FND minus controls, Welch 95% CI −0.270 to 0.091). The interval includes zero. This interim comparison cannot establish a diagnostic marker. [Sample and interpretation](results/interim/comparison.md)

## Reproduce the analysis

Use Python 3.12 from the repository root. Unit tests use synthetic signals and do not require the recordings.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest
```

Download [BIDS_HEP.zip from Zenodo](https://zenodo.org/records/15010968) and extract it under `data/` so that `data/BIDS_HEP/participants.tsv` and the subject folders are present. The archive MD5 is `0ccff03dfa7cdaf25e895ec5c0096317`. Allow approximately 55 GB for the archive, extracted recordings and working files.

```bash
python analyze.py
python audit.py
```

Use `python analyze.py --controls-only` for the primary analysis alone. The default run selects all 40 controls and the first 21 patient rows in the source participant table to reproduce this snapshot. [Sample manifest and quality checks](results/interim/qc.csv)

- [subject.py](subject.py) checks trigger timing, detects R peaks and processes individual EEG recordings.
- [models.py](models.py) implements permutation tests, regression and decoding.
- [audit.py](audit.py) validates retained control beats against the original task markers.

Intermediate files are cached in `work/`. Use a fresh working directory after changing preprocessing parameters. New tables go to `recomputed/`. The six 600 dpi PNGs in `results/` are static outputs. Raw recordings and plotting scripts are excluded.

## Methods
1. Check all BioSemi coordinates against the 64-channel template before renaming A1–B32. Convert the one-based annotation samples to zero-based 2048 Hz indices. Check event labels against BDF triggers 5–6 and 7–8. Use source peaks for epochs. Independently detect absolute 8–30 Hz QRS peaks on the most prominent bipolar pair from EXG1–4. Report task reference coverage and full-record detection agreement within 50 ms. The latter includes extra detections during pauses.
2. Downsample EEG to 256 Hz with polyphase filtering. Apply zero-phase fourth-order 0.5–30 Hz Butterworth filtering. Interpolate channels with more than five times the median channel deviation or near-flat signals, at most six. Apply average reference. Fit 20 ICA components on a 1 Hz high-passed copy and remove up to two with absolute Fpz correlation over .55. This frontal proxy can remove neural activity. Check pre-ICA sensitivity on retained trials.
3. Keep task beats with matching triggers, preceding RR between 400 and 1600 ms and following RR above 650 ms. Use samples −26 through 154 at 256 Hz and subtract the pre-R mean. Reject epochs exceeding 120 µV peak to peak in any EEG channel. Require 60 retained epochs per condition, 99% trigger agreement, 90% task peak coverage and 85% task detection agreement. ECG uses 0.5–40 Hz and the same relative time grid at original peak alignment.
4. Use equal participant weights for the primary heartbeat minus sound contrast, FC1/FC2/FCz/Cz from 300 to <500 ms. Use 10,000 participant sign flips for the two-sided test. For exploratory scalp maps the maximum absolute self-normalised sum across all 320 sensor-window pairs controls the family under sign symmetry. No data-selected channels enter the summary trace.
5. Model individual beats using participant fixed effects and participant-clustered uncertainty, plus a random intercept and slope sensitivity fit. For decoding, average within each task block, fit scaling and balanced logistic regression within training participants, then compute AUC for the held-out person. ECG plus RR is a separate control. Temporal transfer uses five 100 ms windows from 100 to 600 ms.

The development pilot overlaps with the group. All results are exploratory. PNGs use 600 dpi and a white background. Heartbeat, sound and their difference use red, blue and purple. Scalp colour indicates signed voltage independently of condition.

## Data and attribution

This project reanalyses recordings released by Michael Mouthon, Natascha Stoffel and Selma Aybek under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The analyses and figures are derived from the public release. The clinical question in the source paper differs from the main within-person comparison here.

[Dataset DOI](https://doi.org/10.5281/zenodo.15010968) · [Stoffel et al., Brain Communications (2026)](https://doi.org/10.1093/braincomms/fcaf503) · [Original analysis materials](https://github.com/FND-ResearchGroup/HEP_FND_NS)
