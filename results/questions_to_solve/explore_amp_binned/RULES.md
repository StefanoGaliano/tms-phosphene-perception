# Exploratory: P(seen) within pulse-response amplitude bins (occipital TMS)

NOT pre-registered. Rules written 2026-12-04 before running; results not seen when written.

Question: does the frozen detector separate phosphene from none among pulses of similar
evoked-response amplitude (removes non-linear amplitude effects that Q37a residualization keeps)?

- Data: the 33 included occipital recordings, 18 subjects (results/phase3 scores_primary +
  derivatives/sv_p3_clean/primary), same as H1 and Q37a. P(seen) = Phase 3 primary scores.
- Amplitude, two versions, both the Q37a estimator (least-squares projection on the recording's
  label-free mean template, detector input, 64 channels):
  - full: 0-0.6 s (identical to Q37a);
  - early: 0.02-0.10 s (after the longest pulse interpolation, 20 ms; ends before the detector
    window, 0.15 s). Caveat fixed now: natural-vision decoding is separable from ~86 ms, so the
    early window is not guaranteed awareness-free.
- Binning: within each recording, amplitude quintiles (pandas qcut, 5 bins). A bin counts if it
  has >= 5 trials of each class. Recording AUC = AUC over within-bin phosphene/none pairs only
  (bin AUCs weighted by n_phosphene * n_none). Recording dropped if no bin counts.
- Also reported (context): early amplitude alone (AUC), P(seen) residualized on early amplitude
  (as Q37a), and frozen AUC on the same recordings (check = 0.538).
- Subject = mean over recordings; group test as H1 (sign flip one-sided + bootstrap CI,
  seed 20261109). No correction; all reported regardless of outcome.
- Reading: survives within full-amplitude bins -> the effect is not amplitude, linear or not.
  Falls to ~0.5 under full but not early bins -> the overlap sits in the late response, which
  can be the percept itself; cannot separate cause and effect. Falls under early bins too ->
  the detector mostly tracks pulse effectiveness.

## Result (run 2026-12-04, scripts/explore_amp_binned.py; group.tsv, per_recording.tsv)

| test (N = 18 subjects) | AUC [95% CI] | d_z | p one-sided | above 0.5 |
|---|---|---|---|---|
| frozen (check) | 0.538 [0.520, 0.556] | 0.95 | 0.0003 | 15 |
| within full-amplitude bins (0-0.6 s) | 0.519 [0.496, 0.540] | 0.39 | 0.057 | 12 |
| residualized on full amplitude (= Q37a) | 0.522 [0.506, 0.539] | 0.59 | 0.011 | 12 |
| full amplitude alone | 0.545 [0.523, 0.566] | 0.94 | 0.0014 | 17 |
| within early-amplitude bins (0.02-0.10 s) | 0.535 [0.514, 0.555] | 0.76 | 0.0034 | 13 |
| residualized on early amplitude | 0.535 [0.515, 0.555] | 0.80 | 0.0024 | 14 |
| early amplitude alone | 0.523 [0.511, 0.535] | 0.83 | 0.0009 | 15 |

Correlation amplitude vs P(seen) within recording: full median r = 0.27; early median r = -0.02.
Bins used: full 3-5 (mean 4.94), early 5 in every recording.

Reading (rule above): the effect falls to non-significant within full-amplitude bins but is
intact within early-amplitude bins -> the overlap with amplitude sits in the late response
(which can contain the percept itself); early pulse effectiveness predicts phosphenes on its own
but is unrelated to P(seen). Exploratory, uncorrected.

## Addendum (2026-12-04, written before the run): the 150-300 ms detector (R4b)

Same rules, same amplitudes (full 0-0.6 s, early 0.02-0.10 s, from the frozen detector input),
with P(seen) = R4b early-only detector scores (results/phase3/s7_r4b/r4b_scores_primary.tsv,
aligned to the epochs by recording order; seen labels must match or the run stops).
Output: group_r4b.tsv, per_recording_r4b.tsv. Reading: survives within full-amplitude bins ->
the 150-300 ms signal is not explained by response size; falls -> it shares the same overlap.

### Result, R4b (run 2026-12-04)

| test (N = 18) | AUC [95% CI] | d_z | p one-sided | above 0.5 |
|---|---|---|---|---|
| R4b (check) | 0.536 [0.519, 0.552] | 0.98 | 0.0005 | 13 |
| within full-amplitude bins | 0.525 [0.506, 0.543] | 0.62 | 0.011 | 13 |
| residualized on full amplitude | 0.526 [0.509, 0.542] | 0.72 | 0.0055 | 13 |
| within early-amplitude bins | 0.531 [0.511, 0.550] | 0.71 | 0.0069 | 13 |
| residualized on early amplitude | 0.533 [0.514, 0.551] | 0.83 | 0.0025 | 13 |

Correlation with P(seen): full median r = 0.17, early 0.03. Reading: the 150-300 ms signal
survives within full-amplitude bins; the late part of the frozen detector carries the overlap.
