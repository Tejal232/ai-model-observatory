# Evaluation Plan: Validating the Monitor

The differentiator of Model Observatory is that the observability system is itself evaluated. This plan defines how synthetic drift episodes become ground truth, which statistics we compute, and the acceptance gates. All thresholds below are TARGETS set before the experiment; actual values will be reported after the week-4/5 runs.

## 1. Episode corpus

**Streams (6):** Covertype, Credit Card Fraud (ULB), Airline On-Time (TranStats/KDD Cup 2009 static), Amazon Reviews subset, Twitter Complaints (River/EDDI), ePetitions (via Alibi Detect loader). Each stream is replayed event-by-event in its native time order.

**Drift types (5):**
1. `sudden` - distribution jumps at t_start and stays.
2. `gradual` - linear blend from base to shifted over ramp duration.
3. `recurring` - the shifted regime returns periodically (seasonal-confusion probe; airline hour-of-day is the natural case).
4. `label_shift` - P(y) prior changes with P(x|y) fixed (tests whether covariate-only detectors correctly stay quiet).
5. `anomaly_burst` - short spike of far-out points (tests robustness vs true drift).

**Magnitudes (3):** small / medium / large, parameterized per drift type (e.g., mean shift of 0.3/0.6/1.2 sigma; category mass move of 5/10/20 points).

**Controls:** clean stationary streams (Gaussian, categorical) and uncorrupted real replay, to measure pure false-alarm rate.

Target corpus size: 90 labeled episodes (5 types x 3 magnitudes = 15 per stream x 6 streams; pruning infeasible
combos can only lower this, so a target above 90 is unreachable with this matrix) + >= 1000 clean control windows.
`make synth` sizes each stream to the matrix it emits - 15 non-overlapping episodes need (20 gap + 12 duration)
windows x window_size x 15 = 480,000 events - and rejects an explicit `--horizon` shorter than that.
Reproducible via seeded RNG; the injection run writes `synthetic_episodes` rows as it replays.

## 2. Detection protocol

- Evaluation window W and stride S identical for all detectors within a comparison (config: W=1000 events, S=500; sensitivity analysis at W in {200, 1000, 5000} reported).
- A window is "in-episode" if its midpoint falls inside [t_start + grace, t_end]; grace = 1 window (no penalty for the physics of needing samples).
- Matching: first firing detection inside an episode = true positive (records TTD = windows until firing); firings outside any episode = false alarms; episodes with no firing within the horizon = misses. Overlapping episodes are not generated.

## 3. Metrics

Per detector x stream x drift type x magnitude:

- **TPR** = detected episodes / episodes (report with Wilson/binomial 95% CI given ~5-10 episodes per cell; cells with CI width > 0.3 marked low-power).
- **False-alarm rate** = false alarms per detector per week of stream time (converted using the stream's event rate; control streams give the alpha-consistent floor).
- **Precision@alert** = TP alerts / all alerts.
- **Time-to-detect** = median windows from t_start to first firing; distribution reported, not just mean.
- **Detector AUC** over score-vs-in-episode labels across all windows (threshold-free comparison between detector families).
- **Naive-vs-managed alert count**: raw threshold firings vs post hysteresis/dedup/cooldown, quantifying alert-fatigue reduction (TARGET: managed <= 50% of naive firings with no TPR loss - this is a target, to be verified).

## 4. Acceptance gates (targets)

| Gate | TARGET |
|---|---|
| TPR, medium+sudden, per detector family | >= 0.90 within <= 3 windows |
| TPR, medium+gradual | >= 0.70 within <= 6 windows |
| False alarms on clean control | <= 1 per detector per week |
| False alarms on real uncorrupted replay | <= 2 per detector per week |
| Precision@alert, high-severity tier | >= 0.70 |
| Median TTD overall | <= 2 windows |
| label_shift: covariate detectors correctly quiet | false-alarm contribution <= alpha |
| recurring drift: seasonal-aware baseline vs naive | seasonal-aware FPR <= 0.5x naive FPR |

Threshold selection per detector: pick the operating point maximizing TPR subject to the weekly FPR budget, from the measured score distributions - documented in `meta_eval/report.py` output, replacing folklore PSI=0.25.

## 5. Judge (quality scorer) calibration

- 400 prompt/output pairs, 2-annotator usefulness+correctness labels; report inter-annotator agreement (target Cohen kappa >= 0.6 on the task).
- LLM judge runs each pair twice (positions swapped): **position agreement** target >= 0.85; judge-human agreement target >= 0.75 (simple agreement + kappa).
- Verbosity bias: regression of judge margin on length difference; if |beta| significant, apply length-controlled score or report judge with bias note.
- Self-consistency: k=3 temperature-0 repeats must be identical (deterministic backend); disagreements flag judge-config bugs, not data.
- Judge drift watch: the judge is re-scored on a fixed anchor set weekly; anchor-score movement is itself a drift signal (monitor the monitor of the monitor).

## 6. Error analysis procedure

After each meta-eval run: confusion matrix per drift type; autopsy of (a) missed gradual episodes (expected: small magnitude + short ramp < window -> report minimum detectable magnitude curve), (b) false alarms on controls (expected: discrete-bin noise at small W, window-boundary artifacts, multimodal real data violating test assumptions - each bucketed with a count), (c) recurring-type seasonal confusion quantified explicitly on Airline.

## 7. Honest limitations

Synthetic ground truth measures detection of *injected* drift, not all production drift; corruption models are parametric; real-stream "misses" outside episodes cannot be validated; judge calibration is bounded by annotator agreement. These caveats ship with the scorecard.
