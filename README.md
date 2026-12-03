# Vibration Trend Classification and Onset Estimation — make.fun entry

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/tkwsnb/makefun-vibration/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/tkwsnb/makefun-vibration/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A single-file Python 3.13 program (`main.py`, standard library only) that reads
an irregularly sampled vibration series, classifies its baseline trend
(`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`) and estimates the onset of any change, for make.fun's
**Vibration Trend Classification and Onset Estimation** bounty.

Pipeline: low inactive-floor removal, rules A/B insufficient-data checks,
isolated-glitch removal, time-binned median aggregation, then competing
step / rise / spike models in log-amplitude space with Theil–Sen slope
checks and a rule-C tail test. Deterministic — no wall clock, no randomness.

Practice set: 8/8 dev cases pass the official checker (onset errors ≤ 1.11 days),
77/77 on self-built synthetic + adversarial suites, ~17 ms per case,
worst 30,000-reading case 664 ms (cap 1,200 ms).
