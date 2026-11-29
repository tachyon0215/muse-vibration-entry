# Vibration Trend Classification and Onset Estimation

Entry for make.fun competition `u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`
("Vibration Trend Classification and Onset Estimation").

`main.py` (Python 3.13, standard library only) reads each `<id>.in`
in `MAKEFUN_INPUT_DIR` — a JSON object with `timestamps` and
`values` arrays — and writes `<id>.out` with `label` and
`onset_time` to `MAKEFUN_OUTPUT_DIR`.

Method: in log space, a low floor cluster of inactive readings is
split off at the widest log-gap below the main level; the brief's
insufficient-data rules A/B are applied to the remaining active
readings. The active series is smoothed with a rolling median (plus an
upper-quantile track for two-level series), restart transients are
suppressed, and flat / step / hinge / spike shapes are compared by
least squares via prefix sums. A change is confirmed only with the
brief's pre/post support; a short unconfirmed tail departure falls
under rule C. Rise onsets are refined with a hinge fit in raw space.

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/tachyon0215/muse-vibration-entry/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/tachyon0215/muse-vibration-entry/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Bounty: https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08
