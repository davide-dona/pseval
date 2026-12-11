# Remaining time

The remaining time group scores how long the case has left to run. The remaining time of a
suffix is the sum of its inter-event times, from the prefix's last event to the suffix's last
event, converted to days. A sample with no event has a remaining time of 0.

Its three metrics are the time counterparts of the [suffix length](suffix-length.md) ones, with
the same formulas over remaining times instead of lengths.

## `remaining_time/crps_days`

The fair CRPS of the sample remaining times against the observed remaining time, in days
(see [Suffix length](suffix-length.md) for the formula). It is proper,
0 when every sample takes exactly the observed time, and lower is better.

## `remaining_time/crps_spread_days`

The spread term of that CRPS, half the mean distance in days between the remaining times of two
distinct samples.

## `remaining_time/pit`

Where the observed remaining time falls among the sample remaining times, as a randomized PIT
quantile in $[0, 1]$, read as `suffix_length/pit` is (see [Suffix length](suffix-length.md)).
Quantiles piled near 0 mean the model forecasts the case running longer than it did; near 1,
shorter.
