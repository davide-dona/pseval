# Remaining time

The remaining time group scores how long the case has left to run. The remaining time of a suffix
is the sum of its inter-event times, from the prefix's last event to the suffix's last event. A
suffix with no event has a remaining time of 0.

## `remaining_time/absolute_error_days`

The absolute difference between the predicted and the observed remaining time. It is measured in
days, and lower is better. Its mean in a summary is the mean absolute error (MAE).

The error reads the total only: a suffix that spreads the right total wrongly over its events
scores 0.
