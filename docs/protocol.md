# Protocol

The protocol turns an event log into a benchmark: it drops cases that would distort scores,
splits the rest into train, validation, and test, and decides which test prefixes are scored.
Every constant it uses is a field of `pseval.Protocol`, and the defaults are the
pseval protocol. The steps run in the order below, since each one changes which cases the next
one sees.

## Filters

Three filters drop whole cases.

1. **Length outliers.** A case holding more events than the `max_length_percentile` (98.5)
   percentile of case lengths in the whole log is dropped. That cutoff, minus one, is also the
   benchmark's `max_suffix_length`, since a prefix holds at least one event.
2. **Duration outliers.** A case running longer, first event to last, than the
   `max_duration_percentile` (99.9) percentile of case durations is dropped. Such a case usually
   comes from a broken timestamp rather than a slow process.
3. **Late starts.** A log is a snapshot, so a case still running when it was extracted ends at
   its last recorded event, which would be scored as the true end. A case is dropped if it starts
   later than the `min_observed_duration_percentile` (95) percentile of the remaining case
   durations before the log's last event. The filter selects on start time, not on how a case
   ends, so it does not depend on the suffixes being scored.

The first two percentiles are measured on the log as read, the third on what the outlier filters
leave.

## Split

The split is out of time, so a model is tested on cases that come after the ones it learned
from. Cases are ranked by start time, ties broken by case id. The **separation** is the start
time of the case ranked at the `1 - test_fraction` quantile (0.8 by default).

- **Train** holds the cases finished before the separation.
- **Test** holds the cases still running at the separation, including cases that started before
  it.
- **Validation** is a seeded (`split_seed`) random sample of whole train cases, sized to about
  `validation_fraction` (0.15) of all kept cases.

Validation is a random sample rather than a time slice because a slice ending at the separation
would lose every long case starting inside it to test, so its prefixes would face far shorter
remaining times than test prefixes do. The cost is that a validation prefix may be predicted by a
model trained on cases from its future, which makes validation scores optimistic. An
out-of-time validation split is planned.

## Scored prefixes

A prefix is the first events of a case, and every prefix shorter than its case is scored. The
exception is a test case that started before the separation: its prefixes ending before the
separation would be predicted by a model trained on cases from their future. Its shortest scored
prefix is therefore the first one holding an event after the separation.

Every split stores this as the `shortest_prefix_length` column, repeated on each event of a
case. It is 1 on every train and validation case and on every test case that started at or after
the separation. `Log.prefix_refs()` returns exactly the scored prefixes of a split.

## What is fitted on train

The scorer is fitted on the train split alone: the activity vocabulary, a hard and a soft Declare
model, and the calibration of the signature kernel.

A **Declare constraint** is a rule over a finished case, such as "every `a` is eventually
followed by a `b`". The two models differ in which constraints they keep:

- The hard model keeps the constraints that hold across train: their support reaches
  `declare_hard_min_support` (0.05) and their confidence reaches `declare_hard_min_confidence`
  (1.0, so no train case violates them).
- The soft model keeps every constraint at least one train case satisfies.

`declare_max_cardinality` (2) caps the occurrence counts that cardinality constraints, such as
"at most two `a`", can name in both models.
