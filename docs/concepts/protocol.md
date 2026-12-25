# Protocol

The protocol turns an event log into a task: it drops cases that would distort scores,
splits the rest into train, validation, and test, and decides which test prefixes are scored.
Every constant it uses is a field of `suffixeval.Protocol`, and the values in parentheses below
are the suffixeval protocol. The steps run in the order below, since each one changes which cases
the next one sees.

## Filters

Two filters drop whole cases. Both follow Weytjens and De Weerdt, [Creating Unbiased Public
Benchmark Datasets with Data Leakage Prevention for Predictive Process
Monitoring](https://arxiv.org/abs/2107.01905) (2021), and both rest on one duration W: the
`max_duration_percentile` (95) percentile of case durations, first event to last, in the log as
read.

1. **Outliers.** A case running longer than W is dropped, and so is a case holding more events
   than the `max_length_percentile` (98.5) percentile of case lengths in the log as read.
2. **Late starts.** A log is a snapshot, so a case still running when it was extracted ends at
   its last recorded event, which would be scored as the true end. The **end window** is the
   last W of the log, ending at the last event the outlier filter leaves. A case starting inside
   the end window is dropped. Every kept case lasts at most W, so every case starting before the
   window finishes inside the log. The filter selects on start time, not on how a case ends, so
   it does not depend on the suffixes being scored.

## Split

The split is out of time, so a model is tested on cases that come after the ones it learned
from. Cases are ranked by start time, ties broken by case id. The **separation** is the start
time of the case ranked at the `1 - test_fraction` quantile (0.8 in the suffixeval protocol).

- **Train** holds the cases finished before the separation, apart from validation.
- **Validation** holds the latest-starting `validation_fraction` (0.2) of the cases finished
  before the separation.
- **Test** holds the cases still running at the separation, including cases that started before
  it.

Validation is the slice the paper uses to select its own models. It has a known bias: every
validation case finishes before the separation, so a long case starting just before it is
missing, and validation prefixes face shorter remaining times than test prefixes do. Removing the
bias would need a gap of W between validation and the separation, as the end window does for
test. On a log whose cases last long compared to its time span this leaves almost no train: on
BPIC 2019, W is 142 days, about a third of the time over which its cases start, and the gap would
leave almost no case to train.

## Scored prefixes

A prefix is the first events of a case. Every prefix of a train or validation case is scored,
except the whole case, which leaves nothing to predict. A test case has two exceptions:

- **Crossing cases.** On a test case that started before the separation, a prefix ending before
  the separation would be predicted by a model trained on cases from its future. Its shortest
  scored prefix is therefore the first one holding an event after the separation.
- **End window.** A prefix ending inside the end window is not scored. Only the cases short
  enough to finish before the end of the log are running there, so those prefixes would face
  biased short remaining times. The case itself stays, and its earlier prefixes are scored.

Every split stores the range as the `shortest_prefix_length` and `longest_prefix_length` columns,
once per case. A test case whose range is empty, because its first event after the separation
falls inside the end window, scores no prefix. `Log.prefix_refs()` returns exactly the scored
prefixes of a split.

## What is fitted on train

Everything a task fits is fitted on the train split alone:

- the vocabulary, which codes the train activities;
- the [time scale](metrics/probabilistic/signature-kernel.md#from-a-suffix-to-a-path) of the
  signature kernel;
- `max_suffix_length`, the most events a sample may hold: the longest train case minus one, since
  a prefix holds at least one event. A validation or test case may run longer than every train
  case, so its observed suffix may hold more events than any sample can;
- the Declare model that the [conformance metrics](metrics/probabilistic/conformance.md) check.

The Declare model keeps the constraints that hold across train: their support reaches
`declare_min_support` (0.05) and their confidence reaches `declare_min_confidence` (1.0, so no
train case violates them). `declare_max_cardinality` (2) caps the occurrence counts that
cardinality constraints, such as "at most two `a`", can name.
