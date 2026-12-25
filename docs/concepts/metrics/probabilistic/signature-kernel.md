# Signature kernel

The [joint](joint.md) and [activity](activity.md) scores compare whole suffixes, which differ in
length, order, and timing. They do so through the **signature kernel**, a similarity between
sequences that is 1 for two equal sequences and falls toward 0 as they differ (Király and
Oberhauser, [Kernels for sequentially ordered data](https://jmlr.org/papers/v20/16-314.html),
2019).

## From a suffix to a path

The kernel compares paths, so suffixeval first draws each suffix as a path in a space with one time
axis and one axis per vocabulary activity. The path starts at the origin, and each event moves it
in two steps:

1. along the time axis, by `time_scale * log1p(minutes)`, where `minutes` is the event's
   inter-event time;
2. along its activity's axis, by 1.

The path of a suffix therefore records the order of its activities and the waits between them.
The activity path used by the [activity score](activity.md) drops the time steps and keeps only
the activity steps.

The logarithm keeps a wait of weeks from dwarfing a wait of minutes. `time_scale` is fitted on the
train split, so that the mean time step has the length of an activity step: neither the
activities nor the times dominate the kernel. It is stored in the task's `metadata.json`.

## The kernel

The signature of a path is the sequence of its iterated integrals. A path of these suffixes never
moves backward along an axis, so its signature determines its sequence of steps. The signature
kernel is the inner product of two signatures. suffixeval normalizes it so that every path has
similarity 1 with itself:

$$
k(x, y) = \frac{K(x, y)}{\sqrt{K(x, x) \, K(y, y)}}
$$

Every step of a path is non-negative, so $k(x, y)$ lies in $[0, 1]$.

Before the kernel is computed, every path is scaled by 1/2. The scale sets how fast the kernel
falls as two suffixes differ: at 1/2, swapping two adjacent activities keeps the kernel near
0.95, while two unrelated suffixes fall toward 0 as they grow.

The kernels are solved in float64, since the kernel of a long suffix with itself exceeds the float32
range. `probabilistic.score` and `probabilistic.validate` solve them on the device given by their
`device` argument, CUDA by default.
