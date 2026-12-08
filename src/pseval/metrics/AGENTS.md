# Metrics Guide

## Contracts

- Every metric reads one prefix's `Pairing`: its prefix, the model's `Forecast`, and the observed `Suffix`, each a nested object.
- Samples and the observed suffix stay separate values from `Pairing` to every metric: `MetricInputs` holds each quantity once for the samples and once for the observed suffix, and the kernels as `between_samples` and `to_observed`. No module orders them in one sequence or splits them by position.
- Flat arrays with offsets appear only where an external kernel demands them, right before the call: `_signature/solver.py` gathers the paths into one table of points for pySigLib. The Declare checker takes one name array per completed trace; the only cut by sizes left is its batched result, split back into each pairing's samples in `_conformance.py`.
- `MetricInputs.of_batch` only assembles: `_signature/kernel.py` computes the kernels and `_conformance.py` the full conformance, each from the `Pairing`s.
- Only the signature kernel reads the vocabulary: it codes each activity as a path axis, and every activity unseen in train as `UNK`. The Declare checker reads activity names, since an activity its model does not mention matches no constraint whatever its name.
