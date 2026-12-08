# Conformance

The conformance family checks whether the cases a model completes obey the rules the train cases
obey. Neither metric is proper: they show whether a model breaks the process's rules, not how
close its samples are to the observed suffix.

A **Declare constraint** is a rule over a finished case, such as "every `a` is eventually followed
by a `b`". Each task holds a Declare model, the set of constraints mined on train at the
thresholds of the [protocol](../protocol.md#what-is-fitted-on-train); under the pseval protocol,
no train case violates them. A case
**fully conforms** when it satisfies every constraint of the model.

## `full_conformance_sample_rate`

The fraction of the prefix's samples whose completed case, the prefix followed by the sample,
fully conforms.

## `full_conformance_observed`

1 if the prefix followed by its observed suffix fully conforms, 0 otherwise. It does not depend
on the model: it is the reference for the sample rate.

Its mean over the scored prefixes is the conformance of the real test cases, which can fall below
1 since the constraints were mined on train. A model whose mean sample rate lies far below it
completes cases in ways the process does not; one whose rate lies far above it follows the train
rules more strictly than the test cases themselves.
