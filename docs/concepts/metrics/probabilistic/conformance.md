# Conformance

The conformance group checks whether the cases a model completes obey the rules the train cases
obey. Its metric is not proper: it shows whether a model breaks the process's rules, not how
close its samples are to the observed suffix.

A **Declare constraint** is a rule over a finished case, such as "every `a` is eventually followed
by a `b`". Each task holds a Declare model, the set of constraints mined on train at the thresholds
of the [protocol](../../protocol.md#what-is-fitted-on-train); under the suffixeval protocol, no
train case violates them. A case **fully conforms** when it satisfies every constraint of the model.

## `conformance/sample_rate`

The fraction of the prefix's samples whose completed case, the prefix followed by the sample,
fully conforms.

## The observed reference

The real cases need not fully conform either, since the constraints were mined on train. The
task measures, for each evaluation split, the share of its scored prefixes whose case fully
conforms, each case counting once per scored prefix as in a summary:
`task.validation_conformance` and `task.test_conformance`. It does not depend on the model, so it
is a number of the task rather than a metric.

Compare a summary's `conformance/sample_rate` with the reference of the same split. A model whose
rate lies far below it completes cases in ways the process does not; one whose rate lies far
above it follows the train rules more strictly than the real cases themselves.
