# Conformance

The conformance group checks whether the cases a model completes obey the rules the train cases
obey. It is a diagnostic: it does not compare the predicted suffix with the observed one.

## `conformance/conforms`

1 when the completed case, the prefix followed by the predicted suffix, satisfies every
constraint of the task's Declare model, and 0 otherwise. Its mean in a summary is the share of
completed cases that conform.

[Conformance](../probabilistic/conformance.md) explains the Declare model and the
[observed reference](../probabilistic/conformance.md#the-observed-reference), the share of real
cases that conform, which that mean is compared with.
