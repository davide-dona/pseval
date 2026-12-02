from pseval.metrics import inputs as inputs_lib


def conformance(inputs: inputs_lib.MetricInputs) -> dict[str, float]:
    """The conformance columns of one inputs."""
    return {
        'full_conformance_sample_rate': float(inputs.draw_full_conformance.mean()),
        'full_conformance_observed': inputs.observed_full_conformance,
    }
