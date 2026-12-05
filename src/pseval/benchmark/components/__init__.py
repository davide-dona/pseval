# Imported for their side effect: defining each component registers it.
from pseval.benchmark.components import (  # noqa: F401
    declare,
    generation_limits,
    time_scale,
    vocabulary,
)
from pseval.benchmark.components.base import REGISTRY, Component

__all__ = ['REGISTRY', 'Component']
