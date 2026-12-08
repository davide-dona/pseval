import dataclasses
import zlib
from collections.abc import Sequence
from typing import Self

import declarray
import numpy as np
import torch

from pseval._log import log as log_lib
from pseval.metrics import _conformance as conformance
from pseval.metrics import _pairing as pairing_lib
from pseval.metrics._signature import gram
from pseval.metrics._signature import kernel as kernel_lib

# Seeds the uniform that breaks PIT ties, together with the prefix.
PIT_SEED = 42


@dataclasses.dataclass(frozen=True, slots=True)
class MetricInputs:
    """One prefix's pairing and the values needed to compute its metrics."""

    # The prefix, its samples, and its observed suffix.
    pairing: pairing_lib.Pairing
    # Uniform in [0, 1) breaking PIT ties, seeded by the prefix alone.
    pit_noise: float
    # Signature kernel of the samples' activities and times.
    signature_kernels: gram.Kernels
    # Signature kernel of the samples' activities alone.
    activity_kernels: gram.Kernels
    # [K] Whether the prefix completed by each sample satisfies the Declare model.
    sample_full_conformance: np.ndarray
    # Whether the prefix completed by its observed suffix satisfies the Declare model.
    observed_full_conformance: float

    @classmethod
    def of_batch(
        cls,
        pairings: Sequence[pairing_lib.Pairing],
        *,
        declare_checker: declarray.Checker,
        signature_kernel: kernel_lib.SignatureKernel,
        device: torch.device,
    ) -> list[Self]:
        """Compute the inputs for a batch of prefixes.

        Args:
            pairings: Prefixes, their samples, and their observed suffixes, at least one.
            declare_checker: Checks full conformance of each prefix completed by each suffix.
            signature_kernel: Compares the samples of each prefix among themselves and with its
                observed suffix.
            device: The device the signature kernels are solved on.

        Returns:
            Metric inputs in input order.
        """
        kernels = signature_kernel.kernels(pairings=pairings, device=device)
        full_conformance = conformance.full(pairings=pairings, checker=declare_checker)
        return [
            cls(
                pairing=pairing,
                pit_noise=_pit_noise(pairing.forecast.prefix_ref),
                signature_kernels=pairing_kernels.joint,
                activity_kernels=pairing_kernels.activity,
                sample_full_conformance=pairing_conformance.samples,
                observed_full_conformance=pairing_conformance.observed,
            )
            for pairing, pairing_kernels, pairing_conformance in zip(
                pairings, kernels, full_conformance, strict=True
            )
        ]


def _pit_noise(prefix_ref: log_lib.PrefixRef) -> float:
    """The uniform breaking one prefix's PIT ties, seeded by the prefix."""
    seed = (PIT_SEED, zlib.crc32(prefix_ref.case_id.encode()), prefix_ref.length)
    return float(np.random.default_rng(seed).random())
