import dataclasses
import functools
import types
from collections.abc import Mapping, Sequence
from typing import Self

from suffixeval._log import case as case_lib


@dataclasses.dataclass(frozen=True, slots=True)
class PrefixRef:
    """A reference to one prefix of a log: the first `length` events of case `case_id`.

    It names the prefix without holding its events: `Log.prefix` gathers those.

    Attributes:
        case_id: The case the prefix is taken from.
        length: The number of events the prefix holds. Together with `case_id`, this uniquely
            identifies the prefix in a log.
    """

    case_id: case_lib.CaseId
    length: int

    @classmethod
    def of(cls, prefix: case_lib.Prefix) -> Self:
        """The reference naming a prefix.

        Args:
            prefix: The prefix.

        Returns:
            PrefixRef: Its case id and length.
        """
        return cls(case_id=prefix.case_id, length=len(prefix))


class Log:
    """A log of cases, each a sequence of events, and the prefixes scored on it."""

    def __init__(
        self,
        cases: Sequence[case_lib.Case],
        scored_prefix_lengths: Mapping[case_lib.CaseId, range],
    ) -> None:
        """
        Args:
            cases: The cases, in log order.
            scored_prefix_lengths: The lengths of the scored prefixes of each case, by case id,
                each a range of step 1 from at least 1 to at most the case length minus 1. A case
                scores no prefix when its range is empty.
        """
        self._cases = tuple(cases)
        self._scored_prefix_lengths = {
            case.case_id: scored_prefix_lengths[case.case_id] for case in self._cases
        }

    @property
    def cases(self) -> tuple[case_lib.Case, ...]:
        """The cases, in log order."""
        return self._cases

    def __len__(self) -> int:
        """How many cases the log holds."""
        return len(self._cases)

    @property
    def scored_prefix_lengths(self) -> Mapping[case_lib.CaseId, range]:
        """The lengths of the scored prefixes of each case, by case id, in log order.

        A case's range starts at 1 except on the test cases running across the split separation,
        whose prefixes ending before it would be predicted with training data from their future.
        It stops at the case length except on the test cases running into the end of the log,
        whose prefixes ending there would be scored only on the cases short enough to finish.
        """
        # Read-only, so no caller changes which prefixes are scored.
        return types.MappingProxyType(self._scored_prefix_lengths)

    def prefix_refs(self) -> list[PrefixRef]:
        """Reference the scored prefixes of this log, in log order.

        Returns:
            list[PrefixRef]: Every scored prefix of every case.
        """
        return [
            PrefixRef(case_id=case_id, length=length)
            for case_id, lengths in self._scored_prefix_lengths.items()
            for length in lengths
        ]

    def prefix(self, prefix_ref: PrefixRef) -> case_lib.Prefix:
        """The events of a prefix of this log, nothing past its last.

        Args:
            prefix_ref: A prefix of this log.

        Returns:
            Prefix: The prefix, with its case fields.
        """
        return self._case(prefix_ref).prefix(prefix_ref.length)

    def suffix(self, prefix_ref: PrefixRef) -> case_lib.Suffix:
        """The observed suffix of a prefix of this log.

        Args:
            prefix_ref: A prefix of this log.

        Returns:
            Suffix: The events of its case after the prefix.
        """
        return self._case(prefix_ref).suffix(prefix_ref.length)

    def _case(self, prefix_ref: PrefixRef) -> case_lib.Case:
        """The case a prefix is taken from."""
        return self._cases[self._case_index[prefix_ref.case_id]]

    @functools.cached_property
    def _case_index(self) -> dict[case_lib.CaseId, int]:
        return {case.case_id: index for index, case in enumerate(self._cases)}
