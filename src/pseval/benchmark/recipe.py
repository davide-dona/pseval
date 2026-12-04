import dataclasses
import json
import pathlib
from typing import Any, NewType, Self

from pseval import provenance as provenance_lib

# The name of a benchmark, which `Benchmark.from_hub` looks it up by.
BenchmarkName = NewType('BenchmarkName', str)


@dataclasses.dataclass(frozen=True)
class Source:
    """How to read the original log a benchmark is built from.

    Attributes:
        log_digest: The digest of the original log file, which `build` requires it to match.
        separator: The field separator of the original CSV file.
        case_column: The original column holding each event's case id, renamed `case_id`.
        activity_column: The original column holding each event's activity, renamed `activity`.
        resource_column: The original column holding each event's resource, renamed `resource`.
        timestamp_column: The original column holding each event's time, renamed `timestamp`.
        text_columns: Further original columns read as text rather than inferred.
        case_columns: Further original columns holding case attributes rather than event
            attributes, each constant within every case. Every other column is an event
            attribute.
    """

    log_digest: provenance_lib.Digest
    separator: str
    case_column: str
    activity_column: str
    resource_column: str
    timestamp_column: str
    text_columns: tuple[str, ...] = ()
    case_columns: tuple[str, ...] = ()


def log_digest(path: str | pathlib.Path) -> provenance_lib.Digest:
    """Return the digest of an original log file, as `Source.log_digest` names it.

    Args:
        path: The original log file.

    Returns:
        provenance_lib.Digest: The SHA-256 of the file's bytes.
    """
    return provenance_lib.digest(pathlib.Path(path))


@dataclasses.dataclass(frozen=True)
class Protocol:
    """The constants that turn a log into a benchmark: its filters, split, and fitted scorer.

    The defaults are the pseval protocol.

    Attributes:
        validation_fraction: Fraction of all kept cases drawn from the train cases for validation.
        test_fraction: Fraction of all kept cases the train and test separation is placed at.
        split_seed: Seed choosing the validation cases.
        max_length_percentile: Percentile of case length, in events, above which a case is dropped,
            measured on the whole log as read.
        max_duration_percentile: Percentile of case duration above which a case is dropped,
            measured on the whole log as read.
        min_observed_duration_percentile: Percentile of case duration, after the outlier filters,
            that a kept case must start at least that long before the end of the log.
        declare_hard_min_support: Least non-vacuous support a hard Declare constraint reaches.
        declare_hard_min_confidence: Least confidence a hard Declare constraint reaches.
        declare_max_cardinality: Largest occurrence count of the Declare cardinality templates.
    """

    validation_fraction: float = 0.15
    test_fraction: float = 0.2
    split_seed: int = 42
    max_length_percentile: float = 98.5
    max_duration_percentile: float = 99.9
    min_observed_duration_percentile: float = 95.0
    declare_hard_min_support: float = 0.05
    declare_hard_min_confidence: float = 1.0
    declare_max_cardinality: int = 2


@dataclasses.dataclass(frozen=True)
class Recipe:
    """Everything a benchmark is built from: its name, the log it reads, and the protocol.

    Attributes:
        name: The benchmark's name.
        source: How to read the original log.
        protocol: The filters, split, and scorer constants applied to it.
    """

    name: BenchmarkName
    source: Source
    protocol: Protocol

    def save(self, path: str | pathlib.Path) -> None:
        """Write this recipe as JSON, every field included.

        Args:
            path: The destination file.
        """
        pathlib.Path(path).write_text(
            json.dumps(dataclasses.asdict(self), indent=2, sort_keys=True) + '\n'
        )

    @classmethod
    def load(cls, path: str | pathlib.Path) -> Self:
        """Read a recipe written by `save`.

        Args:
            path: The recipe file.

        Returns:
            Recipe: The recipe, every field read from the file.

        Raises:
            ValueError: If the file misses a field or names an unknown one. Defaults never fill a
                missing field, so a file keeps its meaning across releases.
        """
        fields = _require_fields(json.loads(pathlib.Path(path).read_text()), cls)
        source = _require_fields(fields['source'], Source)
        return cls(
            name=BenchmarkName(fields['name']),
            source=Source(
                **source
                | {
                    'log_digest': provenance_lib.Digest(source['log_digest']),
                    'text_columns': tuple(source['text_columns']),
                    'case_columns': tuple(source['case_columns']),
                }
            ),
            protocol=Protocol(**_require_fields(fields['protocol'], Protocol)),
        )


def _require_fields(fields: dict[str, Any], kind: type) -> dict[str, Any]:
    """Return `fields` if it names exactly the fields of the dataclass `kind`, else raise
    `ValueError`."""
    expected = {field.name for field in dataclasses.fields(kind)}
    if set(fields) != expected:
        missing, unknown = sorted(expected - set(fields)), sorted(set(fields) - expected)
        raise ValueError(f'{kind.__name__} fields differ: missing {missing}, unknown {unknown}')
    return fields
