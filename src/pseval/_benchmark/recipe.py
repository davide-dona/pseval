import dataclasses
import pathlib
from typing import ClassVar, NewType, Self

from pseval import _artifact as artifact

# The name of a benchmark, which `Benchmark.from_hub` looks it up by.
BenchmarkName = NewType('BenchmarkName', str)


@dataclasses.dataclass(frozen=True)
class Source:
    """How to read the original log, a CSV file with one row per event. Every column named here is
    a column of that file.

    Attributes:
        separator: The field separator.
        case_column: The case id, renamed `case_id`.
        activity_column: The activity, renamed `activity`.
        resource_column: The resource, renamed `resource`.
        timestamp_column: The event time, from which `case_start` and `inter_event_minutes` are
            derived.
        text_columns: Columns read as text rather than inferred.
        case_columns: Case attributes, constant within each case. Every other column is an event
            attribute.
    """

    separator: str
    case_column: str
    activity_column: str
    resource_column: str
    timestamp_column: str
    text_columns: tuple[str, ...]
    case_columns: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class Protocol:
    """The constants that turn a log into a benchmark. The pseval protocol is the one every
    published recipe and `recipes/example.json` hold.

    Every percentile is over the cases of the log as read, unless noted. The `declare_` constants
    select the Declare constraints mined on train.

    Attributes:
        validation_fraction: Fraction of the kept cases moved from train to validation.
        test_fraction: Fraction of the kept cases starting after the train and test separation.
        split_seed: Seed choosing the validation cases.
        max_length_percentile: Case length, in events, above which a case is dropped.
        max_duration_percentile: Case duration above which a case is dropped.
        min_observed_duration_percentile: Case duration, after the two filters above, that a kept
            case must start before the end of the log.
        declare_min_support: Least non-vacuous support of a kept constraint.
        declare_min_confidence: Least confidence of a kept constraint.
        declare_max_cardinality: Largest occurrence count of the cardinality templates.
    """

    validation_fraction: float
    test_fraction: float
    split_seed: int
    max_length_percentile: float
    max_duration_percentile: float
    min_observed_duration_percentile: float
    declare_min_support: float
    declare_min_confidence: float
    declare_max_cardinality: int


@dataclasses.dataclass(frozen=True)
class Recipe:
    """Everything a benchmark is built from: its name, the log it reads, and the protocol.

    Attributes:
        name: The benchmark's name.
        source: How to read the original log.
        protocol: The filters, split, and Declare constants applied to it.
    """

    FILE: ClassVar[str] = 'recipe.json'

    name: BenchmarkName
    source: Source
    protocol: Protocol

    def save(self, path: str | pathlib.Path) -> None:
        """Write this recipe as JSON, every field included.

        Args:
            path: The destination file.
        """
        artifact.write_json(path=pathlib.Path(path), payload=dataclasses.asdict(self))

    @classmethod
    def load(cls, path: str | pathlib.Path) -> Self:
        """Read a recipe written by `save`.

        Args:
            path: The recipe file.

        Returns:
            Recipe: The recipe, every field read from the file.

        Raises:
            KeyError: If the file misses a field.
            TypeError: If the file misses a field or names an unknown one. The recipe classes
                have no defaults, so a file keeps its meaning across releases.
        """
        payload = artifact.read_json(pathlib.Path(path))
        source = payload['source']
        return cls(
            **payload
            | {
                'name': BenchmarkName(payload['name']),
                'source': Source(
                    **source
                    | {
                        'text_columns': tuple(source['text_columns']),
                        'case_columns': tuple(source['case_columns']),
                    }
                ),
                'protocol': Protocol(**payload['protocol']),
            }
        )
