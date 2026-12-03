import dataclasses
import enum
import hashlib
import json
import pathlib
from collections.abc import Iterable, Mapping
from typing import Self

import pyarrow as pa

_PARQUET_KEY = b'pseval'


class InputRole(enum.StrEnum):
    """The role an artifact plays in producing another."""

    # The original log a benchmark is built from.
    ORIGINAL = 'original'
    # The benchmark generations and scores are produced on.
    BENCHMARK = 'benchmark'
    # The generations file scores are computed from.
    GENERATIONS = 'generations'


def digest(path: pathlib.Path) -> str:
    """Return the SHA-256 of a file's bytes."""
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def digest_files(paths: Iterable[pathlib.Path]) -> str:
    """Return the SHA-256 of several files' digests, each keyed by its file name.

    Args:
        paths: The files, their names distinct.

    Returns:
        str: The hex digest, independent of the order of `paths`.
    """
    digests = {path.name: digest(path) for path in paths}
    return hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()


@dataclasses.dataclass(frozen=True)
class Record:
    """What an artifact holds and what it was produced from, stored in its Parquet metadata.

    Attributes:
        dataset: The benchmark the artifact belongs to.
        model_name: The name of the model whose samples a generations or scores file holds, None
            on a benchmark.
        inputs: The digest of each artifact this one was produced from directly, by role:
            `ORIGINAL` for a benchmark, `BENCHMARK` for generations, and `BENCHMARK` and
            `GENERATIONS` for scores.
    """

    dataset: str
    model_name: str | None
    inputs: Mapping[InputRole, str]

    def attach_to(self, schema: pa.Schema) -> pa.Schema:
        """Return `schema` with this record in its metadata."""
        payload = {
            'dataset': self.dataset,
            'model_name': self.model_name,
            'inputs': dict(self.inputs),
        }
        return schema.with_metadata(
            (schema.metadata or {}) | {_PARQUET_KEY: json.dumps(payload, sort_keys=True).encode()}
        )

    @classmethod
    def from_schema(cls, schema: pa.Schema) -> Self:
        """Read the record from the schema of a Parquet file written by pseval.

        Args:
            schema: The file's Arrow schema.

        Returns:
            Record: The stored record.

        Raises:
            ValueError: If the schema holds none.
        """
        raw = (schema.metadata or {}).get(_PARQUET_KEY)
        if raw is None:
            raise ValueError('Missing pseval record: this file was not written by pseval.')
        payload = json.loads(raw)
        return cls(
            dataset=payload['dataset'],
            model_name=payload['model_name'],
            inputs={InputRole(role): value for role, value in payload['inputs'].items()},
        )

    def require_input(self, role: InputRole, expected: str) -> None:
        """Require the input of `role` to be the artifact whose digest is `expected`.

        Args:
            role: The role of the input.
            expected: The digest it must have.

        Raises:
            ValueError: If it is another one.
        """
        if self.inputs.get(role) != expected:
            raise ValueError(
                f'Produced from {role} {str(self.inputs.get(role))[:12]}, not from {expected[:12]}'
            )
