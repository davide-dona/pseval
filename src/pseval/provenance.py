import dataclasses
import hashlib
import json
import pathlib
from collections.abc import Iterable
from typing import NewType, Self

import pyarrow as pa

_PARQUET_KEY = b'pseval'

# The SHA-256 hex digest that identifies an artifact.
Digest = NewType('Digest', str)


@dataclasses.dataclass(frozen=True)
class Provenance:
    """Where an artifact comes from, stored in its Parquet metadata.

    Each artifact names the digest of every artifact it was produced from directly.

    Attributes:
        model: The name of the model whose samples a generations or scores file holds.
        log: The digest of the log a benchmark was built from.
        benchmark: The digest of the benchmark generations or scores were produced on.
        generations: The digest of the generations file scores were computed from.
    """

    model: str | None = None
    log: Digest | None = None
    benchmark: Digest | None = None
    generations: Digest | None = None

    def stamp(self, schema: pa.Schema) -> pa.Schema:
        """Add the provenance to a Parquet schema's metadata, returning a new schema."""
        payload = json.dumps(dataclasses.asdict(self), sort_keys=True).encode()
        return schema.with_metadata((schema.metadata or {}) | {_PARQUET_KEY: payload})

    @classmethod
    def read(cls, schema: pa.Schema) -> Self:
        """Read the provenance from the schema of a Parquet file written by pseval.

        Args:
            schema: The file's Arrow schema.

        Returns:
            Provenance: The stored provenance.

        Raises:
            ValueError: If the schema holds none.
        """
        raw = (schema.metadata or {}).get(_PARQUET_KEY)
        if raw is None:
            raise ValueError('Missing pseval provenance: this file was not written by pseval.')
        payload = json.loads(raw)
        return cls(
            model=payload['model'],
            log=_optional_digest(payload['log']),
            benchmark=_optional_digest(payload['benchmark']),
            generations=_optional_digest(payload['generations']),
        )

    def require_benchmark_digest(self, expected: Digest) -> None:
        """Require the artifact to have been produced on the benchmark whose digest is `expected`.

        Args:
            expected: The benchmark's digest.

        Raises:
            ValueError: If it was produced on another one.
        """
        if self.benchmark != expected:
            raise ValueError(
                f'Produced on benchmark {str(self.benchmark)[:12]}, not on {expected[:12]}'
            )


def _optional_digest(value: str | None) -> Digest | None:
    return None if value is None else Digest(value)


def digest(path: pathlib.Path) -> Digest:
    """Return the SHA-256 of a file's bytes."""
    with path.open('rb') as file:
        return Digest(hashlib.file_digest(file, 'sha256').hexdigest())


def digest_files(paths: Iterable[pathlib.Path]) -> Digest:
    """Return the SHA-256 of several files' digests, each keyed by its file name.

    Args:
        paths: The files, their names distinct.

    Returns:
        Digest: The digest, independent of the order of `paths`.
    """
    digests = {path.name: digest(path) for path in paths}
    return Digest(hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest())
