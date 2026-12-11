import pathlib
from collections.abc import Mapping
from typing import Any

import pyarrow as pa

from pseval import _artifact as artifact
from pseval import _provenance as provenance_lib
from pseval._scoring import scorer as scorer_lib
from pseval.metrics import _registry as registry

# The scores file: one row per scored prefix, every metric a column.
SCHEMA = pa.schema(
    [*artifact.PREFIX_FIELDS, *((name, pa.float64()) for name in registry.metric_names())]
)


class ScoresWriter(artifact.ArtifactWriter[scorer_lib.Score]):
    """A scores file, open for writing, one block of scores per batch, its provenance naming the
    model, the task, and the generations file that were scored."""

    def __init__(self, path: pathlib.Path, provenance: provenance_lib.Provenance) -> None:
        """
        Args:
            path: Destination file, replaced if it exists once writing succeeds.
            provenance: The model, the task, and the generations file that were scored.
        """
        super().__init__(path=path, provenance=provenance, schema=SCHEMA)

    @staticmethod
    def _encode(item: scorer_lib.Score) -> dict[str, Any]:
        return artifact.prefix_fields(item.prefix_ref) | item.values


class ScoresReader(artifact.ArtifactReader[scorer_lib.Score]):
    """A scores file, open for reading one block of scores at a time.

    Use it as a context manager. `read_block` decodes one block, so a large file never sits in
    memory whole.
    """

    def __init__(self, path: str | pathlib.Path) -> None:
        """
        Args:
            path: The scores file.

        Raises:
            ValueError: If the file is not a scores file, or it holds no pseval provenance.
        """
        super().__init__(path=pathlib.Path(path), schema=SCHEMA)

    @staticmethod
    def _decode(row: Mapping[str, Any]) -> scorer_lib.Score:
        return scorer_lib.Score(
            prefix_ref=artifact.prefix_ref_of(row),
            values={name: row[name] for name in registry.metric_names()},
        )
