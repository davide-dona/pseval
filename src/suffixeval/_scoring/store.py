import pathlib
from collections.abc import Mapping
from typing import Any

import pyarrow as pa

from suffixeval import _artifact as artifact
from suffixeval import _provenance as provenance_lib
from suffixeval._scoring import scorer as scorer_lib


def _schema(names: tuple[str, ...]) -> pa.Schema:
    """The schema of a scores file: one row per scored prefix, every metric a column.

    Args:
        names: The name of each metric, in column order.
    """
    return pa.schema([*artifact.PREFIX_FIELDS, *((name, pa.float64()) for name in names)])


class ScoresWriter(artifact.ArtifactWriter[scorer_lib.Score]):
    """A scores file, open for appending scores, its provenance naming the model, the task, and
    the generations file that were scored."""

    def __init__(
        self, path: pathlib.Path, provenance: provenance_lib.Provenance, names: tuple[str, ...]
    ) -> None:
        """
        Args:
            path: Destination file, replaced if it exists once writing succeeds.
            provenance: The model, the task, and the generations file that were scored.
            names: The name of each metric, in column order.
        """
        super().__init__(path=path, provenance=provenance, schema=_schema(names))

    @staticmethod
    def _encode(item: scorer_lib.Score) -> dict[str, Any]:
        return artifact.prefix_fields(item.prefix_ref) | item.values


class MetricScoresReader(artifact.ArtifactReader[scorer_lib.Score]):
    """A scores file holding a given set of metrics, open for reading."""

    def __init__(self, path: pathlib.Path, *, names: tuple[str, ...], content: str) -> None:
        """
        Args:
            path: The scores file.
            names: The name of each metric the file must hold, in column order.
            content: What the file must be, for the error message.

        Raises:
            ValueError: If the file holds other metrics, or no suffixeval provenance.
        """
        super().__init__(path=path, schema=_schema(names), content=content)

    @staticmethod
    def _decode(row: Mapping[str, Any]) -> scorer_lib.Score:
        prefix_columns = {name for name, _ in artifact.PREFIX_FIELDS}
        return scorer_lib.Score(
            prefix_ref=artifact.prefix_ref_of(row),
            values={name: value for name, value in row.items() if name not in prefix_columns},
        )
