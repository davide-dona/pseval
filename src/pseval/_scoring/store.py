import pathlib
from collections.abc import Mapping
from typing import Any

import pyarrow as pa

from pseval import _artifact as artifact
from pseval import _provenance as provenance_lib
from pseval.metrics import _evaluator as evaluator_lib
from pseval.metrics import _score as score_lib

# The scores file: one row per scored prefix, every metric a column.
SCHEMA = pa.schema(
    [*artifact.PREFIX_FIELDS, *((name, pa.float64()) for name in evaluator_lib.metric_names())]
)


class ScoresWriter(artifact.ArtifactWriter[score_lib.Score]):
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
    def _encode(item: score_lib.Score) -> dict[str, Any]:
        return artifact.prefix_fields(item.prefix_ref) | item.values


class ScoresReader(artifact.ArtifactReader[score_lib.Score]):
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
    def _decode(row: Mapping[str, Any]) -> score_lib.Score:
        return score_lib.Score(
            prefix_ref=artifact.prefix_ref_of(row),
            values={name: row[name] for name in evaluator_lib.metric_names()},
        )
