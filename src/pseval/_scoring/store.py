import dataclasses
import pathlib
from collections.abc import Sequence
from typing import Self

import pandas as pd
import pyarrow as pa

from pseval import _artifact as artifact
from pseval import _provenance as provenance_lib
from pseval._scoring import summary as summary_lib
from pseval.metrics import _base as metrics_base

# The scores file: one row per test prefix, every metric a column.
SCHEMA = pa.schema(
    [
        *artifact.PREFIX_FIELDS,
        ('suffix_length', pa.int64()),
        *((name, pa.float64()) for name in metrics_base.metric_names()),
    ]
)


class ScoresWriter(artifact.ArtifactWriter):
    """A scores file, open for writing, its provenance naming the model, the benchmark, and the
    generations file that were scored.

    Used as a context manager, replacing the destination only once writing succeeds.
    """

    def __init__(self, path: pathlib.Path, provenance: provenance_lib.Provenance) -> None:
        """
        Args:
            path: Destination file, replaced if it exists once writing succeeds.
            provenance: The model, the benchmark, and the generations file that were scored.
        """
        super().__init__(path=path, provenance=provenance, schema=SCHEMA)

    def write(self, frames: Sequence[pd.DataFrame]) -> None:
        """Write every scored prefix as one table.

        Args:
            frames: Scored prefixes, one row each and frame after frame in file order, each
                holding every `SCHEMA` column, as `batch.Scorer.score` returns them.
        """
        self._write_table(
            pa.Table.from_batches(
                [
                    pa.RecordBatch.from_pandas(frame, schema=SCHEMA, preserve_index=False)
                    for frame in frames
                ],
                schema=SCHEMA,
            )
        )


@dataclasses.dataclass(frozen=True, eq=False)
class Scores:
    """The contents of a scores file.

    Attributes:
        frame: One row per test prefix: `case_id`, `prefix_length`, `suffix_length`, then every
            metric column, in `metrics_base.metric_names()` order.
        provenance: Where the scores come from.
    """

    frame: pd.DataFrame
    provenance: provenance_lib.Provenance

    @classmethod
    def read(cls, path: str | pathlib.Path) -> Self:
        """Read a scores file written by `ScoresWriter`.

        Args:
            path: The scores file.

        Returns:
            Scores: Every row of the file and its provenance.

        Raises:
            ValueError: If the file's columns are not `SCHEMA`, or it holds no pseval provenance.
        """
        with artifact.ArtifactReader(path=pathlib.Path(path), schema=SCHEMA) as reader:
            return cls(frame=reader.read_table().to_pandas(), provenance=reader.provenance)

    def summary(self) -> summary_lib.Summary:
        """Equal-weight means of every metric."""
        return summary_lib.summarize(frame=self.frame, names=metrics_base.metric_names())
