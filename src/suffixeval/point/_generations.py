import pathlib
from collections.abc import Mapping
from typing import Any

import pyarrow as pa

from suffixeval import _artifact as artifact
from suffixeval import _provenance as provenance_lib
from suffixeval._model import answers as answers_lib
from suffixeval.point import _prediction as prediction_lib

# The generations file: one row per test prefix, holding the predicted suffix's activity names and
# float64 inter-event minutes.
# Observed suffixes are not stored: scoring reads them from the task.
SCHEMA = pa.schema(
    [
        *artifact.PREFIX_FIELDS,
        ('activities', pa.list_(pa.field(name='element', type=pa.string()))),
        ('inter_event_minutes', pa.list_(pa.field(name='element', type=pa.float64()))),
    ]
)


class GenerationsWriter(artifact.ArtifactWriter[prediction_lib.Prediction]):
    """A generations file, open for appending predictions, its provenance naming the model and the
    task that produced the generations."""

    def __init__(self, path: pathlib.Path, provenance: provenance_lib.Provenance) -> None:
        """
        Args:
            path: Destination file, replaced if it exists once writing succeeds.
            provenance: The model and the task that produced the generations.
        """
        super().__init__(
            path=path,
            provenance=provenance,
            schema=SCHEMA,
            parquet_options={'compression': 'zstd'},
        )

    @staticmethod
    def _encode(item: prediction_lib.Prediction) -> dict[str, Any]:
        return artifact.prefix_fields(item.prefix_ref) | {
            'activities': item.suffix.activities,
            'inter_event_minutes': item.suffix.inter_event_minutes,
        }


class GenerationsReader(artifact.ArtifactReader[prediction_lib.Prediction]):
    """A point generations file, open for reading.

    Use it as a context manager. `batches` decodes the file a batch of predictions at a time, so a
    large file never sits in memory whole.
    """

    def __init__(self, path: str | pathlib.Path) -> None:
        """
        Args:
            path: The generations file.

        Raises:
            ValueError: If the file is not a point generations file, or it holds no suffixeval
                provenance.
        """
        super().__init__(path=pathlib.Path(path), schema=SCHEMA, content='a point generations file')

    @staticmethod
    def _decode(row: Mapping[str, Any]) -> prediction_lib.Prediction:
        return prediction_lib.Prediction(
            prefix_ref=artifact.prefix_ref_of(row),
            suffix=answers_lib.PredictedSuffix(
                activities=row['activities'], inter_event_minutes=row['inter_event_minutes']
            ),
        )
