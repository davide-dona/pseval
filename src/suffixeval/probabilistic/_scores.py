import pathlib

from suffixeval._scoring import store as scoring_store
from suffixeval.probabilistic._metrics import metrics as metrics_lib


class ScoresReader(scoring_store.MetricScoresReader):
    """A probabilistic scores file, open for reading.

    Use it as a context manager. `batches` decodes the file a batch of scores at a time, so a large
    file never sits in memory whole.
    """

    def __init__(self, path: str | pathlib.Path) -> None:
        """
        Args:
            path: The scores file.

        Raises:
            ValueError: If the file is not a probabilistic scores file, or it holds no suffixeval
                provenance.
        """
        super().__init__(
            path=pathlib.Path(path),
            names=metrics_lib.NAMES,
            content='a probabilistic scores file',
        )
