# Log Guide

- `store.py` reads and writes each split's log with plain `pyarrow.parquet` rather than `ArtifactWriter` and `ArtifactReader` on purpose: a log has no fixed schema, since it keeps every column of the original log.
