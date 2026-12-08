# Log Guide

## Layout

| Module | Owns |
| --- | --- |
| `case.py` | `Case`, one case with its structural event columns and the original extras, its alias `Prefix`, and `Suffix`, the events after a prefix. |
| `log.py` | `Log`, a split's cases and scored prefixes, and `PrefixRef`. |
| `store.py` | The log Parquet format: `read` and `write`. |

## Contracts

- Events are nested: a `Log` holds `Case` objects, each holding its own event columns, and a forecast holds `Suffix` objects. No module outside a Parquet store or a kernel boundary handles flat arrays with offsets.
- A log keeps its scored prefix lengths as one `range` per case, keyed by case id, never on `Case`: a prefix is a `Case`, and its case's scored lengths usually stop at the case length, which a model must not see.
- Log types hold data and check nothing: `Case`, `Log`, and `Suffix` trust their callers. Data is checked where it enters, by `read_original` for an original log and by `forecast_batches` for a model's samples.
- `Case` holds its structural columns as fields, `activities`, `resources`, and `inter_event_minutes`, and the original log's other columns apart, in `attributes` and `event_attributes` under their original names, so no original name can clash with a structural one.
- `Suffix` lives here, not in `_model`, because `Case.suffix` builds one and `_model` imports `_log`.
- `Case.prefix` copies its arrays, so a prefix handed to a model reaches nothing past its last event. `Case.suffix` and the case's own columns are read-only views.
- `store.py` declares the fixed columns of a log file, one row per case: the case id, the shortest and longest scored prefix lengths, `case_start`, and one list per structural event column. The original extras follow as an `attributes` struct and an `event_attributes` struct of lists, each written only when the log holds some, since Parquet stores no empty struct. It uses plain `pyarrow.parquet` rather than `ArtifactWriter` and `ArtifactReader` on purpose: a split is part of the task, so it carries no provenance, and its extras have no fixed schema. It converts each column straight between Arrow and numpy, a column at a time, so every column keeps its type. A NaN is written as a missing value, since pandas marks missing text with one, and read back as None in a text column.
