# Log Guide

A log is a split as a model reads it: its cases, their events, and the prefixes scored on it. This package owns the `Log` type and its Parquet format, which every benchmark split is stored in.

## Layout

| Module | Owns |
| --- | --- |
| `log.py` | `Log`, `PrefixRef`, `PrefixBatch`, and `CaseId`. |
| `store.py` | The log Parquet format: `write`, `read`, and `check_case_columns`. |

## Contracts

- A log file holds one row per case, in log order, and only `store.py` names its columns:
    1. `case_id`, `shortest_prefix_length`, `case_start`, then the `Source.case_columns`;
    2. `events`, a list of structs with the event columns of `Log`.

    `store.check_case_columns` refuses a case column named `shortest_prefix_length` or `events`.
- A log file carries no provenance and is not written atomically: it lives only inside a benchmark directory, which `benchmark.create` creates fresh and the benchmark digest covers.
