# Model Guide

The model boundary both settings share: what a model is handed, and the checks its answers must pass. The interface a model implements belongs to its setting, `point` or `probabilistic`.

## Layout

| Module | Owns |
| --- | --- |
| `answers.py` | `PredictedSuffix`, a `Suffix` a model predicted; `Answer`, what every setting's answer for one prefix offers, `prefix_ref` and `suffixes`; `AnswerPrefixes`, asking a model about one batch; and `answer_batches`, which asks a model about the given prefixes of a log in batches and checks each answer. |

## Contracts

- A model sees only a list of `Prefix` objects, built by `Log.prefix`, which copies: never anything past a prefix's last event.
- `answer_batches` is the one border a model's answers cross. It checks what holds in every setting: the prefix each answer continues, the length cap, and that each suffix holds one finite, non-negative inter-event time per activity. A check that only one setting needs, such as the sample count, belongs to that setting's `AnswerPrefixes`.
- `PredictedSuffix` is a log `Suffix` and checks nothing itself, and neither does an answer.
