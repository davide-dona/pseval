# Concepts

pseval evaluates models of how a running process continues. An event log records many runs of
one process, such as the loan applications of a bank. Each run is a **case**, a sequence of
events in time order, and each event holds an activity, such as "Accept offer", and a time.

A **prefix** is the first events of a case, the part observed while the case is still running.
Its **suffix** is every event after it, up to the end of the case. Given a prefix, a
probabilistic suffix model does not predict one suffix: it draws `K` **samples**, possible
suffixes, from the distribution it believes the suffix follows. The `K` samples for one prefix
form a **forecast**.

pseval decides everything that gives a reported number its meaning, and the model author decides
everything else:

1. A **task** fixes the data. It holds one event log split into train, validation, and test, and
   the state fitted on train that generation and scoring use. The **pseval benchmark** is the
   collection of published tasks.
2. The model author trains a model on train and selects it on validation, with any framework.
3. pseval asks the model for a forecast on every scored test prefix, and writes the forecasts to
   a generations file.
4. pseval scores each forecast against the observed suffix with a set of metrics, and averages
   them over the scored prefixes.

## Pages

- [Tasks](tasks.md): the published tasks and what a task directory holds.
- [Protocol](protocol.md): how a log becomes train, validation, and test, which prefixes are
  scored, and what is fitted on train.
- [Models](models.md): what a model reads, what its `sample` method returns, and the baselines.
- [Scoring](scoring.md): how forecasts become a scores file and a summary, and when two results
  are comparable.
- [Metrics](metrics/index.md): what each metric measures and which ones rank models.
