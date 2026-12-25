# Configure runs

This page covers the probabilistic setting. The point functions take only the options that apply
to one suffix per prefix: `max_prefixes`, `seed`, and `batch_size` for `point.validate`, and
`batch_size` for `point.generate`, with the same meaning and defaults.

`probabilistic.validate`, `probabilistic.generate`, and `probabilistic.score` take a few keyword
options, which trade run time, memory, and the noise of the reported numbers.

| Option | Taken by | Default |
| --- | --- | --- |
| `max_prefixes` | `validate` | `None`, every validation prefix |
| `seed` | `validate` | 0 |
| `num_samples` | `validate`, `generate` | 32 for `validate`, 100 for `generate` |
| `batch_size` | `validate`, `generate` | 256 |
| `score_batch_size` | `validate`, `score` | 256 |
| `workers` | `score` | One per CPU, at most 8 |
| `device` | `validate`, `score` | `'cuda'` |

## Validation prefixes

`max_prefixes` caps how many validation prefixes `validate` scores. When the split holds more,
`validate` draws that many uniformly without replacement, seeded by `seed`, so every call with the
same `max_prefixes` and `seed` scores the same prefixes and candidate models stay comparable. The
seed picks the prefixes only: the samples depend on the model's own randomness. A subset makes
each validation faster and its numbers noisier; pass `None` to score every prefix.

## Number of samples

`num_samples` is how many suffixes the model samples per prefix, at least 1. Every proper score is
estimated without bias for any number of samples, so more samples make an estimate less noisy but do
not shift it (see [Fair estimates from
samples](../concepts/metrics/index.md#fair-estimates-from-samples)). A single sample is scored as a
point forecast, which compares only with other single samples (see [Point
forecasts](../concepts/metrics/index.md#point-forecasts)).

## Batch size

`batch_size` is how many prefixes suffixeval passes to one `sample` call. Raise it to keep a GPU
model busy, and lower it if one batch of samples does not fit in the model's memory.

## Score batch size

`score_batch_size` is how many forecasts suffixeval scores in one signature kernel solve. It is
independent of `batch_size`: a generations file sampled in any batch size is scored in batches of
`score_batch_size`. Larger batches solve more kernels at once, and lower it if scoring runs out of
memory on its device.

## Workers

`score` scores batches of forecasts in parallel, one process per worker. On a CUDA device, each
worker opens its own CUDA context and gets an equal share of the GPU's memory, so one batch of
`score_batch_size` forecasts must fit in that share. If scoring runs out of GPU memory, lower
`score_batch_size` or `workers`.

## Device

`device` is where the signature kernels are solved, a `torch.device` or its name. It defaults to
`'cuda'`; pass `device='cpu'` on a machine without a CUDA GPU, which works the same way, only
slower (see [Installation](../installation.md#gpu)). It does not affect where your model runs,
which is up to the model.
