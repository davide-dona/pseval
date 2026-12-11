# Configure runs

`pseval.validate`, `pseval.generate`, and `pseval.score` take a few keyword options, which trade
run time, memory, and the noise of the reported numbers.

| Option | Taken by | Default |
| --- | --- | --- |
| `num_samples` | `validate`, `generate` | 32 for `validate`, 100 for `generate` |
| `batch_size` | `validate`, `generate` | 256 |
| `score_batch_size` | `validate`, `score` | 256 |
| `workers` | `score` | One per CPU, at most 8 |
| `device` | `validate`, `score` | `'cuda'` |

## Number of samples

`num_samples` is how many suffixes the model samples per prefix, at least 2. Every proper score is
estimated without bias for any number of samples, so more samples make an estimate less noisy but
do not shift it (see
[Fair estimates from samples](../concepts/metrics/index.md#fair-estimates-from-samples)).

## Batch size

`batch_size` is how many prefixes pseval passes to one `sample` call. Raise it to keep a GPU model
busy, and lower it if one batch of samples does not fit in the model's memory.

## Score batch size

`score_batch_size` is how many forecasts pseval scores in one signature kernel solve. It is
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
