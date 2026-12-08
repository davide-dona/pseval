# Configure runs

`pseval.validate`, `pseval.generate`, and `pseval.score` take a few keyword options, which trade
run time, memory, and the noise of the reported numbers.

| Option | Taken by | Default |
| --- | --- | --- |
| `num_samples` | `validate`, `generate` | 32 for `validate`, 100 for `generate` |
| `batch_size` | `validate`, `generate` | 256 |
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

## Workers

`score` scores the blocks of a generations file in parallel, one process per worker. On a CUDA
device, each worker opens its own CUDA context and gets an equal share of the GPU's memory, so
lower `workers` if scoring runs out of GPU memory.

## Device

`device` is where the signature kernels are solved, a `torch.device` or its name. It defaults to
`'cuda'`; pass `device='cpu'` on a machine without a CUDA GPU, which works the same way, only
slower (see [Installation](../installation.md#gpu)). It does not affect where your model runs,
which is up to the model.
