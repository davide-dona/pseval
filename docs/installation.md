# Installation

suffixeval needs Python 3.13 or later. Install it from its repository:

```bash
pip install git+https://github.com/davide-dona/suffixeval@v1.0.0
# or: uv add git+https://github.com/davide-dona/suffixeval@v1.0.0
```

suffixeval has no optional extras: the one install covers generation, scoring, and building tasks.

## GPU

Scoring solves a signature kernel for every scored prefix (see [Signature
kernel](concepts/metrics/probabilistic/signature-kernel.md)), and it does so on a CUDA device by
default. On Linux, suffixeval installs the CUDA build of the kernel library, `pysiglib[cuda]`, so a
machine with an NVIDIA GPU needs nothing more. On macOS and on a machine without a GPU, pass
`device='cpu'` to `probabilistic.validate` and `probabilistic.score`, which works the same way, only
slower (see [Configure runs](usage/configure-runs.md#device)).

## Tasks

The published tasks need no separate download. `suffixeval.Task.from_hub(name)` downloads a task
from the Hugging Face Hub into the Hugging Face cache the first time it is opened, and reads the
cached copy afterward (see [Tasks](concepts/tasks.md#published-tasks)).

To evaluate on your own event log, you supply it as a CSV file and build a task from it (see
[Build a custom task](usage/build-a-custom-task.md)).
