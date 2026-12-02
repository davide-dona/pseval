import pathlib

import hydra
import omegaconf

import pseval
from baselines.models import retrieval
from baselines.pipelines import helpers as pipeline_helpers


def run(config: omegaconf.DictConfig) -> pathlib.Path:
    """Fit Retrieval on the train split and draw its suffixes for every test prefix.

    Retrieval has nothing to select, so it reads no validation data.
    """
    benchmark = pseval.load_benchmark(config.data.name, root=config.benchmark_root)
    model = retrieval.Retrieval(benchmark.train, vocabulary=benchmark.vocabulary)
    path = pseval.generate(
        model,
        benchmark,
        pipeline_helpers.output_path('generations.parquet'),
        label='retrieval',
        num_samples=config.num_samples,
        seed=config.seed,
        batch_size=config.batch_size,
    )
    print(f'Wrote {path}')
    return path


@hydra.main(version_base='1.3', config_path='../config', config_name='retrieval')
def main(config: omegaconf.DictConfig) -> None:
    run(config)


if __name__ == '__main__':
    main()
