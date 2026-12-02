import pathlib

import hydra
import omegaconf
import torch

import pseval
from baselines.pipelines import helpers as pipeline_helpers
from baselines.runtime import adapter as adapter_lib
from baselines.runtime import checkpoint as checkpoint_lib


def run(config: omegaconf.DictConfig) -> pathlib.Path:
    """Draw a trained model's suffixes for every test prefix through `pseval.generate`."""
    checkpoint = checkpoint_lib.load_checkpoint(pathlib.Path(config.train_dir) / 'best.pt')
    trained = checkpoint['config']
    benchmark = pseval.load_benchmark(trained['data']['name'], root=config.benchmark_root)
    model, codec = checkpoint_lib.restore_model(checkpoint, benchmark)
    device = torch.device(config.device)
    label = trained['model']['label']
    print(
        f'Generating {config.num_samples} suffixes per test prefix with {label} '
        f'(step {checkpoint["step"]}, {checkpoint["selection_score"]:.4f})',
        flush=True,
    )
    path = pseval.generate(
        adapter_lib.TorchSuffixModel(
            model.to(device), codec, device=device, max_rows=config.max_rows
        ),
        benchmark,
        pipeline_helpers.output_path('generations.parquet'),
        label=label,
        num_samples=config.num_samples,
        seed=config.seed,
        batch_size=config.batch_size,
    )
    print(f'Wrote {path}')
    return path


@hydra.main(version_base='1.3', config_path='../config', config_name='generate')
def main(config: omegaconf.DictConfig) -> None:
    run(config)


if __name__ == '__main__':
    main()
