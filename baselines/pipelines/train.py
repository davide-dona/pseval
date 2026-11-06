import hydra
import torch
import wandb
from omegaconf import DictConfig, OmegaConf

import pseval
from baselines.data.codec import Codec
from baselines.data.dataset import TraceDataset
from baselines.models.autoregressive import build_model
from baselines.pipelines.helpers import output_path
from baselines.runtime.adapter import TorchSuffixModel
from baselines.runtime.checkpoint import save_checkpoint
from baselines.training.train import (
    SELECTION_FAMILY,
    SELECTION_METRIC,
    StepRecord,
    TrainingResult,
    ValidationRecord,
    train,
)


def run(config: DictConfig) -> TrainingResult:
    """Train a baseline on a benchmark and keep the checkpoint its validation score selects."""
    benchmark = pseval.load_benchmark(config.data.name, root=config.benchmark_root)
    # Seeded before anything is built, so initialization, shuffling, and subsets reproduce.
    torch.manual_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    device = torch.device(config.device)

    codec = Codec.fit(benchmark, config.data)
    model = build_model(config.model, codec).to(device)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    print(f'{config.model.label} on {config.data.name}: {parameters:,} parameters', flush=True)

    train_pairs = TraceDataset(benchmark.train, codec)
    validation_pairs = TraceDataset(benchmark.validation, codec).subset(
        size=config.training.validation_pairs, generator=generator
    )
    adapter = TorchSuffixModel(model, codec, device=device, max_rows=config.inference.max_rows)
    print(
        f'Training on {len(train_pairs):,} pairs, reporting the loss on '
        f'{len(validation_pairs):,} validation pairs and scoring at most '
        f'{config.training.validation_prefixes:,} validation prefixes',
        flush=True,
    )

    experiment_config = OmegaConf.to_container(config, resolve=True)
    checkpoint = output_path('best.pt')

    step_width = len(str(config.training.max_steps))

    def on_step(record: StepRecord) -> None:
        wandb.log(
            {'train/lr': record.learning_rate}
            | {f'train/{key}': value for key, value in record.train.as_metrics().items()},
            step=record.step,
        )

    def on_validation(record: ValidationRecord) -> None:
        wandb.log(
            {f'val/{key}': value for key, value in record.validation.as_metrics().items()}
            | {
                f'validation_{family}/{key}': value
                for family, metrics in record.scores.items()
                for key, value in metrics.items()
            },
            step=record.step,
        )
        print(
            f'Step {record.step:>{step_width}}/{config.training.max_steps}  '
            f'train {record.train.loss:.4f}  val {record.validation.loss:.4f}  '
            f'activity {record.scores["activity"]["activity_kernel_score"]:.4f}  '
            f'kernel {record.selection_score:.4f}  scoring {record.scoring_seconds:.1f}s',
            flush=True,
        )
        if record.selected:
            save_checkpoint(
                model,
                config=experiment_config,
                benchmark=benchmark.digest,
                step=record.step,
                selection_score=record.selection_score,
                path=checkpoint,
            )
            print(
                f'New best model (step {record.step}, score {record.selection_score:.4f}) '
                f'saved at {checkpoint}'
            )

    wandb.init(
        project=config.wandb.project,
        mode=config.wandb.mode,
        name=f'{config.data.name}/{config.model.label}/{config.run_id}',
        group=f'{config.data.name}/{config.model.label}',
        job_type='train',
        tags=[config.data.name, config.model.label],
        config=experiment_config,
    )
    wandb.define_metric(f'validation_{SELECTION_FAMILY}/{SELECTION_METRIC}', summary='min')
    try:
        result = train(
            model=model,
            train_pairs=train_pairs,
            validation_pairs=validation_pairs,
            generator=generator,
            score=lambda: pseval.validate(
                adapter,
                benchmark,
                max_prefixes=config.training.validation_prefixes,
                num_samples=config.inference.validation_samples,
                seed=config.seed,
            ),
            config=config,
            on_step=on_step,
            on_validation=on_validation,
        )
        wandb.summary['selection_score'] = result.selection_score
        wandb.summary['best_step'] = result.best_step
    finally:
        wandb.finish()
    print(
        f'Finished after {result.step} steps ({result.reason}); selected step '
        f'{result.best_step} with {SELECTION_METRIC} {result.selection_score:.4f}'
    )
    return result


@hydra.main(version_base='1.3', config_path='../config', config_name='train')
def main(config: DictConfig) -> None:
    run(config)


if __name__ == '__main__':
    main()
