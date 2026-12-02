import dataclasses
import math
import time
from collections.abc import Callable, Iterator

import omegaconf
import torch
from torch import optim

from baselines.data import dataset
from baselines.models import autoregressive
from baselines.runtime import adapter as adapter_lib
from baselines.training import loss as loss_lib

# The validation metric that selects the checkpoint, lower is better, and its family.
SELECTION_FAMILY, SELECTION_METRIC = 'joint', 'signature_kernel_score'


@dataclasses.dataclass(frozen=True, slots=True)
class TrainingResult:
    """Selected checkpoint step, score, and training stop reason."""

    best_step: int
    selection_score: float
    step: int
    reason: str


@dataclasses.dataclass(frozen=True, slots=True)
class StepRecord:
    """An optimizer step: its learning rate and the loss of its batch, averaged over traces."""

    step: int
    learning_rate: float
    train: loss_lib.Loss


@dataclasses.dataclass(frozen=True, slots=True)
class ValidationRecord:
    """A validation check after an optimizer step.

    Attributes:
        step: The optimizer step the check follows.
        train: The training loss averaged over the traces since the previous check.
        validation: The teacher-forced loss on the fixed validation pairs.
        scores: The `pseval.validate` metrics by family.
        scoring_seconds: The time `pseval.validate` took.
        selected: Whether this check set a new minimum of the selection metric.
    """

    step: int
    train: loss_lib.Loss
    validation: loss_lib.Loss
    scores: dict[str, dict[str, float]]
    scoring_seconds: float
    selected: bool

    @property
    def selection_score(self) -> float:
        """The validation `SELECTION_METRIC` of this check."""
        return self.scores[SELECTION_FAMILY][SELECTION_METRIC]


def _lr_factor(step: int, *, warmup_steps: int, max_steps: int, min_lr_factor: float) -> float:
    """Return the linear warmup and cosine-decay learning-rate multiplier of a step."""
    if warmup_steps and step < warmup_steps:
        return step / warmup_steps
    decay_steps = max(max_steps - warmup_steps, 1)
    decay_progress = min(max((step - warmup_steps) / decay_steps, 0.0), 1.0)
    return min_lr_factor + (1 - min_lr_factor) * 0.5 * (1 + math.cos(math.pi * decay_progress))


@torch.no_grad()
def validate_loss(
    model: autoregressive.AutoregressiveSuffixModel,
    pairs: dataset.PrefixSuffixDataset,
    *,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> loss_lib.Loss:
    """Average the teacher-forced loss over validation pairs, with draws seeded by `seed`."""
    with adapter_lib.seeded(seed=seed, device=device):
        model.eval()
        totals = loss_lib.Loss()
        for batch in pairs.batches(batch_size=batch_size):
            batch = batch.to(device)
            _, metrics = model.compute_loss(model(batch), batch)
            totals += metrics
        return totals / len(pairs)


def _epochs(
    pairs: dataset.PrefixSuffixDataset, *, batch_size: int, generator: torch.Generator
) -> Iterator[dataset.PrefixSuffixBatch]:
    """Training batches without end, every pair once per epoch, reshuffled every epoch."""
    while True:
        yield from pairs.batches(batch_size=batch_size, generator=generator)


def train(
    *,
    model: autoregressive.AutoregressiveSuffixModel,
    train_pairs: dataset.PrefixSuffixDataset,
    validation_pairs: dataset.PrefixSuffixDataset,
    generator: torch.Generator,
    score: Callable[[], dict[str, dict[str, float]]],
    config: omegaconf.DictConfig,
    on_step: Callable[[StepRecord], None],
    on_validation: Callable[[ValidationRecord], None],
) -> TrainingResult:
    """Optimize the model and select it by its validation `SELECTION_METRIC`.

    Args:
        model: The model, already on `config.device`.
        train_pairs: The training pairs, reshuffled every epoch.
        validation_pairs: The fixed validation pairs the loss is reported on.
        generator: The source of the training shuffles.
        score: Scores the current weights on the fixed validation prefixes, through
            `pseval.validate`.
        config: The run configuration: `optimizer`, `training`, `early_stopping`, `dataloader`,
            `device`, and `seed`.
        on_step: Called after every optimizer step.
        on_validation: Called after every validation check, before the next optimizer step, so
            the model still holds the weights the check scored.

    Returns:
        The selected step, score, and stop summary.

    Raises:
        ValueError: If the selection metric is not finite.
    """
    device = torch.device(config.device)
    settings, stopping = config.training, config.early_stopping
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.optimizer.lr,
        betas=tuple(config.optimizer.betas),
        weight_decay=config.optimizer.weight_decay,
    )
    step = 0
    best_step = 0
    best_score = math.inf
    checks_without_improvement = 0
    interval_totals, seen = loss_lib.Loss(), 0
    batch_size = config.dataloader.batch_size
    train_batches = _epochs(train_pairs, batch_size=batch_size, generator=generator)
    while step < settings.max_steps:
        batch = next(train_batches).to(device)
        step += 1

        model.train()
        loss, metrics = model.compute_loss(model(batch), batch)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), settings.grad_clip_norm)
        learning_rate = config.optimizer.lr * _lr_factor(
            step,
            warmup_steps=config.optimizer.warmup_steps,
            max_steps=settings.max_steps,
            min_lr_factor=config.optimizer.min_lr_factor,
        )
        for group in optimizer.param_groups:
            group['lr'] = learning_rate
        optimizer.step()

        rows = batch.suffix.activities.size(dim=0)
        interval_totals += metrics
        seen += rows
        on_step(StepRecord(step=step, learning_rate=learning_rate, train=metrics / rows))
        if step % settings.val_every_n_steps != 0 and step != settings.max_steps:
            continue

        val_metrics = validate_loss(
            model, validation_pairs, batch_size=batch_size, device=device, seed=config.seed
        )
        started = time.perf_counter()
        scores = score()
        scoring_seconds = time.perf_counter() - started
        selection = scores[SELECTION_FAMILY][SELECTION_METRIC]
        selected = math.isfinite(selection) and selection < best_score
        on_validation(
            ValidationRecord(
                step=step,
                train=interval_totals / seen,
                validation=val_metrics,
                scores=scores,
                scoring_seconds=scoring_seconds,
                selected=selected,
            )
        )
        interval_totals, seen = loss_lib.Loss(), 0
        if not math.isfinite(selection):
            raise ValueError(f'Nonfinite validation {SELECTION_METRIC}: {selection}')
        if best_score == math.inf or best_score - selection > abs(best_score) * (
            stopping.min_delta_perc
        ):
            checks_without_improvement = 0
        else:
            checks_without_improvement += 1
        if selected:
            best_score, best_step = selection, step
        if checks_without_improvement >= stopping.patience_validations:
            return TrainingResult(
                best_step=best_step,
                selection_score=best_score,
                step=step,
                reason=f'no validation improvement for {stopping.patience_validations} checks',
            )
    return TrainingResult(
        best_step=best_step, selection_score=best_score, step=step, reason='reached max_steps'
    )
