import pathlib

import hydra
import matplotlib.pyplot as plt
import omegaconf
from matplotlib import figure as mpl_figure

import pseval
from baselines.pipelines import helpers as pipeline_helpers
from baselines.report import figures, significance, tables
from baselines.report import style as style_lib

# The truth quantile columns drawn as PIT histograms.
PIT_KEYS = ('suffix_length_truth_quantile', 'remaining_time_truth_quantile')


def _read(paths: list[pathlib.Path]) -> dict[str, dict[str, pseval.Scores]]:
    """Read every scores file, by dataset and model label in display order.

    Raises:
        ValueError: If a dataset or label has no display label, or a dataset repeats a label.
    """
    runs: dict[str, dict[str, pseval.Scores]] = {}
    for path in paths:
        with pseval.ScoresReader(path) as reader:
            scores = reader.read()
        models = runs.setdefault(scores.record.dataset, {})
        if scores.record.label in models:
            raise ValueError(
                f'{scores.record.dataset} has two {scores.record.label} scores: {path}'
            )
        models[scores.record.label] = scores
    return style_lib.ordered(
        {
            dataset: style_lib.ordered(models, style_lib.MODELS, kind='model')
            for dataset, models in runs.items()
        },
        style_lib.DATASETS,
        kind='dataset',
    )


def _save(figure: mpl_figure.Figure, name: str) -> None:
    path = pipeline_helpers.output_path(f'figures/{name}.pdf')
    path.parent.mkdir(exist_ok=True)
    figure.savefig(path)
    plt.close(figure)


def _write(table: str, name: str) -> None:
    path = pipeline_helpers.output_path(f'tables/{name}.tex')
    path.parent.mkdir(exist_ok=True)
    path.write_text(table)


def run(config: omegaconf.DictConfig) -> None:
    """Draw the figures and write the tables comparing every scores file found."""
    paths = [
        found
        for given in map(pathlib.Path, config.scores)
        for found in (sorted(given.rglob('scores.parquet')) if given.is_dir() else [given])
    ]
    if not paths:
        raise ValueError(f'No scores files under {list(config.scores)}')
    scores = _read(paths)
    skills = {}
    for dataset, models in scores.items():
        benchmark = pseval.load_benchmark(dataset, root=config.benchmark_root)
        skills[dataset] = {
            label: pseval.skill(scored, benchmark) for label, scored in models.items()
        }
    means = {
        dataset: {label: scored.summary() for label, scored in models.items()}
        for dataset, models in scores.items()
    }
    style_lib.apply_style()
    _save(figures.skill_by_length(skills), 'skill-by-length')
    _save(figures.conformance_by_suffix_length(means), 'conformance-by-suffix-length')
    for key in PIT_KEYS:
        _save(figures.pit_histograms(scores, key), f'pit-{key.removesuffix("_truth_quantile")}')
    marked = {dataset: significance.emphasis(models) for dataset, models in scores.items()}
    _write(tables.skill_table(skills, marked), 'skill')
    _write(tables.conformance_table(means), 'conformance')
    figures_dir = pipeline_helpers.output_path('figures')
    tables_dir = pipeline_helpers.output_path('tables')
    print(f'Wrote {len(paths)} runs to {figures_dir} and {tables_dir}')


@hydra.main(version_base='1.3', config_path='../config', config_name='report')
def main(config: omegaconf.DictConfig) -> None:
    run(config)


if __name__ == '__main__':
    main()
