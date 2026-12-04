import argparse
import pathlib

import pseval
from pseval import preprocessing
from pseval.benchmark import hub


def main() -> None:
    """Build a published benchmark from its recipe file and original log, and publish it."""
    parser = argparse.ArgumentParser(
        description=(
            'Build a published benchmark from its recipe file and original log, upload it to '
            'the Hugging Face Hub, and pin it in src/pseval/benchmark/published.json.'
        ),
    )
    parser.add_argument(
        '--recipe',
        type=pathlib.Path,
        required=True,
        help='The recipe file, as pseval.Recipe.save writes it, named after a published benchmark.',
    )
    parser.add_argument(
        '--log',
        type=pathlib.Path,
        required=True,
        help='The original log the recipe reads, a CSV file.',
    )
    parser.add_argument(
        '--directory',
        type=pathlib.Path,
        required=True,
        help='The benchmark directory to create, which must not exist.',
    )
    parser.add_argument(
        '--device',
        default='cuda',
        help='The device the reference scores are computed on.',
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=None,
        help='Scoring processes for the reference, as pseval.score defaults them when omitted.',
    )
    arguments = parser.parse_args()

    recipe = pseval.Recipe.load(arguments.recipe)
    if recipe.name not in list(pseval.Published):
        names = [str(member) for member in pseval.Published]
        parser.error(f'{recipe.name!r} is not a published benchmark, one of {names}')
    name = pseval.Published(recipe.name)

    benchmark = preprocessing.build(
        recipe=recipe,
        log_path=arguments.log,
        directory=arguments.directory,
        workers=arguments.workers,
        device=arguments.device,
    )
    revision = hub.upload(name=name, directory=benchmark.directory)
    hub.pin(name=name, revision=revision, digest=benchmark.digest)
    # Download the pinned commit and check the benchmark there has the digest just pinned.
    pseval.Benchmark.from_hub(name)
    print(f'Published {name} at Hub commit {revision}: digest {benchmark.digest}')


if __name__ == '__main__':
    main()
