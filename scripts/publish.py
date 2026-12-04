import argparse
import pathlib

import pseval
from pseval import preprocessing
from pseval import provenance as provenance_lib
from pseval.benchmark import hub


def main() -> None:
    """Build a published benchmark from its recipe file and original log, score its reference,
    and publish both."""
    parser = argparse.ArgumentParser(
        description=(
            'Build a published benchmark from its recipe file and original log, score its '
            'reference, upload both to the Hugging Face Hub, and pin them in '
            'src/pseval/benchmark/published.json.'
        ),
    )
    parser.add_argument(
        '--recipe',
        type=pathlib.Path,
        required=True,
        help='The recipe file, as pseval.Recipe.save writes it.',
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
        '--reference',
        type=pathlib.Path,
        required=True,
        help='The reference scores file to write.',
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
        # TODO: i feel like the error is quite unhelpful. It should say that before publishing
        # a benchmark, the recipe must be added to pseval.benchmark.published.Published!
        parser.error(f'{recipe.name!r} is not a published benchmark, one of {names}')
    name = pseval.Published(recipe.name)

    benchmark = preprocessing.build(
        recipe=recipe,
        log_path=arguments.log,
        directory=arguments.directory,
    )
    reference = pseval.score_reference(
        benchmark=benchmark,
        path=arguments.reference,
        workers=arguments.workers,
        device=arguments.device,
    )
    pin = hub.Pin(benchmark=benchmark.digest, reference=provenance_lib.digest(reference))
    revision = hub.upload(name=name, directory=benchmark.directory, reference=reference)
    hub.pin(name=name, revision=revision, pin=pin)
    # Download the pinned commit and check the files there have the digests just pinned.
    pseval.Benchmark.from_hub(name)
    pseval.published_reference(name)
    print(f'Published {name} at Hub commit {revision}: digest {benchmark.digest}')


if __name__ == '__main__':
    main()
