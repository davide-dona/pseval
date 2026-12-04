import argparse
import pathlib

import pseval
from pseval import preprocessing
from pseval.benchmark import hub


def main() -> None:
    """Build a published benchmark from its recipe file and original log, score its reference,
    and publish both."""
    parser = argparse.ArgumentParser(
        description=(
            'Build a published benchmark from its recipe file and original log, score its '
            'reference, and upload both to the Hugging Face Hub.'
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
    name = recipe.name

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
    hub.upload(name=name, directory=benchmark.directory, reference=reference)
    print(f'Published {name}: digest {benchmark.digest}')


if __name__ == '__main__':
    main()
