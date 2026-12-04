import argparse
import pathlib

import pseval
from pseval import preprocessing
from pseval.benchmark import hub


def main() -> None:
    """Build a published benchmark from its recipe file and original log, and publish it."""
    parser = argparse.ArgumentParser(
        description=(
            'Build a published benchmark from its recipe file and original log, and upload it '
            'to the Hugging Face Hub.'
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
    arguments = parser.parse_args()

    recipe = pseval.Recipe.load(arguments.recipe)
    name = recipe.name

    benchmark = preprocessing.build(
        recipe=recipe,
        log_path=arguments.log,
        directory=arguments.directory,
    )
    hub.upload(name=name, directory=benchmark.directory)
    print(f'Published {name}: digest {benchmark.digest}')


if __name__ == '__main__':
    main()
