import argparse
import pathlib
import shutil

import suffixeval
from suffixeval._task import hub


def main() -> None:
    """Build a published task from its recipe file and original log, and publish it."""
    parser = argparse.ArgumentParser(
        description=(
            'Build a published task from its recipe file and original log, and upload it '
            'to the Hugging Face Hub.'
        ),
    )
    parser.add_argument(
        '--recipe',
        type=pathlib.Path,
        required=True,
        help='The recipe file, as suffixeval.Recipe.save writes it.',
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
        help='The task directory to create, which must not exist.',
    )
    parser.add_argument(
        '--license',
        type=pathlib.Path,
        required=True,
        help="The license notice of the original log, published as the task's LICENSE.md.",
    )
    arguments = parser.parse_args()

    recipe = suffixeval.Recipe.load(arguments.recipe)
    name = recipe.name

    task = suffixeval.Task.build(
        recipe=recipe,
        log_path=arguments.log,
        directory=arguments.directory,
    )
    # `Task.from_hub` downloads this folder alone, so the notice must travel inside it.
    shutil.copyfile(src=arguments.license, dst=arguments.directory / 'LICENSE.md')
    hub.upload(name=name, directory=arguments.directory)
    print(f'Published {name}: digest {task.digest}')


if __name__ == '__main__':
    main()
