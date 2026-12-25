import pathlib

import huggingface_hub

# The Hugging Face dataset repository holding the suffixeval benchmark: one folder per published
# task, the task directory itself.
_REPOSITORY = '446f6e6e79/suffixeval'


def download_task(name: str) -> pathlib.Path:
    """Download a published task directory into the Hugging Face cache, unless it is cached.

    Args:
        name: The task's name, such as `'sepsis'`.

    Returns:
        pathlib.Path: The task directory inside the cache.

    Raises:
        ValueError: If the Hub holds no task named `name`.
    """
    snapshot = huggingface_hub.snapshot_download(
        repo_id=_REPOSITORY,
        repo_type='dataset',
        allow_patterns=f'{name}/**',
    )
    directory = pathlib.Path(snapshot) / name
    if not directory.is_dir():
        raise ValueError(f'{name!r} is not a task published on the Hugging Face Hub')
    return directory


def upload(name: str, directory: pathlib.Path) -> None:
    """Replace a published task's folder on the Hub with a task directory, in one commit.

    The other tasks' folders are left as they are.

    Args:
        name: The task whose folder is replaced.
        directory: The task directory, every file it holds.
    """
    huggingface_hub.HfApi().upload_folder(
        repo_id=_REPOSITORY,
        repo_type='dataset',
        folder_path=directory,
        path_in_repo=name,
        commit_message=f'Publish {name}',
        delete_patterns='*',
    )
