import pathlib

# The Hugging Face dataset repository holding one folder per published benchmark, the benchmark
# directory itself.
_REPOSITORY = '446f6e6e79/pseval'


def download_benchmark(name: str) -> pathlib.Path:
    """Download a published benchmark directory into the Hugging Face cache, unless it is cached.

    Args:
        name: The benchmark's name, such as `'sepsis'`.

    Returns:
        pathlib.Path: The benchmark directory inside the cache.

    Raises:
        ValueError: If the Hub holds no benchmark named `name`.
    """
    import huggingface_hub

    snapshot = huggingface_hub.snapshot_download(
        repo_id=_REPOSITORY,
        repo_type='dataset',
        allow_patterns=f'{name}/**',
    )
    directory = pathlib.Path(snapshot) / name
    if not directory.is_dir():
        raise ValueError(f'{name!r} is not a benchmark published on the Hugging Face Hub')
    return directory


def upload(name: str, directory: pathlib.Path) -> None:
    """Replace a published benchmark's folder on the Hub with a benchmark directory, in one commit.

    The other benchmarks' folders are left as they are.

    Args:
        name: The benchmark whose folder is replaced.
        directory: The benchmark directory, every file it holds.
    """
    import huggingface_hub

    huggingface_hub.HfApi().upload_folder(
        repo_id=_REPOSITORY,
        repo_type='dataset',
        folder_path=directory,
        path_in_repo=name,
        commit_message=f'Publish {name}',
        delete_patterns='*',
    )
