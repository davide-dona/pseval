import pathlib
import shutil
import tempfile

# The Hugging Face dataset repository holding one folder per published benchmark.
_REPOSITORY = '446f6e6e79/pseval'

# Inside a published benchmark's folder: the benchmark directory, and beside it the scores of the
# unconditional reference, which are scored on the benchmark and so are not part of it.
_BENCHMARK_FOLDER = 'benchmark'
_REFERENCE_FILE = 'reference_scores.parquet'


def download_benchmark(name: str) -> pathlib.Path:
    """Download a published benchmark directory into the Hugging Face cache, unless it is cached.

    Args:
        name: The benchmark's name, such as `'sepsis'`.

    Returns:
        pathlib.Path: The benchmark directory inside the cache.

    Raises:
        ValueError: If the Hub holds no benchmark named `name`.
    """
    return _download(name, f'{_BENCHMARK_FOLDER}/**') / _BENCHMARK_FOLDER


def download_reference(name: str) -> pathlib.Path:
    """Download a published benchmark's reference scores into the Hugging Face cache, unless
    they are cached.

    Args:
        name: The benchmark's name, such as `'sepsis'`.

    Returns:
        pathlib.Path: The reference scores file inside the cache.

    Raises:
        ValueError: If the Hub holds no benchmark named `name`.
    """
    return _download(name, _REFERENCE_FILE) / _REFERENCE_FILE


def _download(name: str, pattern: str) -> pathlib.Path:
    """Download the files matching `pattern` inside `name`'s folder, returning the folder."""
    import huggingface_hub

    snapshot = huggingface_hub.snapshot_download(
        repo_id=_REPOSITORY,
        repo_type='dataset',
        allow_patterns=f'{name}/{pattern}',
    )
    folder = pathlib.Path(snapshot) / name
    if not folder.is_dir():
        raise ValueError(f'{name!r} is not a benchmark published on the Hugging Face Hub')
    return folder


def upload(name: str, directory: pathlib.Path, reference: pathlib.Path) -> None:
    """Replace a published benchmark's folder on the Hub with a benchmark directory and its
    reference scores, in one commit.

    The other benchmarks' folders are left as they are.

    Args:
        name: The benchmark whose folder is replaced.
        directory: The benchmark directory, every file it holds.
        reference: The benchmark's reference scores file.
    """
    import huggingface_hub

    with tempfile.TemporaryDirectory() as temporary:
        folder = pathlib.Path(temporary)
        shutil.copytree(directory, folder / _BENCHMARK_FOLDER)
        shutil.copyfile(reference, folder / _REFERENCE_FILE)
        huggingface_hub.HfApi().upload_folder(
            repo_id=_REPOSITORY,
            repo_type='dataset',
            folder_path=folder,
            path_in_repo=name,
            commit_message=f'Publish {name}',
            delete_patterns='*',
        )
