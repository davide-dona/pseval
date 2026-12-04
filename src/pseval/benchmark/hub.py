import dataclasses
import enum
import json
import pathlib
import shutil
import tempfile
from typing import Self

from pseval import provenance as provenance_lib

# The Hugging Face dataset repository holding one folder per published benchmark.
_REPOSITORY = '446f6e6e79/pseval'

# Inside a published benchmark's folder: the benchmark directory, and beside it the scores of the
# unconditional reference, which are scored on the benchmark and so are not part of it.
_BENCHMARK_FOLDER = 'benchmark'
_REFERENCE_FILE = 'reference_scores.parquet'

# The pins of this checkout, which `pin` writes and every other function reads.
_PINS = pathlib.Path(__file__).with_name('published.json')


class Published(enum.StrEnum):
    """The benchmarks published on the Hugging Face Hub, each valued by its name."""

    SEPSIS = 'sepsis'
    BPIC12 = 'bpic12'
    BPIC17 = 'bpic17'
    BPIC19 = 'bpic19'


@dataclasses.dataclass(frozen=True)
class Pin:
    """What a published benchmark's folder holds at the pinned Hub commit.

    Attributes:
        benchmark: The benchmark's digest, as `Benchmark.digest` computes it.
        reference: The digest of its reference scores file, as `provenance.digest` computes it.
    """

    benchmark: provenance_lib.Digest
    reference: provenance_lib.Digest


@dataclasses.dataclass(frozen=True)
class _Pins:
    """The Hub commit this release reads its benchmarks at, and what each holds there.

    Attributes:
        revision: The pinned Hub commit, None until a benchmark is first published.
        pins: The pin of each benchmark at `revision`, for the benchmarks published so far.
    """

    revision: str | None
    pins: dict[Published, Pin]

    @classmethod
    def load(cls) -> Self:
        """Read the pins of this checkout.

        Returns:
            _Pins: The pinned commit and the pin of every published benchmark.
        """
        fields = json.loads(_PINS.read_text())
        return cls(
            revision=fields['revision'],
            pins={
                Published(name): Pin(
                    benchmark=provenance_lib.Digest(pin['benchmark']),
                    reference=provenance_lib.Digest(pin['reference']),
                )
                for name, pin in fields['benchmarks'].items()
            },
        )

    def save(self) -> None:
        """Write these pins over the pins of this checkout."""
        fields = {
            'revision': self.revision,
            'benchmarks': {name: dataclasses.asdict(pin) for name, pin in self.pins.items()},
        }
        _PINS.write_text(json.dumps(fields, indent=2, sort_keys=True) + '\n')


def published(name: Published | str) -> Published:
    """Return the published benchmark a name designates.

    Args:
        name: A member of `Published`, or its value such as `'sepsis'`.

    Returns:
        Published: The benchmark.

    Raises:
        ValueError: If `name` is not published.
    """
    try:
        return Published(name)
    except ValueError:
        names = [str(member) for member in Published]
        raise ValueError(f'{name!r} is not a published benchmark, one of {names}') from None


def pinned(name: Published) -> Pin:
    """Return what the published benchmark's folder holds at the Hub commit this release pins.

    Args:
        name: The benchmark.

    Returns:
        Pin: The digests its downloads must have.

    Raises:
        RuntimeError: If this pseval pins nothing for the benchmark.
    """
    pins = _Pins.load().pins
    if name not in pins:
        raise RuntimeError(f'This pseval pins nothing for the {str(name)!r} benchmark')
    return pins[name]


def download_benchmark(name: Published) -> pathlib.Path:
    """Download a published benchmark directory into the Hugging Face cache, unless it is cached.

    Args:
        name: The benchmark, read at the Hub commit this release pins.

    Returns:
        pathlib.Path: The benchmark directory inside the cache.

    Raises:
        RuntimeError: If this pseval pins no Hub commit.
    """
    folder = _download(f'{name}/{_BENCHMARK_FOLDER}/**')
    return folder / name / _BENCHMARK_FOLDER


def download_reference(name: Published) -> pathlib.Path:
    """Download a published benchmark's reference scores into the Hugging Face cache, unless
    they are cached.

    Args:
        name: The benchmark, read at the Hub commit this release pins.

    Returns:
        pathlib.Path: The reference scores file inside the cache.

    Raises:
        RuntimeError: If this pseval pins no Hub commit.
    """
    folder = _download(f'{name}/{_REFERENCE_FILE}')
    return folder / name / _REFERENCE_FILE


def _download(pattern: str) -> pathlib.Path:
    """Download the files matching `pattern` at the pinned Hub commit, returning the snapshot."""
    revision = _Pins.load().revision
    if revision is None:
        raise RuntimeError('This pseval pins no published benchmarks on the Hugging Face Hub')
    import huggingface_hub

    snapshot = huggingface_hub.snapshot_download(
        repo_id=_REPOSITORY,
        repo_type='dataset',
        revision=revision,
        allow_patterns=pattern,
    )
    return pathlib.Path(snapshot)


def upload(name: Published, directory: pathlib.Path, reference: pathlib.Path) -> str:
    """Replace a published benchmark's folder on the Hub with a benchmark directory and its
    reference scores, in one commit.

    The other benchmarks' folders are left as they are, so the new commit holds them unchanged.

    Args:
        name: The benchmark whose folder is replaced.
        directory: The benchmark directory, every file it holds.
        reference: The benchmark's reference scores file.

    Returns:
        str: The Hub commit holding the upload.
    """
    import huggingface_hub

    with tempfile.TemporaryDirectory() as temporary:
        folder = pathlib.Path(temporary)
        shutil.copytree(directory, folder / _BENCHMARK_FOLDER)
        shutil.copyfile(reference, folder / _REFERENCE_FILE)
        commit = huggingface_hub.HfApi().upload_folder(
            repo_id=_REPOSITORY,
            repo_type='dataset',
            folder_path=folder,
            path_in_repo=str(name),
            commit_message=f'Publish {name}',
            delete_patterns='*',
        )
    return commit.oid


def pin(name: Published, revision: str, pin: Pin) -> None:
    """Pin this checkout to a Hub commit, and a published benchmark to what it holds there.

    The other benchmarks keep their pins, which hold at `revision` as long as it changed only
    `name`'s folder since the commit pinned before.

    Args:
        name: The benchmark just uploaded.
        revision: The Hub commit holding the upload, as `upload` returns it.
        pin: The digests of the benchmark and its reference scores.
    """
    pins = _Pins.load()
    _Pins(revision=revision, pins=pins.pins | {name: pin}).save()
