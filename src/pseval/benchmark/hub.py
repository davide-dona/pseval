import dataclasses
import enum
import json
import pathlib
from typing import Self

from pseval import provenance as provenance_lib

# The Hugging Face dataset repository holding one folder per published benchmark.
_REPOSITORY = '446f6e6e79/pseval'

# The pins of this checkout, which `pin` writes and every other function reads.
_PINS = pathlib.Path(__file__).with_name('published.json')


class Published(enum.StrEnum):
    """The benchmarks published on the Hugging Face Hub, each valued by its name."""

    SEPSIS = 'sepsis'
    BPIC12 = 'bpic12'
    BPIC17 = 'bpic17'
    BPIC19 = 'bpic19'


@dataclasses.dataclass(frozen=True)
class _Pins:
    """The Hub commit this release reads its benchmarks at, and their digests there.

    Attributes:
        revision: The pinned Hub commit, None until a benchmark is first published.
        digests: The digest each benchmark has at `revision`, for the benchmarks published so far.
    """

    revision: str | None
    digests: dict[Published, provenance_lib.Digest]

    @classmethod
    def load(cls) -> Self:
        """Read the pins of this checkout.

        Returns:
            _Pins: The pinned commit and digests.
        """
        fields = json.loads(_PINS.read_text())
        return cls(
            revision=fields['revision'],
            digests={
                Published(name): provenance_lib.Digest(digest)
                for name, digest in fields['digests'].items()
            },
        )

    def save(self) -> None:
        """Write these pins over the pins of this checkout."""
        fields = {'revision': self.revision, 'digests': dict(self.digests)}
        _PINS.write_text(json.dumps(fields, indent=2, sort_keys=True) + '\n')


def download(name: Published) -> pathlib.Path:
    """Download a published benchmark into the Hugging Face cache, unless it is cached.

    Args:
        name: The benchmark, read at the Hub commit this release pins.

    Returns:
        pathlib.Path: The benchmark directory inside the cache.

    Raises:
        RuntimeError: If this pseval pins no Hub commit.
    """
    revision = _Pins.load().revision
    if revision is None:
        raise RuntimeError('This pseval pins no published benchmarks on the Hugging Face Hub')
    import huggingface_hub

    snapshot = huggingface_hub.snapshot_download(
        repo_id=_REPOSITORY,
        repo_type='dataset',
        revision=revision,
        allow_patterns=f'{name}/**',
    )
    return pathlib.Path(snapshot) / name


def expected_digest(name: Published) -> provenance_lib.Digest:
    """Return the digest the published benchmark has at the Hub commit this release pins.

    Args:
        name: The benchmark.

    Returns:
        provenance_lib.Digest: The digest its download must have.

    Raises:
        RuntimeError: If this pseval pins no digest for the benchmark.
    """
    digests = _Pins.load().digests
    if name not in digests:
        raise RuntimeError(f'This pseval pins no digest for the {str(name)!r} benchmark')
    return digests[name]


def upload(name: Published, directory: pathlib.Path) -> str:
    """Replace a published benchmark's folder on the Hub with a benchmark directory.

    The other benchmarks' folders are left as they are, so the new commit holds them unchanged.

    Args:
        name: The benchmark whose folder is replaced.
        directory: The benchmark directory uploaded as that folder, every file it holds.

    Returns:
        str: The Hub commit holding the upload.
    """
    import huggingface_hub

    commit = huggingface_hub.HfApi().upload_folder(
        repo_id=_REPOSITORY,
        repo_type='dataset',
        folder_path=directory,
        path_in_repo=str(name),
        commit_message=f'Publish {name}',
        delete_patterns='*',
    )
    return commit.oid


def pin(name: Published, revision: str, digest: provenance_lib.Digest) -> None:
    """Pin this checkout to a Hub commit, and a published benchmark to its digest there.

    The other benchmarks keep their digests, which hold at `revision` as long as it changed
    only `name`'s folder since the commit pinned before.

    Args:
        name: The benchmark just uploaded.
        revision: The Hub commit holding the upload, as `upload` returns it.
        digest: The benchmark's digest.
    """
    pins = _Pins.load()
    _Pins(revision=revision, digests=pins.digests | {name: digest}).save()
