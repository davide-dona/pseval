import enum
import pathlib

from pseval import provenance as provenance_lib


class Published(enum.StrEnum):
    """The benchmarks published on the Hugging Face Hub, each valued by its name."""

    SEPSIS = 'sepsis'
    BPIC12 = 'bpic12'
    BPIC17 = 'bpic17'
    BPIC19 = 'bpic19'


# The Hub commit holding this release's benchmarks, written by the release step. `None` until the
# benchmarks of this release are uploaded.
_REVISION: str | None = None

# The digest of each published benchmark at `_REVISION`, written by the release step. Once
# `_REVISION` is set, it holds every member of `Published`.
_DIGESTS: dict[Published, provenance_lib.Digest] = {}


def download(name: Published) -> pathlib.Path:
    """Download a published benchmark into the Hugging Face cache, unless it is cached.

    Args:
        name: The benchmark, read at the Hub commit this release pins.

    Returns:
        pathlib.Path: The benchmark directory inside the cache.

    Raises:
        RuntimeError: If this pseval pins no Hub commit.
    """
    if _REVISION is None:
        raise RuntimeError('This pseval pins no published benchmarks on the Hugging Face Hub')
    import huggingface_hub

    snapshot = huggingface_hub.snapshot_download(
        repo_id='446f6e6e79/pseval',
        repo_type='dataset',
        revision=_REVISION,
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
    if name not in _DIGESTS:
        raise RuntimeError(f'This pseval pins no digest for the {str(name)!r} benchmark')
    return _DIGESTS[name]
