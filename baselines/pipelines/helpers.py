import pathlib

from hydra.core import hydra_config


def output_path(name: str) -> pathlib.Path:
    """Return a path inside the active Hydra invocation directory."""
    return pathlib.Path(hydra_config.HydraConfig.get().runtime.output_dir) / name
