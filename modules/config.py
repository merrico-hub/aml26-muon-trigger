"""
modules/config.py

Loads the project configuration from a YAML file.

Usage
-----
    from modules.config import load_config

    cfg = load_config()                        # loads config.yaml from cwd
    cfg = load_config("path/to/config.yaml")  # explicit path

The returned dict always contains a 'root_dir' key set to the resolved
current working directory (Path('.').resolve()), so notebooks can locate
code files without any manual path configuration.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict


def load_config(path: str = "config.yaml") -> Dict[str, Any]:
    """
    Load configuration from a YAML file.

    Parameters
    ----------
    path : str
        Path to the YAML config file.  Defaults to 'config.yaml' in the
        current working directory (i.e. the repo root when running from there).

    Returns
    -------
    dict
        Configuration dictionary.  Always includes:
            root_dir      : absolute path of the current working directory
            ds_name       : dataset name string
            raw_data_dir  : absolute path to raw ROOT files
            proc_data_dir : absolute path to processed numpy arrays
            results_dir   : absolute path to training experiment outputs

    Raises
    ------
    FileNotFoundError
        If the config file does not exist.  Copy config.example.yaml to
        config.yaml and fill in your local paths.
    """
    try:
        import yaml
    except ImportError as e:
        raise ImportError(
            "PyYAML is required to load the config file.  "
            "Install it with: pip install pyyaml"
        ) from e

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Config file not found: '{path}'.\n"
            "Copy config.example.yaml to config.yaml and fill in your paths."
        )

    with open(path) as f:
        cfg = yaml.safe_load(f)

    # always inject root_dir — never ask the user to configure this
    cfg["root_dir"] = str(Path(".").resolve())

    return cfg