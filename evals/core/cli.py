"""Command-line options for the human blind comparison of two configs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from ffassistant.config import CONFIG_PATH, Config, load_config


def add_config_args(parser: argparse.ArgumentParser) -> None:
    """--config base plus -a / -b override files merged over it."""
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="base config")
    parser.add_argument("-a", type=Path, required=True, help="override file for config A")
    parser.add_argument("-b", type=Path, required=True, help="override file for config B")


def load_configs(args: argparse.Namespace) -> tuple[Config, Config]:
    """Configs A and B: the base config with each override merged over it."""
    return load_config(args.config, [args.a]), load_config(args.config, [args.b])


def override_data(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    """A's and B's override files as data, keyed by the paths given, for the run's meta."""
    return {str(path): yaml.safe_load(path.read_text(encoding="utf-8")) or {} for path in (args.a, args.b)}
