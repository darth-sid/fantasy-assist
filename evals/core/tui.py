"""Minimal terminal prompts: show a titled block of text and map one keypress to an answer."""

from __future__ import annotations

import os
import sys
import termios
import tty
from collections.abc import Callable
from dataclasses import dataclass

_ARROWS = {b"\x1b[D": "left", b"\x1b[C": "right", b"\x1b[A": "up", b"\x1b[B": "down"}


@dataclass(frozen=True)
class Prompt:
    """Which keys answer a question and what each means, plus the help line shown under it."""

    keys: dict[str, str]  # key name (as read_key returns it) -> answer
    help: str


def read_key() -> str:
    """Reads one keypress: 'left' / 'right' / 'up' / 'down' for arrows, else the character."""
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        data = os.read(fd, 3)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
    return _ARROWS.get(data, data.decode(errors="ignore"))


def ask(title: str, body: str, prompt: Prompt, read_key: Callable[[], str] = read_key) -> str:
    """Prints the title, body, and help, then returns the answer for the first mapped key."""
    print()
    print(f"=== {title}")
    print(body)
    print()
    print(prompt.help)
    while (answer := prompt.keys.get(read_key())) is None:
        pass
    return answer
