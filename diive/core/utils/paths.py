"""
PATHS: PATHS IN FILES THAT USERS SHARE
======================================

A full path shows the user name and the folders of a computer. These functions
write paths without them, and read them back.

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterable


def _home_pattern() -> re.Pattern | None:
    """The home folder with any path separators, None if it is not known."""
    try:
        parts = re.split(r'[\\/]+', str(Path.home()).rstrip('\\/'))
    except RuntimeError:
        return None
    if len(parts) < 2:
        return None
    return re.compile(r'(?<![\w.])' + r'[\\/]+'.join(map(re.escape, parts)) + r'(?![\w-])',
                      re.IGNORECASE if os.name == 'nt' else 0)


def hide_home(text: str) -> str:
    """``text`` with ``~`` in place of the home folder, which has the user name."""
    pattern = _home_pattern()
    return text if pattern is None else pattern.sub('~', text)


def expand_home(text: str) -> str:
    """``text`` with the home folder in place of each ``~`` at the start of a
    path (``~/`` or ``~\\``). The reverse of :func:`hide_home`."""
    if '~' not in text:
        return text
    home = str(Path.home())
    return re.sub(r'(?<![^\s"\'=(])~(?=[\\/])', lambda m: home, text)


def stored_path(path, folder) -> str:
    """The text for ``path`` in a file in ``folder``: relative to ``folder`` if
    the path is next to it or below, else the full path with ``~`` for the home
    folder. :func:`read_stored_path` gives the path back."""
    path, folder = Path(path).resolve(), Path(folder).resolve()
    if path.is_relative_to(folder.parent):
        return Path(os.path.relpath(path, folder)).as_posix()
    return hide_home(path.as_posix())


def read_stored_path(text: str, folder) -> str:
    """The full path of a text from :func:`stored_path`. A full path stays as it is."""
    path = Path(expand_home(text))
    return str(path if path.is_absolute() else (Path(folder) / path).resolve())


def file_names(paths: Iterable) -> list[str]:
    """The name of each file, with as many of its folders as necessary to tell
    the files apart. Also for paths of another computer."""
    parts = [[p for p in re.split(r'[\\/]+', str(path)) if p] for path in paths]
    out = []
    for own in parts:
        others = [p for p in parts if p != own]
        n = next((n for n in range(1, len(own)) if all(p[-n:] != own[-n:] for p in others)),
                 len(own))
        out.append('/'.join(own[-n:]))
    return out


def names_in_folder(paths: Iterable, folder=None) -> list[str]:
    """Texts for ``paths`` without the folders of the computer: relative to
    ``folder`` for a file in it or below, else the file name (:func:`file_names`)."""
    paths = [str(p) for p in paths]
    out = file_names(paths)
    for i, path in enumerate(paths):
        if folder is not None and Path(path).is_relative_to(folder):
            out[i] = Path(path).relative_to(folder).as_posix()
        elif not re.match(r'[\\/]|\w:', path):
            out[i] = path  # relative already
    return out
