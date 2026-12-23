"""
NAMES: SUGGESTIONS FOR UNKNOWN NAMES
====================================

Text for an error message about a name that is not known.

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

from difflib import get_close_matches
from typing import Iterable

#: Up to this number, all valid names are listed when no name is close.
_MAX_LISTED = 12


def _close(name: str, valid: dict[str, str]) -> list[str]:
    """Up to three names of ``valid`` (``{lower case name: name}``) that are close
    to ``name``: first the names that only add a part, for example ``TA_1_1_1``
    for ``TA``."""
    name = name.lower()
    if name in valid:
        return [valid[name]]
    longer = [n for n in valid if n.startswith(f'{name}_')]
    close = longer + [n for n in (get_close_matches(name, valid, n=1, cutoff=0.9)
                                  or get_close_matches(name, valid, n=3, cutoff=0.7))
                      if n not in longer]
    return [valid[n] for n in close[:3]]


def did_you_mean(names, valid: Iterable, where: str = '') -> str:
    """Suggest valid names for unknown names, to add to an error message.

    Args:
        names: The unknown name, or a list of them.
        valid: The valid names.
        where: Text that tells where to find the valid names. Used if no name
            is close and there are too many valid names to list them.

    Returns:
        One or more sentences, for example ``"Did you mean 'mds_mode'?"``.
    """
    names = [names] if isinstance(names, str) else [str(n) for n in names]
    lower = {str(v).lower(): str(v) for v in valid}
    out, unknown = [], False
    for name in names:
        close = _close(name, lower)
        if not close:
            unknown = True
            continue
        text = ' or '.join(repr(c) for c in close)
        out.append(f"Did you mean {text}?" if len(names) == 1
                   else f"For {name!r}, did you mean {text}?")
    if unknown:
        out.append(f"Valid: {', '.join(lower.values())}." if len(lower) <= _MAX_LISTED else where)
    return ' '.join(t for t in out if t)
