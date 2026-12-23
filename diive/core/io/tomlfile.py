"""
TOMLFILE: READ TOML FILES THAT A PERSON WROTE
=============================================

Read a TOML file with an error message that shows the wrong line, and keep the
byte order mark of a file that is written again.

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import codecs
import re
import tomllib


class TomlError(ValueError):
    """The text is not valid TOML, or the file is not saved as UTF-8."""


def decode_toml(data: bytes, where: str) -> str:
    """The text of a TOML file, without a byte order mark. ``where`` names the
    file in the error message."""
    try:
        return data.decode('utf-8-sig')
    except UnicodeDecodeError as err:
        if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
            line = ''
        else:
            line = f" Line {data[:err.start].count(b'\n') + 1} has a wrong character."
        raise TomlError(f"{where}: the file is not saved as UTF-8.{line} Save it again in a text "
                        f"editor with the encoding UTF-8.") from None


def encode_toml(text: str, old: bytes = b'') -> bytes:
    """``text`` as UTF-8, with a byte order mark if the old file has one."""
    return (codecs.BOM_UTF8 if old.startswith(codecs.BOM_UTF8) else b'') + text.encode('utf-8')


def parse_toml(text: str, where: str) -> dict:
    """The tables of a TOML text.

    Args:
        text: The text. A byte order mark at the start is ignored.
        where: Name of the file for the error message.

    Raises:
        TomlError: The text is not valid TOML. The message names the file,
            shows the line and gives a hint for frequent mistakes.
    """
    text = text.removeprefix('\ufeff')
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as err:
        lines = text.split('\n')
        reason, _, place = str(err).partition(' (at ')
        found = re.match(r'line (\d+), column (\d+)', place)
        number = int(found.group(1)) if found else len(text.rstrip().split('\n'))
        column = int(found.group(2)) if found else None
        line = lines[number - 1].rstrip()
        hint = _hint(line, column, reason)
        raise TomlError(f"{where}: line {number} is not valid TOML: {reason}.\n"
                        f"    {number} | {line}" + (f"\n{hint}" if hint else '')) from None


def _hint(line: str, column: int | None, reason: str) -> str:
    """How to correct a frequent mistake in ``line``, ``''`` if it is not known."""
    if re.match(r'\s*\[\s*decision\s*\]', line):
        return "Write [[decision]] with two brackets on each side."
    code = re.sub(r"'[^']*'", "''", line)  # text in single quotes takes a backslash
    if '\\' in code:
        return ("A backslash has a special meaning in text in quotes. Write a path with /, for "
                "example \"C:/data/*.csv\", or put it in single quotes.")
    code = re.sub(r'"[^"]*"', '""', code)
    number = re.search(r'=\s*([-+]?\d+),(\d+)', code)
    if number:
        return f"Write a decimal number with a point: {number.group(1)}.{number.group(2)}"
    if code.split('#')[0].count('"') == 2 * code.count('""') + 1:
        return "A quote at the start or at the end of the text is missing."
    if re.search(r'[=\[,]\s*(True|TRUE|False|FALSE)\b', code):
        return "Write true and false in lower case."
    word = re.search(r'=\s*([^\s"\'\[\]{},#=][^"\'\[\]{},#=]*?)\s*(#.*)?$', code)
    if word is None and column is not None and reason.startswith('Invalid value'):
        word = re.match(r'([A-Za-z][^\s"\'\[\]{},#=]*)', line[column - 1:])  # in a list or table
    if word is not None:
        return f"Text needs quotes: \"{word.group(1)}\""
    return ''
