"""CSV text escaping against formula injection (shared by the index and records exports).

Spreadsheet programs run a cell that starts with ``=``, ``+``, ``-`` or ``@`` (and, in some,
a tab or carriage return) as a formula. Text cells that start with one of these get a
leading apostrophe; a text cell that already starts with an apostrophe gets one more, so
``unescape_text`` gives back the exact value. Numeric columns are never escaped (a negative
number stays a number).
"""

from __future__ import annotations

#: First characters that make a text cell a formula in common spreadsheet programs.
FORMULA_PREFIXES: tuple[str, ...] = ("=", "+", "-", "@", "\t", "\r")
#: Marker put in front of an escaped text cell.
ESCAPE_MARK = "'"


def escape_text(value: str) -> str:
    """``value`` with a leading apostrophe if it starts like a formula or with ``'``."""
    return ESCAPE_MARK + value if value.startswith((*FORMULA_PREFIXES, ESCAPE_MARK)) else value


def unescape_text(value: str) -> str:
    """Inverse of ``escape_text``."""
    return value[1:] if value.startswith(ESCAPE_MARK) else value
