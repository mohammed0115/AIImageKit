"""Which optional package groups are installed right now, without importing them.

Whether a package is installed is asked of ``importlib.util.find_spec``, which locates a
package without executing it, so listing capabilities never loads an optional backend.
Answers are not cached: a package installed while a session runs is seen on the next call.
"""

from __future__ import annotations

import importlib.util

__all__ = ["EXTRA_PACKAGES", "extra_installed", "installed_extras"]

#: Optional group name -> import names of the packages it needs (all must be found). The
#: core install (numpy, OpenCV, Pillow) needs no group.
EXTRA_PACKAGES: dict[str, tuple[str, ...]] = {
    "parquet": ("pyarrow",),
}


def _found(package: str) -> bool:
    try:
        return importlib.util.find_spec(package) is not None
    except (ImportError, ValueError):
        return False


def extra_installed(extra: str | None) -> bool:
    """Whether every package of ``extra`` can be imported (``None`` is always true)."""
    if extra is None:
        return True
    packages = EXTRA_PACKAGES.get(extra)
    if packages is None:
        return False
    return all(_found(p) for p in packages)


def installed_extras() -> dict[str, bool]:
    """``{extra: installed}`` for every group in ``EXTRA_PACKAGES``."""
    return {extra: extra_installed(extra) for extra in sorted(EXTRA_PACKAGES)}
