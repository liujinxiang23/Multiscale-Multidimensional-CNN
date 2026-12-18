"""Core experiment modules for hyperspectral classification revision."""

import os
import sys

__version__ = "1.0.0"


def ensure_conda_dll_path():
    # type: () -> None
    """Prepend Conda environment DLL directories to PATH before importing native extensions."""
    prefix = sys.prefix
    candidates = [
        prefix,
        os.path.join(prefix, "Library", "mingw-w64", "bin"),
        os.path.join(prefix, "Library", "usr", "bin"),
        os.path.join(prefix, "Library", "bin"),
        os.path.join(prefix, "Scripts"),
    ]
    current_path = os.environ.get("PATH", "")
    existing_parts = [p for p in current_path.split(os.pathsep) if p]
    existing_norm = {os.path.normcase(os.path.normpath(p)) for p in existing_parts}

    to_prepend = []
    for d in candidates:
        if os.path.isdir(d):
            norm_d = os.path.normcase(os.path.normpath(d))
            if norm_d not in existing_norm:
                to_prepend.append(d)
                existing_norm.add(norm_d)

    if to_prepend:
        os.environ["PATH"] = os.pathsep.join(to_prepend + existing_parts)


ensure_conda_dll_path()
