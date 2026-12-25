"""Small shared helpers used by the cleaning, analysis and dashboard code."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def as_list(value: Any) -> list[str]:
    """Return a clean list of strings from lists, tuples, numpy arrays or scalars.

    Parquet round-trips of object columns often return ``numpy.ndarray`` rather
    than Python lists.  Using ``isinstance(value, list)`` therefore silently
    fails in a notebook; this helper makes the code independent of the container
    type.
    """
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if hasattr(value, "tolist") and not isinstance(value, (list, tuple)):
        value = value.tolist()
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    try:
        return [str(item).strip() for item in value if str(item).strip()]
    except TypeError:
        text = str(value).strip()
        return [text] if text else []


def project_root(start: Path | None = None) -> Path:
    """Find the repository root from a notebook or script location."""
    candidate = (start or Path.cwd()).resolve()
    for folder in [candidate, *candidate.parents]:
        if (folder / "src" / "extract_arxiv.py").exists():
            return folder
    raise FileNotFoundError(
        "Could not find the project root. Run the code from inside the project "
        "folder (the folder that contains src/, raw/, data/, notebooks/)."
    )
