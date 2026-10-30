"""Windows-safe console helpers for research E2E logging.

PowerShell + Tee-Object often use cp1252/cp437 stdout. Unicode arrows and
dashes in diagnostic strings must not crash the auth loop after DENY/ACCEPT.
"""

from __future__ import annotations

import sys
from typing import TextIO


# Common research-log glyphs → ASCII (also covered by encode replace).
_ASCII_MAP = str.maketrans(
    {
        "\u2192": "->",  # →
        "\u2190": "<-",  # ←
        "\u2014": "-",  # —
        "\u2013": "-",  # –
        "\u2026": "...",  # …
        "\u2260": "!=",  # ≠
        "\u00a0": " ",  # nbsp
    }
)


def console_safe_text(text: str, *, encoding: str | None = None) -> str:
    """Return text encodable on the target console encoding."""
    enc = encoding or getattr(sys.stdout, "encoding", None) or "utf-8"
    mapped = str(text).translate(_ASCII_MAP)
    try:
        mapped.encode(enc)
        return mapped
    except LookupError:
        return mapped.encode("ascii", errors="replace").decode("ascii")
    except UnicodeEncodeError:
        return mapped.encode(enc, errors="replace").decode(enc, errors="replace")


def e2e_print(*args: object, file: TextIO | None = None, **kwargs: object) -> None:
    """print() wrapper that never raises UnicodeEncodeError on Windows consoles."""
    stream: TextIO = file if file is not None else sys.stdout  # type: ignore[assignment]
    enc = getattr(stream, "encoding", None) or "utf-8"
    safe_args = tuple(console_safe_text(str(a), encoding=enc) for a in args)
    print(*safe_args, file=stream, **kwargs)  # type: ignore[arg-type]
