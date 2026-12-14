"""Run a module with the project's virtualenv interpreter, whichever Python started us.

Git hooks run with whatever ``python`` is first on PATH (often not the project's
.venv when committing from an IDE). ``python tools/venv_exec.py -m mypy`` re-runs
the command with ``.venv``'s interpreter if there is one, else the current one.
Standard library only.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def project_python(root: Path = ROOT) -> str:
    for candidate in (
        root / ".venv" / "Scripts" / "python.exe",  # Windows
        root / ".venv" / "bin" / "python",  # POSIX
    ):
        if candidate.is_file():
            return str(candidate)
    return os.environ.get("VIRTUAL_ENV_PYTHON") or sys.executable


def main(argv: list[str]) -> int:
    return subprocess.call([project_python(), *argv], cwd=ROOT)  # noqa: S603 - forwards argv


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
