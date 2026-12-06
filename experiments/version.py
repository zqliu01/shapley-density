"""The version of the code that produced a result: the commit recorded in the file VERSION at the repository root
(written when the code is copied to another machine), or the current git commit, followed by "+uncommitted" when
tracked files differ from it."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def code_version() -> str:
    marker = ROOT / "VERSION"
    if marker.exists():
        return marker.read_text().strip()
    try:
        def git(*command: str) -> str:
            return subprocess.run(["git", "-C", str(ROOT), *command], capture_output=True, text=True, check=True).stdout

        changed = git("status", "--porcelain", "--untracked-files=no").strip()
        return git("rev-parse", "HEAD").strip() + ("+uncommitted" if changed else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
