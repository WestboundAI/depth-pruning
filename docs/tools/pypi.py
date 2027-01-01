"""Prepare the release checkout's README for display on PyPI.

    python docs/tools/pypi.py

Run this script in the packaging workflow. It rewrites the README in place,
linking to the release tag on GitHub.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def full(readme: str, repository: str, tag: str) -> str:
    """Return the README with absolute links to the tagged release."""
    raw = repository.replace("https://github.com/", "https://raw.githubusercontent.com/")

    def address(match: re.Match) -> str:
        start, target = match.groups()
        if re.match(r"[a-z]+:", target):
            return match[0]
        if start.startswith(("!", "src")):
            return f"{start}{raw}/{tag}/{target}"
        return f"{start}{repository}/blob/{tag}/{'README.md' if target.startswith('#') else ''}{target}"

    return re.sub(r'(!\[[^\]]*\]\(|\]\(|\b(?:href|src)=")([^)"\s]+)', address, readme)


if __name__ == "__main__":
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    version, repository = (re.search(rf'^{key} = "(.+)"$', project, re.MULTILINE)[1] for key in ("version", "Repository"))
    if os.environ.get("GITHUB_REF_TYPE") == "tag" and os.environ["GITHUB_REF_NAME"] != f"v{version}":
        sys.exit(f"The tag is {os.environ['GITHUB_REF_NAME']}, but pyproject.toml has version {version}")
    page = ROOT / "README.md"
    page.write_text(full(page.read_text(encoding="utf-8"), repository, f"v{version}"), encoding="utf-8")
