#!/usr/bin/env python3
"""Sync version from pyproject.toml to CITATION.cff and the package."""

import re
import tomllib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    """Synchronize both version consumers from the project metadata."""
    with (PROJECT_ROOT / 'pyproject.toml').open('rb') as handle:
        version = str(tomllib.load(handle)['project']['version'])
    citation_path = PROJECT_ROOT / 'CITATION.cff'
    citation = citation_path.read_text(encoding='utf-8')
    citation_path.write_text(
        re.sub(r'^version:.*$', f'version: {version}', citation, flags=re.MULTILINE),
        encoding='utf-8',
    )
    (PROJECT_ROOT / 'jax_spin' / '_version.py').write_text(
        f'"""Package version synchronized from pyproject.toml."""\n\n'
        f'__version__ = {version!r}\n',
        encoding='utf-8',
    )
    print(f'Synchronized the package and citation to {version}')


if __name__ == '__main__':
    main()
