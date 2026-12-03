"""Guard: the code base must stay runnable on Python 3.10 (no 3.11+-only features)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"

FORBIDDEN = {
    r"\bimport tomllib\b": "tomllib is 3.11+",
    r"\bfrom typing import [^\n]*\bSelf\b": "typing.Self is 3.11+",
    r"\bfrom typing import [^\n]*\bLiteralString\b": "typing.LiteralString is 3.11+",
    r"\bStrEnum\b": "enum.StrEnum is 3.11+",
    r"\bExceptionGroup\b": "ExceptionGroup is 3.11+",
    r"\bexcept\s*\*": "except* is 3.11+",
    r"\bdatetime\.UTC\b": "datetime.UTC is 3.11+ (use timezone.utc)",
    r"\bfrom datetime import [^\n]*\bUTC\b": "datetime.UTC is 3.11+ (use timezone.utc)",
    r"\basyncio\.TaskGroup\b": "TaskGroup is 3.11+",
    r"\bfrom typing import [^\n]*\bassert_never\b": "assert_never is 3.11+",
}


def test_no_python_311_only_constructs() -> None:
    offenders = []
    for path in SRC.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for pattern, reason in FORBIDDEN.items():
            if re.search(pattern, text):
                offenders.append(f"{path.relative_to(SRC)}: {reason}")
    assert not offenders, "\n".join(offenders)


def test_pyproject_requires_python_310() -> None:
    text = (SRC.parent / "pyproject.toml").read_text(encoding="utf-8")
    assert 'requires-python = ">=3.10"' in text


@pytest.mark.skipif(sys.version_info < (3, 10), reason="project requires Python 3.10+")
def test_every_module_compiles_on_this_interpreter() -> None:
    for path in SRC.rglob("*.py"):
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
