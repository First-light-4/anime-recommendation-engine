"""Explicit source selection for notebook contracts during API-only publication."""
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


def pytest_addoption(parser):
    parser.addoption("--notebook-source", choices=("working", "HEAD"), default="working",
                     help="Notebook contract source; HEAD reads Git blobs in memory without restoring files")


@pytest.fixture
def notebook_text(request):
    def read(path):
        path = Path(path).resolve()
        if not path.is_relative_to(ROOT / "notebooks"):
            raise ValueError("Notebook source must be inside notebooks/")
        if request.config.getoption("--notebook-source") == "HEAD":
            relative = path.relative_to(ROOT).as_posix()
            return subprocess.check_output(["git", "show", "HEAD:" + relative],
                                           cwd=ROOT).decode("utf-8")
        return path.read_text(encoding="utf-8")
    return read
