"""Tests for the notebook gate itself.

A gate that cannot fail proves nothing, so these construct each defect it is
meant to catch and assert that it reports them.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.check_notebooks import DEFAULT_BRANCH, check_notebook, main

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO / "notebooks" / "colab_gpu_benchmark.ipynb"


def _write(tmp_path: Path, nb: dict) -> Path:
    # Written inside the repository tree so relative path checks resolve.
    target = REPO / "notebooks" / "_pytest_tmp.ipynb"
    target.write_text(json.dumps(nb, indent=1) + "\n")
    return target


@pytest.fixture
def notebook() -> dict:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def _cleanup():
    yield
    stray = REPO / "notebooks" / "_pytest_tmp.ipynb"
    if stray.exists():
        stray.unlink()


def test_the_committed_notebook_passes():
    assert check_notebook(NOTEBOOK, strict_flags=False) == []


def test_committed_notebook_tracks_the_default_branch(notebook):
    """The shipped notebook must not pin a feature branch."""
    sources = ["".join(c.get("source", [])) for c in notebook["cells"]]
    pins = [s for s in sources if "BRANCH" in s and "=" in s]
    assert pins, "expected the notebook to declare a BRANCH"
    assert any(f'BRANCH = "{DEFAULT_BRANCH}"' in s for s in pins)


def test_gate_catches_a_feature_branch_pin(notebook, tmp_path):
    notebook["cells"][5]["source"] = ['BRANCH = "fix/some-feature"\n']
    problems = check_notebook(_write(tmp_path, notebook), strict_flags=False)
    assert any("pins BRANCH" in p for p in problems)


def test_gate_catches_a_missing_script(notebook, tmp_path):
    notebook["cells"][5]["source"] = ["!python benchmarks/does_not_exist.py --json x\n"]
    problems = check_notebook(_write(tmp_path, notebook), strict_flags=False)
    assert any("missing script" in p for p in problems)


def test_gate_catches_an_unaccepted_flag(notebook, tmp_path):
    notebook["cells"][5]["source"] = [
        "!python benchmarks/mse_vs_snr.py --definitely-not-a-flag 1\n"
    ]
    problems = check_notebook(_write(tmp_path, notebook), strict_flags=False)
    assert any("does not accept it" in p for p in problems)


def test_gate_accepts_real_flags(notebook, tmp_path):
    notebook["cells"][5]["source"] = [
        "!python benchmarks/mse_vs_snr.py --n-real 200 --json results/x.json\n"
    ]
    problems = check_notebook(_write(tmp_path, notebook), strict_flags=False)
    assert problems == [], problems


def test_gate_catches_make_in_a_missing_directory(notebook, tmp_path):
    notebook["cells"][5]["source"] = ["!make -C no_such_dir ARCH=sm_75\n"]
    problems = check_notebook(_write(tmp_path, notebook), strict_flags=False)
    assert any("missing dir" in p for p in problems)


def test_gate_catches_invalid_json(tmp_path):
    target = REPO / "notebooks" / "_pytest_tmp.ipynb"
    target.write_text('{"cells": [\n')
    problems = check_notebook(target, strict_flags=False)
    assert any("not valid JSON" in p for p in problems)


def test_main_returns_zero_on_the_committed_tree():
    assert main([]) == 0
