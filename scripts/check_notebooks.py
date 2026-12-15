"""Validate the repository's notebooks without needing a GPU.

A notebook that merely exists proves nothing. This gate checks the things that
break silently and are never noticed until somebody opens the notebook in Colab
and it fails on them:

1. The file is valid notebook JSON with the structure nbformat expects.
2. Every repository path the notebook invokes -- ``!python benchmarks/x.py``,
   ``make -C csrc``, ``open("results/y.json")`` -- actually exists in the tree.
3. Every command-line flag passed to a repository Python script is a flag that
   script accepts, checked by parsing its ``--help``.
4. No notebook pins a git branch other than the default one. A notebook pinned
   to a feature branch keeps serving pre-merge code after that branch lands,
   which is exactly what happened to ``colab_gpu_benchmark.ipynb`` when PR #1
   merged.

It deliberately does not execute GPU cells: there is no GPU in CI, and a gate
that cannot run is not a gate. What it catches is drift between a notebook and
the repository it drives.

    python scripts/check_notebooks.py
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_BRANCH = "main"

# `!python benchmarks/foo.py --flag v` / `!python -m pytest ...`
SHELL_PY = re.compile(r"!\s*python3?\s+(?!-m\b)([\w./-]+\.py)([^\n]*)")
# `!make -C csrc ...`
SHELL_MAKE = re.compile(r"!\s*make\s+-C\s+([\w./-]+)")
# `!csrc/mmse_est ...` — a built binary, so only its directory can be checked.
SHELL_BIN = re.compile(r"!\s*([\w./-]+/[\w.-]+)\s")
# open("results/x.json") / Image("results/figures/y.png")
PATH_LITERAL = re.compile(r'["\'](results/[\w./-]+|docs/[\w./-]+)["\']')
BRANCH_PIN = re.compile(r'BRANCH\s*=\s*["\']([^"\']+)["\']')

# Paths a notebook creates at run time, so absence in the tree is expected.
GENERATED = re.compile(r"results/(cuda_benchmark_|mse_vs_snr_colab)")


def cell_sources(nb: dict) -> list[tuple[int, str, str]]:
    out = []
    for i, cell in enumerate(nb.get("cells", [])):
        out.append((i, cell.get("cell_type", "?"), "".join(cell.get("source", []))))
    return out


def script_flags(script: Path) -> tuple[set[str] | None, str]:
    """Flags a script's argparse accepts.

    Returns ``(flags, "")`` on success, or ``(None, reason)`` when ``--help``
    could not be read -- most often because the package is not installed, so
    the script's own imports fail. The reason is returned rather than swallowed
    because a silent skip here would turn the flag check off without anyone
    noticing; CI runs with ``--strict-flags`` so that case fails loudly.
    """
    try:
        proc = subprocess.run(
            [sys.executable, str(script), "--help"],
            capture_output=True, text=True, timeout=120, cwd=REPO,
        )
    except OSError as exc:
        return None, f"could not execute: {exc}"
    except subprocess.TimeoutExpired:
        return None, "--help timed out after 120s"
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip().splitlines()
        hint = tail[-1] if tail else f"exit {proc.returncode}"
        return None, f"--help exited {proc.returncode}: {hint}"
    return set(re.findall(r"(--[\w-]+)", proc.stdout)), ""


def check_notebook(path: Path, strict_flags: bool) -> list[str]:
    problems: list[str] = []
    rel = path.relative_to(REPO)

    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return [f"{rel}: not valid JSON — {exc}"]

    if "cells" not in nb or not isinstance(nb["cells"], list):
        problems.append(f"{rel}: no 'cells' list")
        return problems
    if "nbformat" not in nb:
        problems.append(f"{rel}: missing 'nbformat' key")
    for i, cell in enumerate(nb["cells"]):
        if "cell_type" not in cell or "source" not in cell:
            problems.append(f"{rel}: cell {i} lacks cell_type or source")

    try:
        import nbformat  # optional; the structural checks above stand without it
    except ImportError:
        pass
    else:
        try:
            nbformat.validate(nbformat.reads(path.read_text(encoding="utf-8"), as_version=4))
        except Exception as exc:  # nbformat raises several types
            problems.append(f"{rel}: nbformat validation failed — {exc}")

    for idx, ctype, src in cell_sources(nb):
        if ctype != "code":
            continue

        for branch in BRANCH_PIN.findall(src):
            if branch != DEFAULT_BRANCH:
                problems.append(
                    f"{rel}: cell {idx} pins BRANCH={branch!r}; once that branch "
                    f"merges the notebook keeps serving pre-merge code. "
                    f"Use {DEFAULT_BRANCH!r}."
                )

        for script, argtail in SHELL_PY.findall(src):
            target = REPO / script
            if not target.is_file():
                problems.append(f"{rel}: cell {idx} runs missing script {script}")
                continue
            used = set(re.findall(r"(--[\w-]+)", argtail))
            if not used:
                continue
            accepted, reason = script_flags(target)
            if accepted is None:
                message = (
                    f"{rel}: cell {idx} — flags of {script} not checked "
                    f"({reason}); install the package first"
                )
                if strict_flags:
                    problems.append(message)
                else:
                    print(f"  WARNING: {message}")
                continue
            for flag in sorted(used - accepted):
                problems.append(
                    f"{rel}: cell {idx} passes {flag} to {script}, which does "
                    f"not accept it"
                )

        for directory in SHELL_MAKE.findall(src):
            if not (REPO / directory).is_dir():
                problems.append(f"{rel}: cell {idx} runs make in missing dir {directory}")
            elif not (REPO / directory / "Makefile").is_file():
                problems.append(f"{rel}: cell {idx} runs make in {directory} with no Makefile")

        for candidate in SHELL_BIN.findall(src):
            parent = (REPO / candidate).parent
            if candidate.endswith(".py") or candidate.startswith("-"):
                continue
            if not parent.is_dir():
                problems.append(
                    f"{rel}: cell {idx} runs {candidate} but {parent.name}/ does not exist"
                )

        for literal in PATH_LITERAL.findall(src):
            if GENERATED.search(literal):
                continue
            if not (REPO / literal).exists() and not (REPO / literal).parent.is_dir():
                problems.append(
                    f"{rel}: cell {idx} references {literal}, and even its parent "
                    f"directory is absent"
                )

    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--strict-flags", action="store_true",
                    help="fail when a script's --help cannot be read")
    args = ap.parse_args(argv)

    notebooks = sorted(REPO.rglob("*.ipynb"))
    notebooks = [n for n in notebooks if ".ipynb_checkpoints" not in n.parts]

    if not notebooks:
        print("notebook gate: no notebooks found")
        return 0

    problems: list[str] = []
    for nb in notebooks:
        problems.extend(check_notebook(nb, args.strict_flags))

    print(f"notebook gate: validated {len(notebooks)} notebook(s)")
    for nb in notebooks:
        print(f"  - {nb.relative_to(REPO)}")

    if problems:
        print(f"\n{len(problems)} problem(s):\n")
        for p in problems:
            print("  " + p)
        print("\nFAIL — a notebook has drifted from the repository.")
        return 1

    print("PASS — every notebook matches the repository it drives.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
