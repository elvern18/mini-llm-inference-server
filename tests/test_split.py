"""Splitting model.py into the mini_infer package must not change any code.

The original model.py is read straight from git history (a2fe313, the last
commit before the split). All 51 functions have to show up in the package
with exactly the same source text, docstrings and comments included.
"""

import ast
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = "a2fe313"


def original_model_py():
    try:
        run = subprocess.run(
            ["git", "show", f"{ORIGINAL}:model.py"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"needs the git history (commit {ORIGINAL})")
    return run.stdout


def functions_in(source):
    tree = ast.parse(source)
    return {
        node.name: ast.get_source_segment(source, node)
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    }


def package_functions():
    found = {}
    for path in sorted((ROOT / "mini_infer").glob("*.py")):
        found.update(functions_in(path.read_text()))
    return found


def test_every_function_moved_without_a_single_change():
    before = functions_in(original_model_py())
    after = package_functions()
    assert len(before) == 51
    assert sorted(after) == sorted(before)
    changed = [name for name in before if after[name] != before[name]]
    assert changed == []


def test_star_import_still_gives_all_51_functions():
    namespace = {}
    exec("from mini_infer import *", namespace)
    missing = [name for name in functions_in(original_model_py()) if name not in namespace]
    assert missing == []
