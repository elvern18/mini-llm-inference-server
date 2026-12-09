"""The demo has to print exactly what it printed before the code was split up.

tests/data/demo_output.txt was recorded from scaffold.py at commit a2fe313,
when everything still lived in model.py. Every random number in the demo is
seeded, so the only thing that changes between runs is the wall-clock time,
which gets masked.
"""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def mask_wall_time(text):
    return re.sub(r"wall=\d+(\.\d+)?s", "wall=<t>s", text)


def test_demo_output_is_unchanged():
    run = subprocess.run(
        [sys.executable, "demo.py"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    expected = (ROOT / "tests" / "data" / "demo_output.txt").read_text()
    assert mask_wall_time(run.stdout) == expected
