"""Every code example in README.md runs as written."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
PYTHON_BLOCKS = re.findall(r"^```python\n(.*?)^```", README, re.MULTILINE | re.DOTALL)
# A CLI line in a bash block, followed by a comment with the output it prints.
CLI_EXAMPLES = re.findall(r"^(experiment-toolkit [^\n#]+)\n# ([^\n]+)$", README, re.MULTILINE)


def test_readme_has_examples() -> None:
    assert len(PYTHON_BLOCKS) >= 3
    assert len(CLI_EXAMPLES) >= 2


@pytest.mark.parametrize("block", PYTHON_BLOCKS, ids=lambda b: b.splitlines()[0][:40])
def test_python_block_runs(block: str) -> None:
    exec(compile(block, "README.md", "exec"), {"__name__": "readme_example"})


@pytest.mark.parametrize(("command", "output"), CLI_EXAMPLES)
def test_cli_example_prints_what_readme_says(command: str, output: str) -> None:
    args = command.split()[1:]
    code = "from experiment_toolkit.cli import main; main()"
    result = subprocess.run([sys.executable, "-c", code, *args],
                            capture_output=True, text=True, check=True)
    assert result.stdout.strip() == output
