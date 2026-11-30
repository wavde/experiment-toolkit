"""The README and docs agree with the package: module table, exports, counts, links, dashes."""

from __future__ import annotations

import importlib
import inspect
import re
import subprocess
import sys
from pathlib import Path

import experiment_toolkit

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "experiment_toolkit"
MODULES = sorted(p.stem for p in PACKAGE.glob("*.py") if p.stem not in {"__init__", "cli"})
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
         "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
         "eighteen", "nineteen", "twenty"]
NUMBER = r"(\d+|" + "|".join(WORDS) + r")"
BINARY = {".png", ".jpg", ".gif", ".ico", ".parquet"}


def tracked(*suffixes: str) -> list[Path]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout.splitlines()
    files = [ROOT / f for f in out if (ROOT / f).is_file()]
    return [f for f in files if f.suffix in suffixes] if suffixes else files


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def count_claims(text: str, noun: str) -> list[tuple[str, int]]:
    """Every '<number> [up to two words] <noun>' phrase, with its number."""
    pattern = rf"\b{NUMBER}\s+(?:[\w-]+\s+){{0,2}}?{noun}\b"
    return [(m.group(0), int(m[1]) if m[1].isdigit() else WORDS.index(m[1].lower()))
            for m in re.finditer(pattern, text, re.IGNORECASE)]


def test_readme_module_table_matches_package() -> None:
    readme = read(ROOT / "README.md")
    table = readme[readme.index("## Modules"):readme.index("\n## ", readme.index("## Modules") + 3)]
    rows = re.findall(r"^\| `(\w+)` \|", table, re.MULTILINE)
    assert sorted(rows) == MODULES, "README module table differs from src/experiment_toolkit"
    assert len(rows) == len(set(rows)), "a module is listed twice"


def test_module_count_claims() -> None:
    for path in [ROOT / "README.md", ROOT / "CONTRIBUTING.md", *tracked(".md")]:
        if path.name == "CHANGELOG.md":  # release notes count what each release added
            continue
        for phrase, n in count_claims(read(path), r"modules?"):
            assert n == len(MODULES), f'{path.name}: "{phrase}", but there are {len(MODULES)}'


def test_every_module_is_exported() -> None:
    exported = set(experiment_toolkit.__all__)
    missing = []
    for name in MODULES:
        module = importlib.import_module(f"experiment_toolkit.{name}")
        for attr, obj in vars(module).items():
            public = not attr.startswith("_") and (inspect.isfunction(obj) or inspect.isclass(obj))
            if public and obj.__module__ == module.__name__ and attr not in exported:
                # Four modules define a ``Readout``; the root one is offline_eval's.
                if attr == "Readout" and name != "offline_eval":
                    continue
                missing.append(f"{name}.{attr}")
    assert not missing, f"not re-exported from experiment_toolkit: {missing}"
    assert all(hasattr(experiment_toolkit, n) for n in experiment_toolkit.__all__)


def test_base_import_does_not_need_pyarrow() -> None:
    code = "import sys, experiment_toolkit; sys.exit('pyarrow' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_every_results_page_is_linked_from_readme() -> None:
    readme = read(ROOT / "README.md")
    pages = sorted(p.name for p in (ROOT / "docs").glob("*_results.md"))
    unlinked = [p for p in pages if f"(docs/{p})" not in readme]
    assert not unlinked, f"README doesn't link {unlinked}"


def test_version_is_consistent() -> None:
    pyproject = read(ROOT / "pyproject.toml")
    version = re.search(r'^version = "([^"]+)"', pyproject, re.MULTILINE).group(1)
    assert experiment_toolkit.__version__ == version
    assert f"## [{version}]" in read(ROOT / "CHANGELOG.md"), f"CHANGELOG has no [{version}] entry"


def test_no_em_or_en_dashes() -> None:
    hits = [f"{p.relative_to(ROOT)}:{i}" for p in tracked() if p.suffix not in BINARY
            for i, line in enumerate(read(p).splitlines(), 1) if re.search("[\u2013\u2014]", line)]
    assert not hits, f"em/en dashes at {hits}"


def test_relative_links_resolve() -> None:
    broken = []
    for path in tracked(".md"):
        for target in re.findall(r"\]\(([^)\s]+)\)", read(path)):
            target = target.split("#")[0]
            if target and not re.match(r"[a-z]+:", target) and not (path.parent / target).exists():
                broken.append(f"{path.relative_to(ROOT)}: {target}")
    assert not broken, f"broken relative links: {broken}"
