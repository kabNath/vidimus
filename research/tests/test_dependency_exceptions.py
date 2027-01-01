"""The Pillow exception in research/DEPENDENCY_EXCEPTIONS.md holds only while no code uses PIL directly."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PATTERN = re.compile(r"^\s*(from\s+PIL\b|import\s+PIL\b)|ImageMath", re.MULTILINE)


def test_no_code_imports_pil_or_names_imagemath():
    hits = []
    for top in ("research", "src", "scripts"):
        for p in (ROOT / top).rglob("*.py"):
            if p.name == Path(__file__).name:
                continue
            if PATTERN.search(p.read_text(encoding="utf-8", errors="replace")):
                hits.append(str(p.relative_to(ROOT)))
    assert not hits, f"PIL used directly; revisit research/DEPENDENCY_EXCEPTIONS.md: {hits}"
