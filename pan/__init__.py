"""Paper Agent Network."""

import os
from pathlib import Path

# Benchmark files, paper caches, pools and scratch space. `data/` in the checkout
# unless PAN_DATA says otherwise; make it a symlink onto a large volume.
DATA = Path(os.environ.get("PAN_DATA") or Path(__file__).resolve().parent.parent / "data")
# Everything a run learns about its papers: the candidate pool and frozen
# selection per task, extracted text and method trees, and downloaded PDFs.
# Created on first use, so a fresh checkout fills it as it runs.
PAPER = Path(__file__).resolve().parent.parent / "paper"
