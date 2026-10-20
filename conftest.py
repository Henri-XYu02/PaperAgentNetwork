"""Ensures the repo root is importable so ``pytest`` works without PYTHONPATH.

Also moves pytest's temp directories off the root filesystem. `tmp_path`
derives from `tempfile.gettempdir()`, i.e. `/tmp`, which on this host is a
3.5 TB volume shared with other users that sits at 100% full. A test calling a
task's `setup()` copies `adrs_eplb`'s 234 MB trace, and one did exactly that
mid-session and filled the disk. Set before pytest builds its temp factory, so
`tmp_path` lands on the big volume for every test.
"""

import os
import pathlib

from pan import DATA

_SCRATCH = pathlib.Path(
    os.environ.get("PAN_SCRATCH")
    or DATA / "scratch"
) / "pytest"
try:
    _SCRATCH.mkdir(parents=True, exist_ok=True)
    for _var in ("TMPDIR", "TMP", "TEMP"):
        os.environ[_var] = str(_SCRATCH)
except OSError:
    pass                      # a missing volume must not stop the suite running


import pytest


@pytest.fixture(autouse=True)
def _no_open_access_lookups(request, monkeypatch, tmp_path_factory):
    """`scholar.fetch_pages` falls back to arXiv, Unpaywall, Semantic Scholar and
    Europe PMC; a unit test that reaches that tier must not go to the network.
    Nor may it write the paper caches a run reads: starting an agent reads its
    paper, and one test did, fetching and caching a real paper each suite run."""
    if request.node.get_closest_marker("network"):
        return
    from pan.corpus import alphaxiv, paper_text, scholar

    def offline(path, **params):
        raise OSError(f"alphaXiv request in a unit test: {path}")

    if not request.module.__name__.endswith("test_alphaxiv"):   # tests `_get` itself
        monkeypatch.setattr(alphaxiv, "_get", offline)
    monkeypatch.setattr(paper_text, "CACHE", tmp_path_factory.mktemp("paper_cache"))
    monkeypatch.setattr(scholar, "_arxiv_id_for", lambda paper: "")
    monkeypatch.setattr(scholar, "_repository_pdfs", lambda doi: [])
    monkeypatch.setattr(scholar, "_europe_pmc", lambda doi: [])
