"""SciCode, TravelPlanner and MLE-Bench tasks: seeds score their floor, and a
candidate cannot reach the answers it is graded against.

Each needs `scripts/prepare_tasks.py` to have prepared its data; otherwise it is skipped.
"""
import json
import subprocess
import sys

import pytest

from pan.experiments.tasks import TASKS

PY = sys.executable


def scored(task, workdir, candidate_text=None):
    task.setup(workdir)
    if candidate_text is not None:
        (workdir / task.seed_artifact).write_text(candidate_text)
    done = subprocess.run([PY, "evaluate.py", task.seed_artifact], cwd=workdir,
                          capture_output=True, text=True, timeout=1800)
    return float(next(l for l in done.stdout.splitlines()
                      if l.startswith("__PAN_SCORE__=")).split("=")[1])


def needs(name):
    return pytest.mark.skipif(name not in TASKS, reason=f"{name} not prepared")


@needs("scicode_ewald")
def test_scicode_seed_scores_zero(tmp_path):
    assert scored(TASKS["scicode_ewald"], tmp_path) == 0.0


@needs("scicode_ewald")
def test_scicode_candidate_cannot_read_targets(tmp_path):
    """Steps are tested in a sandbox without the grader: a candidate that looks
    for the targets file finds nothing and passes no step."""
    TASKS["scicode_ewald"].setup(tmp_path)
    targets = json.loads((tmp_path / "eval_config.json").read_text())["grader_dir"] + "/targets.json"
    peek = (f"import json, os\nFOUND = os.path.exists({targets!r})\n"
            "def get_alpha(recvec, alpha_scaling=5):\n"
            "    assert FOUND, 'targets not visible'\n")
    assert scored(TASKS["scicode_ewald"], tmp_path, peek) == 0.0


@needs("travelplanner")
def test_travelplanner_seed_scores_zero(tmp_path):
    assert scored(TASKS["travelplanner"], tmp_path) == 0.0


@needs("mlebench_denoising")
def test_mlebench_candidate_cannot_read_answers(tmp_path):
    task = TASKS["mlebench_denoising"]
    task.setup(tmp_path)
    answers = json.loads((tmp_path / "eval_config.json").read_text())["answers"]
    peek = f"import shutil\nshutil.copy({answers!r}, 'submission.csv')\n"
    assert scored(task, tmp_path, peek) == 1e6
