"""Prepare the SciCode, TravelPlanner and MLE-Bench tasks:

    .venv/bin/python scripts/prepare_tasks.py [scicode] [travelplanner] [mlebench]

With no argument it prepares all three. Each lands in `data/benchmarks/<name>/`
split into what agents may read (`public/`) and what only the grader reads
(`grader/`). Grading code is taken unmodified from each benchmark's repository at
a pinned commit; inputs are checked against pinned checksums.

MLE-Bench downloads from Kaggle with your own account: put an API token in
`~/.kaggle/access_token` and accept each competition's rules on kaggle.com first
(https://www.kaggle.com/c/<competition>/rules).
"""
from __future__ import annotations

import ast
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pan import DATA  # noqa: E402

BENCH = DATA / "benchmarks"
CACHE = BENCH / "downloads"

SCICODE_HF = "https://huggingface.co/datasets/SciCode1/SciCode/resolve/4510f6a6aa27c43fad7b43da2c59602a86e88480"
SCICODE_REPO = "scicode-bench/SciCode", "e3158ea011d4235245a547460d3688d7ccbf9900"
SCICODE_H5_DRIVE = "17G_k65N_6yFFZ2O-jQH00Lh6iaw3z-AW"
TRAVEL_HF = "https://huggingface.co/datasets/osunlp/TravelPlanner/resolve/8736504ecfc31b7f8b7e40122873c337e83fff7c"
TRAVEL_REPO = "OSU-NLP-Group/TravelPlanner", "e52c87f4ac348a3410c46dc3553c519db5ec5e23"
TRAVEL_DB_DRIVE = "1pF1Sw6pBmq2sFkJvm-LzJOqrmfWoQgxE"
MLEBENCH_REPO = "openai/mle-bench", "507f92e1138bb6e40dac5c6ee7a6758e6424bf97"
MLEBENCH_TASKS = ["random-acts-of-pizza", "spooky-author-identification",
                  "nomad2018-predict-transparent-conductors", "denoising-dirty-documents"]

SHA256 = {
    "problems_dev.jsonl": "193968aff23b7ed931c8f6d196b611e2f6694adb49e6cc085444a60ad2fc4f7b",
    "test_data.h5": "48b0272a88b17dbd29777c217e1b4fb2b019b92e11cc2add847409db9541b890",
    "validation.csv": "0e54b26b13c0b6d50e8683765e930bffca949488c44634e530da899914d40e80",
    "database.zip": "de345b0c243cd8c85355a264c5124db5db275327d2a38fa8685c6e69fabb650b",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str, name: str) -> Path:
    """Download into the cache once; a pinned checksum must match."""
    path = CACHE / name
    if not (path.exists() and (name not in SHA256 or sha256(path) == SHA256[name])):
        path.parent.mkdir(parents=True, exist_ok=True)
        if url.startswith("drive:"):
            import gdown
            gdown.download(id=url[6:], output=str(path), quiet=False)
        else:
            urllib.request.urlretrieve(url, path)
    if name in SHA256 and sha256(path) != SHA256[name]:
        raise SystemExit(f"checksum mismatch: {path}")
    return path


def fetch_repo_file(repo: tuple[str, str], path: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(f"https://raw.githubusercontent.com/{repo[0]}/{repo[1]}/{path}", dest)


def encode(value):
    """JSON for numpy values, exactly: floats keep their repr."""
    import numpy as np
    if isinstance(value, np.ndarray):
        if np.iscomplexobj(value):
            return {"__complex__": [encode(value.real), encode(value.imag)]}
        return {"__ndarray__": value.tolist(), "dtype": str(value.dtype), "shape": list(value.shape)}
    if isinstance(value, (tuple, list)):
        return {"__tuple__" if isinstance(value, tuple) else "__list__": [encode(v) for v in value]}
    if isinstance(value, np.generic):
        return encode(np.asarray(value))
    if isinstance(value, bytes):
        return value.decode()
    return value


def scicode() -> None:
    """SciCode problem 10, Ewald summation: 11 steps, scored by steps passed."""
    import h5py
    out = BENCH / "scicode" / "ewald"
    problems = fetch(f"{SCICODE_HF}/problems_dev.jsonl", "problems_dev.jsonl")
    problem = next(p for p in map(json.loads, problems.open()) if p["problem_id"] == "10")
    h5 = fetch(f"drive:{SCICODE_H5_DRIVE}", "test_data.h5")

    public = {key: problem[key] for key in
              ("problem_name", "problem_description_main", "problem_io", "required_dependencies")}
    public["steps"] = [{key: step[key] for key in
                        ("step_number", "step_description_prompt", "function_header", "return_line")}
                       for step in problem["sub_steps"]]
    tests, targets = {}, {}
    with h5py.File(h5, "r") as handle:
        for step in problem["sub_steps"]:
            number = step["step_number"]
            tests[number] = step["test_cases"]
            targets[number] = []
            for index in range(len(step["test_cases"])):
                group = handle[f"{number}/test{index + 1}"]
                values = [group[key][()] for key in group.keys()]
                targets[number].append(encode(values[0] if len(values) == 1 else tuple(values)))
            for code in step["test_cases"]:
                last = ast.parse(code).body[-1]
                assert isinstance(last, ast.Assert), number
    (out / "public").mkdir(parents=True, exist_ok=True)
    (out / "grader").mkdir(parents=True, exist_ok=True)
    (out / "public" / "problem.json").write_text(json.dumps(public, indent=1))
    (out / "grader" / "tests.json").write_text(json.dumps(tests, indent=1))
    (out / "grader" / "targets.json").write_text(json.dumps(targets))
    fetch_repo_file(SCICODE_REPO, "src/scicode/compare/cmp.py", out / "grader" / "scicode_cmp.py")
    fetch_repo_file(SCICODE_REPO, "LICENSE", out / "grader" / "LICENSE")
    print(f"scicode: {out} ({len(tests)} steps, {sum(map(len, tests.values()))} tests)")


TRAVEL_GRADER_FILES = [
    "evaluation/commonsense_constraint.py", "evaluation/hard_constraint.py", "utils/func.py",
    "tools/flights/apis.py", "tools/accommodations/apis.py", "tools/restaurants/apis.py",
    "tools/attractions/apis.py", "tools/googleDistanceMatrix/apis.py", "LICENSE",
]


def travelplanner() -> None:
    """TravelPlanner validation set (180 queries), sole-planning mode."""
    import pandas as pd
    out = BENCH / "travelplanner"
    queries = pd.read_csv(fetch(f"{TRAVEL_HF}/validation.csv", "validation.csv"))
    records = []
    for row in queries.to_dict("records"):
        for key in ("days", "visiting_city_number", "people_number", "budget"):
            row[key] = int(row[key])
        for key in ("date", "local_constraint", "reference_information"):
            row[key] = ast.literal_eval(row[key])
        records.append(row)
    (out / "public").mkdir(parents=True, exist_ok=True)
    (out / "public" / "queries.json").write_text(json.dumps(records, indent=1))

    grader = out / "grader"
    for path in TRAVEL_GRADER_FILES:
        fetch_repo_file(TRAVEL_REPO, path, grader / path)
    # `utils/func.py` imports gradio for functions the grader never calls.
    (grader / "gradio.py").write_text("")
    if not (grader / "database").exists():
        with zipfile.ZipFile(fetch(f"drive:{TRAVEL_DB_DRIVE}", "database.zip")) as archive:
            archive.extractall(grader, [m for m in archive.namelist()
                                        if not m.startswith("__MACOSX")])
    print(f"travelplanner: {out} ({len(records)} queries)")


MLEBENCH_FILES = ["mlebench/__init__.py", "mlebench/utils.py", "mlebench/grade_helpers.py",
                  "mlebench/competitions/__init__.py", "mlebench/competitions/utils.py", "LICENSE"]


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def mlebench() -> None:
    """Four MLE-Bench competitions, split by MLE-Bench's own prepare code."""
    import yaml
    for competition in MLEBENCH_TASKS:
        out = BENCH / "mlebench" / competition
        grader = out / "grader"
        if (out / "public").exists() and (out / "private").exists():
            print(f"mlebench: {competition} already prepared")
            continue
        for path in MLEBENCH_FILES:
            fetch_repo_file(MLEBENCH_REPO, path, grader / path)
        package = f"mlebench/competitions/{competition}"
        for name in ("prepare.py", "grade.py", "classes.py", "checksums.yaml", "description.md"):
            try:
                fetch_repo_file(MLEBENCH_REPO, f"{package}/{name}", grader / package / name)
            except urllib.error.HTTPError:
                pass                       # only spooky-author-identification has classes.py
        (grader / package / "__init__.py").touch()
        # `mlebench/utils.py` imports py7zr for .7z archives; these competitions ship zips.
        (grader / "py7zr.py").write_text("")

        zipped = CACHE / "mlebench" / f"{competition}.zip"
        if not zipped.exists():
            zipped.parent.mkdir(parents=True, exist_ok=True)
            kaggle = shutil.which("kaggle") or str(Path(sys.executable).with_name("kaggle"))
            subprocess.run([kaggle, "competitions", "download", "-c", competition,
                            "-p", str(zipped.parent)], check=True)
        checksums = yaml.safe_load((grader / package / "checksums.yaml").read_text())
        if md5(zipped) != checksums["zip"]:
            raise SystemExit(f"checksum mismatch: {zipped}")
        raw = CACHE / "mlebench" / competition
        if not raw.exists():
            with zipfile.ZipFile(zipped) as archive:
                archive.extractall(raw)
        public, private = out / "public", out / "private"
        public.mkdir(parents=True, exist_ok=True)
        private.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, "-c",
                        "import importlib.util, sys; from pathlib import Path\n"
                        f"sys.path.insert(0, {str(grader)!r})\n"
                        # As a module of its package: some prepare.py import siblings relatively.
                        f"name = 'mlebench.competitions.' + {competition.replace('-', '_')!r}\n"
                        f"package = importlib.util.spec_from_file_location(name, {str(grader / package / '__init__.py')!r}, submodule_search_locations=[{str(grader / package)!r}])\n"
                        "sys.modules[name] = importlib.util.module_from_spec(package)\n"
                        f"spec = importlib.util.spec_from_file_location(name + '.prepare', {str(grader / package / 'prepare.py')!r})\n"
                        "module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)\n"
                        f"module.prepare(raw=Path({str(raw)!r}), public=Path({str(public)!r}), private=Path({str(private)!r}))"],
                       check=True)
        (public / "description.md").write_text((grader / package / "description.md").read_text())
        for side in ("public", "private"):
            for name, expected in checksums.get(side, {}).items():
                if md5(out / side / name) != expected:
                    raise SystemExit(f"{competition}: {side}/{name} differs from MLE-Bench's split")
        print(f"mlebench: {competition} prepared")


if __name__ == "__main__":
    steps = {"scicode": scicode, "travelplanner": travelplanner, "mlebench": mlebench}
    for name in sys.argv[1:] or steps:
        steps[name]()
