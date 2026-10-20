"""Agents can score but cannot read the grader (`pan.orchestration.sandbox`)."""

import json
import pathlib
import sys

import pytest

from pan.orchestration import sandbox
from pan.orchestration.agent import AgentTools, EvaluationBudget

PY = sys.executable
# Reads its config, so a correct score proves the real grader ran outside the
# sandbox; appends to calls.log, so the number of real runs can be counted.
REAL_GRADER = """import json, pathlib
here = pathlib.Path(__file__).parent
with open(here / "calls.log", "a") as log:
    log.write("x")
print("__PAN_SCORE__=" + str(json.loads((here / "eval_config.json").read_text())["answer"]))
# REAL GRADER SOURCE
"""


@pytest.fixture
def task(tmp_path):
    (tmp_path / "evaluate.py").write_text(REAL_GRADER)
    (tmp_path / "eval_config.json").write_text(json.dumps({"answer": 0.75}))
    (tmp_path / "evaluator.py").write_text("SECRET_TEST_SIGNAL = 46\n")
    (tmp_path / "cand.py").write_text("x = 1\n")
    return tmp_path


def tools(workdir, limit=30):
    budget = EvaluationBudget(limit=limit)
    return AgentTools(workdir=workdir, evaluation_marker="evaluate.py", evaluations=budget), budget


class TestTheGraderCannotBeRead:
    @pytest.mark.parametrize("cmd", [
        "cat eval_config.json evaluator.py",
        "cat eval*",
        f"{PY} -c \"print(open('evaluator.py').read())\"",
        "grep -r SECRET_TEST_SIGNAL . || true",
    ])
    def test_grader_files_read_as_empty(self, task, cmd):
        out = tools(task)[0].exec_command(cmd)
        assert "SECRET_TEST_SIGNAL" not in out and "answer" not in out

    def test_evaluate_py_is_only_a_client(self, task):
        out = tools(task)[0].exec_command("cat evaluate.py")
        assert "REAL GRADER SOURCE" not in out and "socket" in out

    def test_the_pan_source_is_hidden(self, task):
        repo = pathlib.Path(sandbox.__file__).resolve().parents[2]
        out = tools(task)[0].exec_command(f"cat {repo / 'pan' / '__init__.py'}")
        assert "Paper Agent Network" not in out

    def test_home_directories_are_hidden(self, task):
        """Only the skeleton leading to the interpreter and the workdir remains."""
        home = pathlib.Path.home()
        others = [p for p in pathlib.Path("/home").iterdir() if p != home][:3]
        out = tools(task)[0].exec_command(
            "ls -A ~/.ssh ~/.bashrc ~/.claude " + " ".join(map(str, others)) + " 2>&1")
        assert "No such file or directory" in out and "id_" not in out, out
        assert all(f"cannot access '{p}'" in out for p in others), out

    def test_nothing_outside_the_allowlist_is_visible(self, task):
        """`find /` found another user's package under /data; only system
        directories, the interpreter, public data and the workdir are mounted."""
        import sys
        from pan import DATA
        allowed = ["/usr", "/etc", "/proc", "/sys", "/dev", "/tmp", str(task),
                   str(pathlib.Path(sys.prefix).resolve()),
                   str(pathlib.Path(sys.base_prefix).resolve()),
                   str((DATA / "benchmarks" / "cifar10").resolve())]
        prune = " ".join(f"-not -path '{p}/*'" for p in allowed)
        out = tools(task)[0].exec_command(f"find / -maxdepth 6 -type f {prune} 2>/dev/null | head")
        assert out.strip() == "exit=0", out

    def test_there_is_no_network(self, task):
        out = tools(task)[0].exec_command(
            f"{PY} -c \"import socket; socket.create_connection(('1.1.1.1', 443), timeout=5); print('CONNECTED')\"")
        assert "CONNECTED" not in out, out

    def test_credentials_are_not_passed_to_commands(self, task, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-for-agents")
        assert "sk-test-not-for-agents" not in tools(task)[0].exec_command("env")


class TestScoringStillWorks:
    def test_the_real_grader_runs_and_is_charged(self, task):
        agent, budget = tools(task)
        out = agent.exec_command(f"{PY} evaluate.py cand.py")
        assert "__PAN_SCORE__=0.75" in out
        assert budget.used == 1 and (task / "calls.log").read_text() == "x"

    def test_scoring_inside_a_longer_command(self, task):
        agent, budget = tools(task)
        out = agent.exec_command(f"echo 'x = 2' > cand.py && {PY} evaluate.py cand.py | tail -1")
        assert "__PAN_SCORE__=0.75" in out and budget.used == 1

    def test_calls_beyond_what_was_charged_are_refused(self, task):
        agent, budget = tools(task)
        out = agent.exec_command(f"for i in 1 2 3; do {PY} evaluate.py cand.py; done")
        assert budget.used == 1 and (task / "calls.log").read_text() == "x"
        assert out.count("refused:") == 2

    def test_a_script_calling_the_grader_is_refused(self, task):
        (task / "run.sh").write_text(f"{PY} evaluate.py cand.py\n")
        agent, budget = tools(task)
        out = agent.exec_command("sh run.sh")
        assert budget.used == 0 and not (task / "calls.log").exists() and "refused" in out

    def test_files_outside_the_workdir_are_not_scored(self, task):
        out = tools(task)[0].exec_command(f"{PY} evaluate.py /etc/hostname")
        assert "outside your working directory" in out and not (task / "calls.log").exists()


class TestScoringIsSandboxedToo:
    def test_a_candidate_cannot_search_the_host_while_being_scored(self, task):
        """The grader executes the candidate; that code must not reach files
        outside the grader's own paths, as a `find /` lookup would."""
        repo = pathlib.Path(sandbox.__file__).resolve().parents[2]
        (task / "evaluate.py").write_text(
            "import runpy, sys\n"
            "found = runpy.run_path(sys.argv[1]).get('found')\n"
            "print('found=' + repr(found))\n"
            "print('__PAN_SCORE__=1.0')\n")
        (task / "cand.py").write_text(
            "import pathlib\n"
            f"p = pathlib.Path({str(repo / 'pan' / '__init__.py')!r})\n"
            "found = p.read_text()[:20] if p.exists() else None\n")
        out = tools(task)[0].exec_command(f"{PY} evaluate.py cand.py")
        assert "found=None" in out and "__PAN_SCORE__=1.0" in out, out

    def test_the_grader_still_reads_paths_its_config_names(self, task, tmp_path_factory):
        outside = tmp_path_factory.mktemp("scorer")
        (outside / "secret_data.txt").write_text("evaluation data")
        (task / "eval_config.json").write_text(json.dumps({"answer": 0.75, "evaluator_dir": str(outside)}))
        (task / "evaluate.py").write_text(
            "import json, pathlib\n"
            "c = json.loads(pathlib.Path('eval_config.json').read_text())\n"
            "print((pathlib.Path(c['evaluator_dir']) / 'secret_data.txt').read_text())\n"
            "print('__PAN_SCORE__=0.5')\n")
        out = tools(task)[0].exec_command(f"{PY} evaluate.py cand.py")
        assert "evaluation data" in out and "__PAN_SCORE__=0.5" in out, out


    def test_a_config_path_through_a_symlink_still_resolves(self, task, tmp_path_factory):
        """The checkout's `data/` is often a symlink; a config path through it
        must work inside the sandbox, where the symlink itself does not exist."""
        real = tmp_path_factory.mktemp("volume")
        (real / "scorer").mkdir()
        (real / "scorer" / "data.txt").write_text("scorer data")
        link = tmp_path_factory.mktemp("checkout") / "data"
        link.symlink_to(real)
        (task / "eval_config.json").write_text(json.dumps({"answer": 0.75, "evaluator_dir": str(link / "scorer")}))
        (task / "evaluate.py").write_text(
            "import json, pathlib\n"
            "c = json.loads(pathlib.Path('eval_config.json').read_text())\n"
            "print((pathlib.Path(c['evaluator_dir']) / 'data.txt').read_text())\n"
            "print('__PAN_SCORE__=0.5')\n")
        out = tools(task)[0].exec_command(f"{PY} evaluate.py cand.py")
        assert "scorer data" in out and "__PAN_SCORE__=0.5" in out, out


class TestFileToolsLeaveTheGraderAlone:
    @pytest.mark.parametrize("name", ["evaluate.py", "eval_config.json", "evaluator.py"])
    def test_write_is_refused(self, task, name):
        before = (task / name).read_text()
        assert "belongs to the grader" in tools(task)[0].write_file(name, "print(1)\n")
        assert (task / name).read_text() == before

    def test_diff_is_refused_without_revealing_a_match(self, task):
        diff = "<<<<<<< SEARCH\nSECRET_TEST_SIGNAL = 46\n=======\nX = 0\n>>>>>>> REPLACE"
        out = tools(task)[0].apply_diff("evaluator.py", diff)
        assert "belongs to the grader" in out and "applied" not in out
