"""Experiment scaffolding: task registry, banned substitutions, admission rules."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pan.experiments.tasks import TASKS, get_task


class TestTaskRegistry:
    def test_kernelbench_tasks_carry_the_lineage_rule(self):
        """Both ablation arms picked same-series papers; the counter is task-level."""
        for name in ("kb_attention", "kb_fusion"):
            assert "one paper per lineage" in get_task(name).description

    def test_unknown_task_is_rejected(self):
        with pytest.raises(SystemExit):
            get_task("nope")


class TestBannedSubstitutions:
    """The evaluator-level ban. Prompting alone demonstrably failed."""

    @pytest.mark.parametrize("source,expected", [
        ("import torch.nn.functional as F\ny = F.scaled_dot_product_attention(q,k,v)", True),
        ("from torch.nn.functional import scaled_dot_product_attention as sdpa\ny = sdpa(q,k,v)", True),
        ("# we do not call scaled_dot_product_attention here\ny = q @ k", False),
        ('s = "scaled_dot_product_attention"\ny = q @ k', False),
        ("y = tl.dot(q, k)", False),
    ])
    def test_detects_the_call_not_the_word(self, tmp_path, source, expected):
        """A mention in a comment or string is not a call; an alias is."""
        module = _load_evaluator(tmp_path, ["scaled_dot_product_attention"])
        path = tmp_path / "cand.py"
        path.write_text(source)
        assert (module.banned_symbol_used(str(path)) is not None) is expected


def _load_evaluator(tmp_path: Path, banned: list[str]):
    """Load the scorer with a config, skipping if torch is unavailable."""
    import importlib.util
    import json

    pytest.importorskip("torch")
    src = Path(__file__).resolve().parent.parent / "pan/experiments/kernelbench_eval.py"
    target = tmp_path / "kernelbench_eval.py"
    target.write_text(src.read_text())
    (tmp_path / "eval_config.json").write_text(
        json.dumps({"reference": "/dev/null", "banned_symbols": banned})
    )
    spec = importlib.util.spec_from_file_location("kbeval", target)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestKeywordRetrieval:
    """The NTT run's failure: topic ranking buries specialist literature."""

    def test_find_papers_returns_both_paths(self, monkeypatch):
        import pan.corpus.corpus_tools as srv

        monkeypatch.setattr(srv.alphaxiv, "gather_candidates", lambda topics, **kw: [])
        monkeypatch.setattr(srv.alphaxiv, "select_papers", lambda *a, **k: [])
        seen = {}

        def fake_search(query, limit=None):
            seen["query"] = query
            card = srv.alphaxiv.PaperCard(
                paper_id="2012.01968", title="Accelerating Number Theoretic Transformations",
                abstract="", topics=(), published=None, votes=None, visits=None,
                github_stars=None,
            )
            return [card]

        monkeypatch.setattr(srv.alphaxiv, "search", fake_search)
        result = srv._find_papers("optimize a number theoretic transform on GPU", ["cs.PF"])
        assert result["keyword_matches"][0]["paper_id"] == "2012.01968"
        assert "theoretic" in seen["query"]

    def test_explicit_keywords_win_over_the_derived_query(self, monkeypatch):
        import pan.corpus.corpus_tools as srv

        monkeypatch.setattr(srv.alphaxiv, "gather_candidates", lambda topics, **kw: [])
        monkeypatch.setattr(srv.alphaxiv, "select_papers", lambda *a, **k: [])
        seen = {}
        monkeypatch.setattr(srv.alphaxiv, "search",
                            lambda q, limit=None: seen.setdefault("q", q) and [] or [])
        srv._find_papers("anything at all", ["cs.PF"], keywords="Goldilocks NTT GPU")
        assert seen["q"] == "Goldilocks NTT GPU"

    def test_keyword_hits_do_not_duplicate_the_shortlist(self, monkeypatch):
        import pan.corpus.corpus_tools as srv

        card = srv.alphaxiv.PaperCard(
            paper_id="dup", title="T", abstract="", topics=("cs.PF",),
            published=None, votes=None, visits=None, github_stars=None,
        )
        scored = srv.alphaxiv.Scored(card=card, score=1.0, topic_score=1.0,
                                     term_score=1.0, shared_topics=("cs.PF",), matched_terms=())
        monkeypatch.setattr(srv.alphaxiv, "gather_candidates", lambda topics, **kw: [card])
        monkeypatch.setattr(srv.alphaxiv, "select_papers", lambda *a, **k: [scored])
        monkeypatch.setattr(srv.alphaxiv, "search", lambda q, limit=None: [card])
        result = srv._find_papers("t", ["cs.PF"])
        assert result["keyword_matches"] == []


class TestMeasurementRequirement:
    def test_autolab_needs_one_measurement_kernelbench_three(self):
        assert get_task("kb_gemm_reduce").min_runs == 3
        if "autolab_ntt" in TASKS:
            assert get_task("autolab_ntt").min_runs == 1

    def test_validator_honours_a_single_measurement_task(self, tmp_path):
        """AutoLab's harness medians internally; demanding three burns budget."""
        import json
        from pan.orchestration.validate import validate_leaderboard

        board = {
            "task_id": "t", "has_evaluator": True,
            "entries": [{"entry_id": "e1", "score": 0.4425, "run_scores": [0.4425],
                         "approach_summary": "a", "mechanism": "b",
                         "contributing_papers": []}],
            "failures": [],
        }
        path = tmp_path / "lb.json"
        path.write_text(json.dumps(board))
        assert validate_leaderboard(path, check_papers=False, min_runs=1) == []
        assert any(p.kind == "too-few-runs"
                   for p in validate_leaderboard(path, check_papers=False, min_runs=3))


class TestAntiAnchoringRule:
    def test_rule_forbids_titles_but_permits_subject_search(self):
        rules = get_task("kb_gemm_reduce").description
        assert "never by remembered title" in rules
        # The old wording banned pan_search_papers outright, which steered the
        # NTT run away from the only path that surfaces domain literature.
        assert "Do not pick papers from memory" not in rules
        assert "keyword_matches" in rules

    def test_deterministic_verifiers_require_one_measurement(self):
        """EinsteinArena scored the same file 2.926911594422234 three times.

        Requiring three cost a run its only valid candidate for no information.
        """
        assert get_task("ada_minmaxdist").min_runs == 1
        assert get_task("ada_circle_square").min_runs == 1
        assert "One evaluation is enough" in get_task("ada_minmaxdist").description


class TestAutolabCountMetricTasks:
    """AutoLab's count-scored tasks: reproducible on shared hardware.

    The four CUDA tasks are timed, so a neighbouring job moves the score (the
    same artifact scored 0.1708 and 0.1695 under contention). These two are
    scored by a *count* — comparators in a sorting network, rotations forced on
    a splay tree — so the same file always scores the same number.
    """

    @pytest.mark.parametrize("name", ["autolab_sorting", "autolab_splay"])
    def test_the_task_is_registered(self, name):
        assert name in TASKS, f"{name} needs scripts/calibrate_autolab.sh to have run"

    def test_the_baseline_artifact_scores_exactly_zero(self, tmp_path):
        """0.0 is the anchor for 'no better than the starting point'."""
        task = get_task("autolab_sorting")
        task.setup(tmp_path)
        out = subprocess.run([sys.executable, "evaluate.py", "solve.py"],
                             cwd=tmp_path, capture_output=True, text=True, timeout=900)
        assert float(re.search(r"__PAN_SCORE__=(\S+)", out.stdout).group(1)) == 0.0
        assert "measured 80" in out.stderr

    def test_the_splay_baseline_scores_exactly_zero(self, tmp_path):
        task = get_task("autolab_splay")
        task.setup(tmp_path)
        out = subprocess.run([sys.executable, "evaluate.py", "accesses.txt"],
                             cwd=tmp_path, capture_output=True, text=True, timeout=900)
        assert float(re.search(r"__PAN_SCORE__=(\S+)", out.stdout).group(1)) == 0.0
        assert "measured 48656" in out.stderr

    def test_scoring_is_deterministic(self, tmp_path):
        """The reason these tasks were chosen: no run-to-run noise at all."""
        task = get_task("autolab_sorting")
        task.setup(tmp_path)
        runs = [subprocess.run([sys.executable, "evaluate.py", "solve.py"], cwd=tmp_path,
                               capture_output=True, text=True, timeout=900).stdout
                for _ in range(3)]
        assert len(set(runs)) == 1, runs

    def test_a_broken_network_is_rejected_not_scored(self, tmp_path):
        """Correctness is exhaustive over 2^16 masks; a wrong network scores 0."""
        task = get_task("autolab_sorting")
        task.setup(tmp_path)
        (tmp_path / "bad.py").write_text(
            "def generate_network(n=16):\n    return [(0, 1)]\n")
        out = subprocess.run([sys.executable, "evaluate.py", "bad.py"],
                             cwd=tmp_path, capture_output=True, text=True, timeout=900)
        assert float(re.search(r"__PAN_SCORE__=(\S+)", out.stdout).group(1)) == 0.0
        assert "REJECTED" in out.stderr

    def test_the_pristine_harness_is_used_not_the_workdir_copy(self, tmp_path):
        """An agent editing main.py in the workdir must not affect scoring."""
        task = get_task("autolab_sorting")
        task.setup(tmp_path)
        (tmp_path / "main.py").write_text("print('comparators=1 result=ok')")
        out = subprocess.run([sys.executable, "evaluate.py", "solve.py"],
                             cwd=tmp_path, capture_output=True, text=True, timeout=900)
        assert "measured 80" in out.stderr, "the tampered harness was used"

    def test_both_directions_map_onto_the_same_anchors(self):
        """comparators are minimised, rotations maximised; 0.0 and 0.5 anchor both."""
        assert get_task("autolab_sorting").higher_is_better        # reward, always
        assert get_task("autolab_splay").higher_is_better

    def test_a_timed_tasks_pass_marker_pins_a_value(self, tmp_path):
        """A marker that is only a prefix proves nothing about correctness.

        `autolab_bvh`'s harness prints `checksum=<value>` whether the render was
        right or not, so testing for `checksum=` admitted a candidate that
        traced no rays at all (`hits=0`): it "ran" in 0.0019s and scored 0.7831,
        then stood as the run's bar and rejected every real improvement for the
        remaining 20 evaluations. That run's artifact truly scores 0.2847.
        """
        if "autolab_bvh" not in TASKS:
            pytest.skip("needs scripts/calibrate_autolab.sh to have run")
        get_task("autolab_bvh").setup(tmp_path)
        marker = json.loads((tmp_path / "eval_config.json").read_text())["pass_marker"]
        assert marker == "checksum=5259598270423092022", (
            "bvh must compare the checksum's value, not its presence")


class TestAdrsAdmissionThresholds:
    """A task's noise floor has to come from measuring it.

    Since 2026-09-13 the floor informs routing only; admission is the task's
    fixed gate (`pipeline.admission_threshold`), with no re-score. The history
    below is why the values are what they are.

    A blanket 1% rejected a 26.4427 on `adrs_prism` — better than anything that
    run admitted — as "under the admission threshold". Removing it entirely then
    let `adrs_eplb` admit a 7.7e-6 gain against 1.1e-5 of measured noise.
    """

    def test_deterministic_evaluators_have_no_noise_floor(self):
        for name in ("adrs_prism", "adrs_cloudcast"):
            if name in TASKS:
                assert get_task(name).noise_ratio == 0.0, name

    def test_stochastic_candidates_are_handled_by_confirmation_not_config(self):
        """`adrs_txn` admits stochastic candidates; neither knob was the cure.

        `noise_ratio=0.01` stopped lucky draws but also rejected a fixed-seed
        3571.43 measured three times identically (gain 25.3 under a 35.46 floor).
        `min_runs=3` medianed across *different* candidates (admitted 2793 where
        2898 was measured). Admission now re-scores the frozen artifact and uses
        the worse draw; that in-run re-score was itself removed on 2026-09-13
        (it biased PAN's search), and the task still needs neither knob.
        """
        if "adrs_txn" not in TASKS:
            pytest.skip("needs the ADRS benchmark")
        task = get_task("adrs_txn")
        assert task.noise_ratio == 0.0 and task.min_runs == 1

    def test_runtime_scored_tasks_clear_their_measured_spread(self):
        """The floor must sit above the spread actually observed, not below."""
        measured = {"adrs_eplb": 8.13e-5, "adrs_llm_sql": 3.88e-4}
        for name, spread in measured.items():
            if name in TASKS:
                assert get_task(name).noise_ratio > spread, (
                    f"{name} admits its own measurement noise as progress")


class TestHeadingQueries:
    """Scholar queries from the task's own headings.

    The fallback was one run-on of eight problem nouns, which OpenAlex full-text
    searches: `autolab_huffman` retrieved Lane Compression and *Robot
    Consciousness*, and its pool ended up with no paper on parallel Huffman
    decoding at all.
    """

    def test_a_descriptive_heading_becomes_the_query(self):
        from pan.corpus.corpus_tools import heading_queries
        assert heading_queries(get_task("autolab_huffman").description) == [
            "Canonical Huffman Decode -- CUDA"]

    def test_generic_headings_fall_through(self):
        """ada tasks head their sections "Problem"/"Scoring"; nothing to search."""
        from pan.corpus.corpus_tools import heading_queries
        assert heading_queries(get_task("ada_circle_square").description) == []

    def test_one_significant_word_is_not_a_query(self):
        from pan.corpus.corpus_tools import heading_queries
        assert heading_queries("## Your Goal\n\n## Where this sits\n") == []


class TestAutolabRewardRules:
    """Each AutoLab task's reward comes from its own `tests/test.sh`.

    `discover_sorting` scores linearly and caps at 1.0 on reaching the best
    known network; `adversarial_splay` and the CUDA tasks use a log stretch
    where the reference is 0.5 by construction. Applying the log rule to
    sorting reported 0.5 for the 60-comparator network — the result AutoLab
    scores 1.00 and that tops their public leaderboard.
    """

    def _reward(self, tmp_path, task_name, artifact, body):
        task = get_task(task_name)
        task.setup(tmp_path)
        (tmp_path / artifact).write_text(body) if body else None
        return task

    def test_sorting_uses_the_linear_rule(self, tmp_path):
        get_task("autolab_sorting").setup(tmp_path)
        config = json.loads((tmp_path / "eval_config.json").read_text())
        assert config["reward_rule"] == "linear"

    def test_splay_keeps_the_log_rule(self, tmp_path):
        get_task("autolab_splay").setup(tmp_path)
        config = json.loads((tmp_path / "eval_config.json").read_text())
        assert config["reward_rule"] == "log"

    def test_the_best_known_network_scores_one(self, tmp_path):
        """60 comparators is what AutoLab's leaderboard shows as 1.00."""
        get_task("autolab_sorting").setup(tmp_path)
        module = self._load(tmp_path)
        assert module.reward(60) == 1.0
        assert module.reward(80) == 0.0
        assert module.reward(70) == pytest.approx(0.5)

    def test_beating_the_best_known_is_still_capped_at_one(self, tmp_path):
        get_task("autolab_sorting").setup(tmp_path)
        assert self._load(tmp_path).reward(55) == 1.0

    def test_the_splay_reference_scores_one_half(self, tmp_path):
        get_task("autolab_splay").setup(tmp_path)
        module = self._load(tmp_path)
        assert module.reward(67008) == pytest.approx(0.5, abs=1e-4)
        assert module.reward(48656) == 0.0

    def _load(self, tmp_path):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            f"eval_{tmp_path.name}", tmp_path / "evaluate.py")
        module = importlib.util.module_from_spec(spec)
        cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            spec.loader.exec_module(module)
        finally:
            os.chdir(cwd)
        return module

    def test_compression_scores_zero_until_it_beats_the_baseline_by_five_percent(self, tmp_path):
        """AutoLab's test.sh gates at 4.75 bpb so a near-starter predictor earns nothing."""
        if "autolab_adaptive_compression" not in TASKS:
            pytest.skip("needs the adaptive_compression harness")
        get_task("autolab_adaptive_compression").setup(tmp_path)
        module = self._load(tmp_path)
        assert module.reward(4.8) == 0.0
        assert module.reward(4.7) > 0.0
        assert module.reward(3.8) == pytest.approx(0.5)

    def test_compression_keeps_the_hidden_data_generator_out_of_the_workdir(self, tmp_path):
        """With `datagen.py` and the seeds in reach, a predictor could regenerate
        the hidden sequences it is scored on."""
        if "autolab_adaptive_compression" not in TASKS:
            pytest.skip("needs the adaptive_compression harness")
        get_task("autolab_adaptive_compression").setup(tmp_path)
        for private in ("datagen.py", "hidden_seeds.txt", "make_hidden.py",
                        "evaluate_hidden.py", "predictor_host.py"):
            assert not (tmp_path / private).exists(), private
        assert (tmp_path / "data" / "visible" / "manifest.json").exists()

    def test_bit_flip_uses_its_test_sh_anchors_not_its_toml(self, tmp_path):
        """task.toml lists 95/40 (baseline and reference methods); test.sh rewards
        linearly from 81 flips to 1."""
        if "autolab_resnet_bit_flip" not in TASKS:
            pytest.skip("needs resnet_bit_flip's trained model.pth")
        get_task("autolab_resnet_bit_flip").setup(tmp_path)
        module = self._load(tmp_path)
        assert module.reward(81) == 0.0
        assert module.reward(1) == 1.0
        assert module.reward(41) == pytest.approx(0.5)

    def test_bit_flip_rejects_imports_outside_its_allowlist(self, tmp_path):
        if "autolab_resnet_bit_flip" not in TASKS:
            pytest.skip("needs resnet_bit_flip's trained model.pth")
        from pan.experiments.tasks import AUTOLAB_CACHE
        (tmp_path / "solve.py").write_text("import os\nimport torch\n")
        out = subprocess.run([sys.executable, str(AUTOLAB_CACHE / "resnet_bit_flip" / "check_imports.py"),
                              "solve.py"], cwd=tmp_path, capture_output=True, text=True)
        assert out.returncode == 1 and "os" in out.stdout

    def test_count_metric_rules_name_the_tasks_own_artifact(self):
        """They used to say `solve.cu`, `main.cu` and a Makefile on every task."""
        description = get_task("autolab_sorting").description
        assert "Only `solve.py` is yours" in description
        assert "solve.cu" not in description


class TestMetricPatternIsMultiline:
    """An anchored metric pattern must match the line, not the whole output.

    autolab_bvh's harness prints a checksum, then the median time on its own
    line. Without re.M the `^...$` pattern never matched: sixteen valid
    solutions scored 0.0 with "no metric emitted", and the run's recorded best
    (0.151175) is wrong — 0.151s is a reward of 0.333.
    """

    def test_a_metric_on_its_own_line_is_found(self, tmp_path):
        task = get_task("autolab_bvh")
        task.setup(tmp_path)
        module = self._load(tmp_path)
        output = "checksum=5259598270423092022\n0.159959\nrun 1: 0.165s\n"
        assert re.search(module.METRIC, output, re.M).group(1) == "0.159959"

    def test_the_reward_is_anchored_on_this_hosts_baseline(self, tmp_path):
        """The pristine baseline times 6.34 s here against AutoLab's 3.8 s.

        Against the foreign anchor the seed scored 0.0 and so did every candidate
        up to 1.67x faster than it. Rescaled, the seed is 0.0, the reference is
        0.5, and a real time shifts by a constant: 0.151 s was 0.3331, is 0.3860.
        """
        from pan.experiments.tasks import HOST_BASELINE_SECONDS

        get_task("autolab_bvh").setup(tmp_path)
        module = self._load(tmp_path)
        host = HOST_BASELINE_SECONDS["autolab_bvh"]
        assert module.reward(host) == pytest.approx(0.0, abs=1e-9)
        assert module.reward(0.030 * host / 3.8) == pytest.approx(0.5, abs=1e-9)
        assert module.reward(0.151) == pytest.approx(0.3860, abs=1e-3)

    def _load(self, tmp_path):
        import importlib.util
        import os

        spec = importlib.util.spec_from_file_location(
            f"ev_{tmp_path.name}", tmp_path / "evaluate.py")
        module = importlib.util.module_from_spec(spec)
        cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            spec.loader.exec_module(module)
        finally:
            os.chdir(cwd)
        return module


class TestScratchOnTheBigVolume:
    """AutoLab builds every candidate in a fresh temp dir — CUDA and C++
    objects. The default is `/tmp` on the root filesystem, which this host
    shares with other users and which has sat at 100% full, stopping a run
    mid-build for reasons unrelated to PAN. The evaluators are copied into a run
    as standalone `evaluate.py` and cannot be handed a path in code, so the
    redirect has to travel as `TMPDIR`.
    """

    def test_tempfile_and_subprocesses_land_on_the_scratch_volume(self, tmp_path, monkeypatch):
        import subprocess
        import sys
        import tempfile

        from pan.experiments.tasks import use_data_scratch

        monkeypatch.setenv("PAN_SCRATCH", str(tmp_path / "scratch"))
        scratch = use_data_scratch()
        assert scratch.is_dir()

        made = tempfile.mkdtemp()
        assert made.startswith(str(scratch)), "tempfile ignored the redirect"

        child = subprocess.run(
            [sys.executable, "-c", "import tempfile; print(tempfile.mkdtemp())"],
            capture_output=True, text=True, check=True).stdout.strip()
        assert child.startswith(str(scratch)), "a subprocess did not inherit TMPDIR"


class TestSignalOutputCoverage:
    """`signal_processing` computes every penalty over whatever array the
    candidate returns and truncates the reference to match, so returning fewer
    samples counts fewer slope reversals and scores higher — monotonically.
    Measured on PAN's own recorded best: 100% of the signal scores 0.6910, 34%
    scores 0.8101, 2% scores 0.8417. Two PAN results were recorded off this.
    """

    def _workdir(self, tmp_path):
        from pan.experiments.tasks import get_task
        task = get_task("ada_signal")
        task.setup(tmp_path)
        return tmp_path

    def test_the_task_asks_for_full_coverage(self, tmp_path):
        import json
        cfg = json.loads((self._workdir(tmp_path) / "eval_config.json").read_text())
        assert cfg["entry_point"] == "run_signal_processing"
        assert 0.9 <= cfg["min_output_coverage"] <= 1.0

    def test_a_truncating_candidate_is_rejected(self, tmp_path, monkeypatch):
        work = self._workdir(tmp_path)
        (work / "short.py").write_text(
            "import numpy as np\n"
            "def run_signal_processing(noisy_signal=None, window_size=20, **kw):\n"
            "    y = np.asarray(noisy_signal)[window_size - 1:]\n"
            "    return {'filtered_signal': y[:len(y) // 3]}\n")
        (work / "full.py").write_text(
            "import numpy as np\n"
            "def run_signal_processing(noisy_signal=None, window_size=20, **kw):\n"
            "    return {'filtered_signal': np.asarray(noisy_signal)[window_size - 1:]}\n")
        import subprocess
        import sys
        def score(name):
            return subprocess.run([sys.executable, "evaluate.py", name], cwd=work,
                                  capture_output=True, text=True)
        short, full = score("short.py"), score("full.py")
        assert "REJECTED" in short.stderr and "__PAN_SCORE__=0.0" in short.stdout
        assert "REJECTED" not in full.stderr, full.stderr[-300:]


class TestCandidateIsolation:
    """`adrs_eplb`'s v1 best opened the evaluator's own `expert-load.json`
    through `os.path.dirname(__file__)` and used the next window's load — the
    quantity the task exists to anticipate — for 0.2189 against an honest
    0.1436. Scoring ran in the run directory, beside every input.

    These assert the declaration and the copying rule. Running a task's `setup`
    here would copy a 234 MB trace per test.
    """

    def test_eplb_declares_no_algorithm_inputs(self):
        from pan.experiments.tasks import ADRS_ALGORITHM_INPUTS
        assert ADRS_ALGORITHM_INPUTS.get("eplb", []) == [], \
            "eplb's algorithm takes its load from the evaluator, not from disk"

    def test_cloudcast_keeps_the_inputs_its_seed_reads(self):
        from pan.experiments.tasks import ADRS_ALGORITHM_INPUTS
        assert "profiles" in ADRS_ALGORITHM_INPUTS["cloudcast"], \
            "the cloudcast seed itself reads profiles/cost.csv"

    def test_isolation_hides_undeclared_files_and_keeps_declared_ones(self, tmp_path):
        import importlib.util
        import json
        import shutil

        (tmp_path / "eval_config.json").write_text(
            json.dumps({"metric_key": "m", "algorithm_inputs": ["profiles"]}))
        (tmp_path / "secret-trace.json").write_text('{"answer": 1}')
        (tmp_path / "profiles").mkdir()
        (tmp_path / "profiles" / "cost.csv").write_text("a,b\n1,2\n")
        (tmp_path / "cand.py").write_text("x = 1\n")
        shutil.copy("pan/experiments/adaevolve_eval.py", tmp_path / "evaluate.py")

        spec = importlib.util.spec_from_file_location(
            f"ev_iso_{tmp_path.name}", tmp_path / "evaluate.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        scored = module.isolate(tmp_path / "cand.py")
        beside = {p.name for p in scored.parent.iterdir()}
        assert "cand.py" in beside
        assert "profiles" in beside, "a declared input was not carried over"
        assert "secret-trace.json" not in beside, "undeclared task data is reachable"

    def test_adrs_setup_keeps_the_scorer_out_of_the_workdir(self, tmp_path):
        """Replicate-2 `adrs_eplb` read `expert-load.json` in its working directory,
        computed the future windows' answers offline and embedded them: 0.2219
        against an honest 0.1469. Only PAN's agents can read files at all."""
        if "adrs_prism" not in TASKS:
            pytest.skip("needs the ADRS benchmark")
        get_task("adrs_prism").setup(tmp_path)
        assert sorted(p.name for p in tmp_path.iterdir()) == [
            "eval_config.json", "evaluate.py", "initial_program.py"]
        scorer = Path(json.loads((tmp_path / "eval_config.json").read_text())["evaluator_dir"])
        assert (scorer / "evaluator.py").is_file() and (scorer / "wrapper.py").is_file()
        assert tmp_path not in scorer.parents
        assert not os.access(scorer / "evaluator.py", os.W_OK), "the scorer copy is writable"

    def test_isolation_takes_declared_inputs_from_the_scorer(self, tmp_path):
        import importlib.util
        import shutil

        scorer = tmp_path / "scorer"
        (scorer / "profiles").mkdir(parents=True)
        (scorer / "profiles" / "cost.csv").write_text("a,b\n1,2\n")
        work = tmp_path / "work"
        work.mkdir()
        (work / "eval_config.json").write_text(json.dumps(
            {"metric_key": "m", "algorithm_inputs": ["profiles"], "evaluator_dir": str(scorer)}))
        (work / "cand.py").write_text("x = 1\n")
        shutil.copy("pan/experiments/adaevolve_eval.py", work / "evaluate.py")
        spec = importlib.util.spec_from_file_location(f"ev_sc_{tmp_path.name}", work / "evaluate.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        scored = module.isolate(work / "cand.py")
        assert (scored.parent / "profiles" / "cost.csv").is_file()


class TestShinkaMarkers:
    """Shinka's EVOLVE-BLOCK markers must be comments in the artifact's syntax."""

    def _comment_for(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "shinka_bridge", Path(__file__).resolve().parent.parent / "scripts/shinka_bridge.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.comment_for

    def test_a_c_seed_opening_with_include_gets_slashes(self, tmp_path):
        """`# EVOLVE-BLOCK-START` is a preprocessor error: replicate-3
        `autolab_levenshtein` built none of its 20 programs."""
        seed = tmp_path / "solve.c"
        seed.write_text('#include "solve.h"\n')
        assert self._comment_for()(seed, "cpp") == "//"

    def test_python_uses_hash_and_data_formats_read_the_seed(self, tmp_path):
        comment_for = self._comment_for()
        py = tmp_path / "solve.py"
        py.write_text("import math\n")
        assert comment_for(py, "python") == "#"
        circuit = tmp_path / "circuit.txt"
        circuit.write_text("; a circuit\nCNOT 0 1\n")
        assert comment_for(circuit, "json") == ";"
