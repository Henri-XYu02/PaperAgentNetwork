"""Post-run leaderboard checks (§11.6, §11.7).

Cases are drawn from the first real Team run, which produced a leaderboard that
looked entirely well-formed and credited its winning entry to a paper about
graph-theoretic set-indexers.
"""

from __future__ import annotations

import json

import pytest

from pan.orchestration.validate import _titles_agree, validate_leaderboard


def board(tmp_path, **overrides):
    data = {
        "task_id": "t1", "has_evaluator": True,
        "entries": [{
            "entry_id": "e1", "score": 1.84, "run_scores": [1.79, 1.84, 1.91],
            "approach_summary": "a", "mechanism": "b",
            "contributing_papers": [], "parent_entries": [], "artifact_path": "x/",
        }],
        "failures": [],
    }
    data.update(overrides)
    path = tmp_path / "leaderboard.json"
    path.write_text(json.dumps(data))
    return path


def kinds(problems):
    return {p.kind for p in problems}


class TestStructure:
    def test_a_sound_board_has_no_problems(self, tmp_path):
        assert validate_leaderboard(board(tmp_path), check_papers=False) == []

    def test_missing_file(self, tmp_path):
        assert kinds(validate_leaderboard(tmp_path / "nope.json")) == {"missing"}

    def test_invalid_json(self, tmp_path):
        path = tmp_path / "leaderboard.json"
        path.write_text("{not json")
        assert kinds(validate_leaderboard(path)) == {"invalid-json"}

    @pytest.mark.parametrize("field", ["approach_summary", "mechanism"])
    def test_entry_without_the_fields_that_make_it_reusable(self, tmp_path, field):
        entry = {"entry_id": "e1", "score": 1.0, "run_scores": [1, 1, 1],
                 "approach_summary": "a", "mechanism": "b", "contributing_papers": []}
        entry[field] = "  "
        problems = validate_leaderboard(board(tmp_path, entries=[entry]), check_papers=False)
        assert "entry-incomplete" in kinds(problems)

    def test_fewer_than_three_measurements(self, tmp_path):
        entry = {"entry_id": "e1", "score": 1.0, "run_scores": [1.0],
                 "approach_summary": "a", "mechanism": "b", "contributing_papers": []}
        problems = validate_leaderboard(board(tmp_path, entries=[entry]), check_papers=False)
        assert "too-few-runs" in kinds(problems)

    def test_score_that_is_not_the_median(self, tmp_path):
        entry = {"entry_id": "e1", "score": 1.91, "run_scores": [1.79, 1.84, 1.91],
                 "approach_summary": "a", "mechanism": "b", "contributing_papers": []}
        problems = validate_leaderboard(board(tmp_path, entries=[entry]), check_papers=False)
        assert "score-not-median" in kinds(problems)

    def test_failure_without_a_reason(self, tmp_path):
        path = board(tmp_path, failures=[{"paper_id": "p", "reason": ""}])
        assert "failure-without-reason" in kinds(validate_leaderboard(path, check_papers=False))

    def test_open_ended_entry_needs_a_confidence_level(self, tmp_path):
        entry = {"entry_id": "e1", "score": None, "approach_summary": "a",
                 "mechanism": "b", "contributing_papers": []}
        path = board(tmp_path, has_evaluator=False, entries=[entry])
        assert "confidence-missing" in kinds(validate_leaderboard(path, check_papers=False))

    def test_open_ended_entry_with_a_confidence_level_passes(self, tmp_path):
        entry = {"entry_id": "e1", "score": None, "confidence": "partial",
                 "approach_summary": "a", "mechanism": "b", "contributing_papers": []}
        path = board(tmp_path, has_evaluator=False, entries=[entry])
        assert validate_leaderboard(path, check_papers=False) == []


class TestPaperIdentity:
    def test_a_bare_id_is_itself_a_defect(self, tmp_path, monkeypatch):
        """The shape the confabulated-id run produced: nothing to check against.

        Being lenient here would return a clean bill of health for exactly the
        case this validator exists to catch.
        """
        entry = {"entry_id": "e1", "score": 1.0, "run_scores": [1, 1, 1],
                 "approach_summary": "a", "mechanism": "b",
                 "contributing_papers": ["1402.7020"]}
        monkeypatch.setattr(
            "pan.orchestration.validate.get_paper",
            lambda pid: type("P", (), {"title": "On Weak Integer Additive Set-Indexers"})(),
        )
        problems = validate_leaderboard(board(tmp_path, entries=[entry]))
        assert "paper-unverifiable" in kinds(problems)

    def test_misattributed_paper_is_caught(self, tmp_path, monkeypatch):
        """The real failure: 1402.7020 credited as a Bayesian optimisation paper."""
        entry = {"entry_id": "e1", "score": 1.0, "run_scores": [1, 1, 1],
                 "approach_summary": "a", "mechanism": "b",
                 "contributing_papers": [{
                     "paper_id": "1402.7020",
                     "title": "Practical Bayesian Optimization of Machine Learning Algorithms",
                 }]}
        monkeypatch.setattr(
            "pan.orchestration.validate.get_paper",
            lambda pid: type("P", (), {
                "title": "On Weak Integer Additive Set-Indexers of Certain Graph Classes"})(),
        )
        problems = validate_leaderboard(board(tmp_path, entries=[entry]))
        assert "paper-misattributed" in kinds(problems)

    def test_correct_attribution_passes(self, tmp_path, monkeypatch):
        entry = {"entry_id": "e1", "score": 1.0, "run_scores": [1, 1, 1],
                 "approach_summary": "a", "mechanism": "b",
                 "contributing_papers": [{
                     "paper_id": "1206.2944",
                     "title": "Practical Bayesian Optimization of ML Algorithms",
                 }]}
        monkeypatch.setattr(
            "pan.orchestration.validate.get_paper",
            lambda pid: type("P", (), {
                "title": "Practical Bayesian Optimization of Machine Learning Algorithms"})(),
        )
        assert validate_leaderboard(board(tmp_path, entries=[entry])) == []

    def test_unresolvable_id_is_reported(self, tmp_path, monkeypatch):
        from pan.corpus.alphaxiv import AlphaXivError

        def boom(pid):
            raise AlphaXivError("HTTP 404")

        entry = {"entry_id": "e1", "score": 1.0, "run_scores": [1, 1, 1],
                 "approach_summary": "a", "mechanism": "b",
                 "contributing_papers": [{"paper_id": "9999.99999", "title": "Nope"}]}
        monkeypatch.setattr("pan.orchestration.validate.get_paper", boom)
        assert "paper-unresolvable" in kinds(validate_leaderboard(board(tmp_path, entries=[entry])))


class TestTitleMatching:
    @pytest.mark.parametrize("claimed,actual,expected", [
        ("Practical Bayesian Optimization of ML Algorithms",
         "Practical Bayesian Optimization of Machine Learning Algorithms", True),
        ("A Tutorial on Derivative-Free Optimization",
         "On the field generated by the periods of a Drinfeld module", False),
        ("Evolution Strategies as a Scalable Alternative to RL",
         "Test for Radial Mixing of Stars in M31", False),
        ("FlashAttention", "FlashAttention: Fast and Memory-Efficient Exact Attention", True),
    ])
    def test_tolerates_reformatting_but_not_substitution(self, claimed, actual, expected):
        assert _titles_agree(claimed, actual) is expected
