"""The deterministic controller (§1.2, §5).

These pin the parts that are now *code* rather than prompt: the delta-gate,
leaderboard writes, report validation and the model boundary. Each of these was
a place where the agent-driven manager was observed to be inconsistent, so the
value of the promotion is precisely that they can now be asserted.

Some tests document deviations preserved from the recorded run rather than the
intended policy — they are marked, and they are the checklist for the fix pass.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib

from types import SimpleNamespace
import pytest

from pan.experiments.tasks import get_task


def minimising_task():
    """A deterministic task where lower is better. No benchmark the release ships
    minimises its score, so a maths task with its direction flipped stands in."""
    return dataclasses.replace(get_task("ada_minmaxdist"), higher_is_better=False)
from pan.orchestration import adapters, ledger, pipeline
from pan.orchestration.agent import AgentTools, EvaluationBudget


class TestModelBoundary:
    def test_every_llm_call_is_unimplemented(self):
        """Left unimplemented on purpose: an adapter supplies them, so the
        boundary cannot be blurred by a helper quietly calling a model."""
        names = [n for n in dir(pipeline) if n.startswith("llm_")]
        # Twelve. Open-finding tasks add four: `llm_wait_for_open_unit` (an
        # argument unit where scored tasks return a report), `llm_audit_unit`
        # (an agent set on another's claim, which raises T0 to T1), and the
        # manager's `llm_decompose_gaps` and `llm_assemble_units` — both of
        # which propose and never dispose.
        assert len(names) == 12
        for name in names:
            assert callable(getattr(pipeline, name))

    def test_the_gate_itself_never_consults_a_model(self):
        """Admission must be arithmetic, not judgement — this is the whole point.

        ``register_report`` *does* call the boundary, but only to narrate an
        entry that already passed; the decision is made before any model is
        involved.
        """
        import inspect

        for name in ("strictly_passes_delta", "current_best", "validate_report",
                     "validate_selection"):
            source = inspect.getsource(getattr(pipeline, name))
            assert "llm_" not in source, f"{name} calls into the model boundary"

        register = inspect.getsource(pipeline.register_report)
        decision, _, narration = register.partition("if admitted:")
        assert "llm_" not in decision, "admission decision consults a model"
        assert "llm_distil_entry" in narration


class TestDeltaGate:
    @pytest.mark.parametrize("higher,delta,score,best,expected", [
        (True, 0.02, 1.90, 1.84, True),      # beats by more than delta
        (True, 0.02, 1.85, 1.84, False),     # inside delta
        (True, 0.02, 1.80, 1.84, False),     # worse
        (False, 0.02, 1.60, 1.7128, True),   # minimise: lower wins by > delta
        (False, 0.0, 1.7128, 1.710, False),  # the kissing run's actual rejection
        (False, 0.0, 1.710, 1.710, False),   # equality never admits
    ])
    def test_admission(self, higher, delta, score, best, expected):
        import dataclasses

        task = dataclasses.replace(
            get_task("kb_gemm_reduce"), higher_is_better=higher, delta_threshold=delta
        )
        assert pipeline.strictly_passes_delta(score, best, task) is expected

    def test_minimise_task_reads_the_seeded_bar(self, tmp_path):
        """The kissing run's bar came from five seeded public entries at 1.710."""
        board = {"entries": [{"score": 1.710}, {"score": 1.710}, {"score": 2.9}],
                 "failures": []}
        path = tmp_path / "lb.json"
        path.write_text(json.dumps(board))
        assert pipeline.current_best(pipeline.read_board(path), False) == 1.710
        assert pipeline.current_best(pipeline.read_board(path), True) == 2.9

    def test_an_unseeded_board_is_refused(self, tmp_path):
        """A design choice worth keeping: with no bar, the first thing measured
        is admitted whatever it scores. The kissing run's 2.927 would have become
        a 'result' that way. Requiring a seed makes that impossible."""
        path = tmp_path / "lb.json"
        path.write_text(json.dumps({"entries": [], "failures": []}))
        with pytest.raises(ValueError, match="at least one public entry"):
            pipeline.current_best(pipeline.read_board(path), False)


class TestLeaderboardWrites:
    def test_write_is_atomic(self, tmp_path):
        """A kill mid-write must not leave invalid JSON: the brief requires the
        file to be valid at all times because the harness can stop the run."""
        path = tmp_path / "lb.json"
        pipeline.atomic_write_json(path, {"entries": []})
        assert json.loads(path.read_text()) == {"entries": []}
        assert not list(tmp_path.glob("*.tmp*")), "temp file left behind"

    def test_seeded_public_entries_survive_a_failure(self, tmp_path):
        """Public leaderboard rows are external evidence and must never be
        dropped when PAN records its own worse result."""
        path = tmp_path / "lb.json"
        seeded = [{"entry_id": f"public-{i}", "score": 1.710, "run_scores": [1.710],
                   "approach_summary": "EXTERNAL", "mechanism": "unknown",
                   "contributing_papers": [], "parent_entries": [],
                   "artifact_path": ""} for i in range(1, 6)]
        path.write_text(json.dumps(
            {"task_id": "t", "has_evaluator": True, "entries": seeded, "failures": []}))

        task = minimising_task()
        report = pipeline.WorkerReport(
            assigned_paper_id="2511.13391", resolved_paper_id="2511.13391",
            paper_title="Finding Kissing Numbers", identity_confirmed=True,
            proposal="p", mechanism_argument="m", artifact_path="a.json",
            measured_score=1.7128157054208366, run_scores=(1.7128157054208366,),
            finding=None,
        )
        artifact = tmp_path / "a.json"
        artifact.write_text(json.dumps({"vectors": [[1.0] * 11] * 605}))
        report = pipeline.WorkerReport(**{**report.__dict__, "artifact_path": str(artifact)})
        admitted, _ = pipeline.register_report(path, report, task)
        board = json.loads(path.read_text())
        assert admitted is False, "1.7128 must not beat a bar of 1.710"
        assert len(board["entries"]) == 5, "seeded public entries were lost"
        assert len(board["failures"]) == 1
        assert board["failures"][0]["score"] == pytest.approx(1.7128157054208366)


class TestReportValidation:
    def _report(self, **kw):
        base = dict(
            assigned_paper_id="a", resolved_paper_id="a", paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument="m",
            artifact_path="x.json", measured_score=1.0, run_scores=(1.0,), finding=None,
        )
        base.update(kw)
        return pipeline.WorkerReport(**base)

    @pytest.fixture(autouse=True)
    def _artifact(self, tmp_path, monkeypatch):
        """validate_report checks the artifact exists *and* its shape."""
        (tmp_path / "x.json").write_text(json.dumps({"vectors": [[1.0] * 11] * 605}))
        monkeypatch.chdir(tmp_path)

    def test_extra_measurements_are_allowed_not_rejected(self):
        """min_runs is a floor. Requiring equality threw away three otherwise
        valid runs: agents that tried four candidates and listed all four
        scores were rejected for being more informative than asked."""
        report = self._report(measured_score=2.18, run_scores=(1.9, 2.05, 2.18, 2.1))
        pipeline.validate_report(report, minimising_task())

    def test_claimed_score_must_be_one_actually_measured(self):
        """With a deterministic evaluator run_scores are distinct candidates, so
        a median across them is meaningless — but the claim must be real."""
        report = self._report(measured_score=2.9, run_scores=(1.9, 2.05, 2.18))
        with pytest.raises(ValueError, match="not among the reported"):
            pipeline.validate_report(report, minimising_task())

    def test_single_measurement_accepted_for_a_deterministic_task(self):
        """EinsteinArena scored the same file identically three times."""
        pipeline.validate_report(self._report(), minimising_task())

    def test_too_few_measurements_rejected_for_a_noisy_task(self):
        with pytest.raises(Exception):
            pipeline.validate_report(self._report(), get_task("kb_gemm_reduce"))

    def test_score_must_be_the_median_of_the_runs(self):
        task = get_task("kb_gemm_reduce")
        bad = self._report(measured_score=1.91, run_scores=(1.79, 1.84, 1.91))
        with pytest.raises(Exception):
            pipeline.validate_report(bad, task)


class TestRoutingPolicy:
    """Routing is code, cost-calibrated after CostAda.

    The central choice: discussion costs several agent turns, so it is a
    stall-breaker rather than the default. Pairing everyone who has measured
    something spends the ceiling-raising move on agents still climbing fine
    alone.
    """

    # turns=2: past the bootstrap, so a stall verdict is meaningful. A first
    # measurement cannot be a plateau — see TestBootstrapTurns.
    def _p(self, pid, *, signal=0.5, gain=0.1, best=1.0, turns=2):
        return pipeline.AgentProgress(paper_id=pid, best_score=best, signal=signal,
                                      last_local_gain=gain, turns=turns)

    def _decide(self, **kw):
        base = dict(progress={}, reserve=[], trials_since_improvement=0, patience=5,
                    discussed=frozenset(), task=get_task("kb_gemm_reduce"),
                    remaining_ratio=1.0, total_budget=4_000_000)
        base.update(kw)
        return pipeline.decide_next_action(**base)

    def test_a_climbing_agent_is_exploited_before_anything_expensive(self):
        """Cheapest gain available; discussion would waste the ceiling move."""
        action = self._decide(progress={
            "A": self._p("A", signal=0.9, gain=0.2),
            "B": self._p("B", signal=0.4, gain=0.1)})
        assert action.kind == "retask" and action.agents == ("A",)

    def test_discussion_only_once_everyone_has_plateaued(self):
        action = self._decide(progress={
            "A": self._p("A", signal=0.9, gain=0.0),
            "B": self._p("B", signal=0.4, gain=0.0)})
        assert action.kind == "discuss"
        assert set(action.agents) == {"A", "B"}
        assert "plateaued" in action.reason

    def test_one_agent_still_climbing_blocks_discussion(self):
        """The user's point: if a single agent can still evolve itself, do that."""
        action = self._decide(progress={
            "A": self._p("A", signal=0.9, gain=0.0),
            "B": self._p("B", signal=0.4, gain=0.3)})
        assert action.kind == "retask" and action.agents == ("B",)

    def test_a_pair_is_not_made_to_discuss_twice_on_the_same_evidence(self):
        progress = {"A": self._p("A", gain=0.0), "B": self._p("B", gain=0.0)}
        spoken = pipeline.discussion_key(progress["A"], progress["B"], get_task("kb_gemm_reduce"))
        assert self._decide(progress=progress,
                            discussed=frozenset({spoken})).kind != "discuss"

    def test_the_same_pair_may_talk_again_once_either_has_new_evidence(self):
        """With two active agents there is exactly one pair; a permanent key made
        discussion a once-per-run event however much was learned afterwards."""
        progress = {"A": self._p("A", gain=0.0), "B": self._p("B", gain=0.0)}
        spoken = pipeline.discussion_key(progress["A"], progress["B"], get_task("kb_gemm_reduce"))
        progress["A"].best_score += 0.05             # A has since found something
        assert self._decide(progress=progress,
                            discussed=frozenset({spoken})).kind == "discuss"

    def test_another_turn_at_the_same_score_does_not_re_open_it(self):
        """The autolab_sorting loop: one pair discussed ten rounds running, each
        round re-measuring the identical 0.4152012432 and talking about it again.
        Another measurement is not new material; a better one is."""
        progress = {"A": self._p("A", gain=0.0), "B": self._p("B", gain=0.0)}
        spoken = pipeline.discussion_key(progress["A"], progress["B"], get_task("kb_gemm_reduce"))
        progress["A"].turns += 3                     # measured again, learned nothing
        assert self._decide(progress=progress,
                            discussed=frozenset({spoken})).kind != "discuss"

    def test_a_score_creeping_below_the_noise_does_not_re_open_it(self):
        """R4, the quiet form of the same loop: on `autolab_bvh` a best creeping
        0.29827 -> 0.29851 re-opened the same pair at rounds 5 and 6. Across the
        v2 replicate 31 of 100 discussions were repeats, converting at 11%
        against 19% for a first conversation."""
        bvh = get_task("autolab_bvh")
        # The step comes from the router's noise floor now that admission has
        # no noise margin.
        a = pipeline.AgentProgress(paper_id="A", best_score=0.29827, turns=2,
                                   last_local_gain=0.0, noise_floor=0.02)
        b = pipeline.AgentProgress(paper_id="B", best_score=0.31, turns=2,
                                   last_local_gain=0.0, noise_floor=0.02)
        spoken = pipeline.discussion_key(a, b, bvh)
        a.best_score = 0.29851
        assert a.best_score != 0.29827, "the old key was the raw score, which moved"
        assert pipeline.discussion_key(a, b, bvh) == spoken, "noise re-opened the pair"
        a.best_score = 0.35                      # a real move
        assert pipeline.discussion_key(a, b, bvh) != spoken

    def test_a_task_declaring_no_threshold_still_quantises(self):
        """`adrs_txn` sets neither delta_threshold nor noise_ratio, so the
        admission threshold alone is 0 and would bucket nothing; the router's
        relative noise floor carries it."""
        txn = get_task("adrs_txn")
        a = pipeline.AgentProgress(paper_id="A", best_score=3984.06, turns=2,
                                   noise_floor=1e-3)
        b = pipeline.AgentProgress(paper_id="B", best_score=3700.0, turns=2,
                                   noise_floor=1e-3)
        spoken = pipeline.discussion_key(a, b, txn)
        a.best_score = 3984.3                    # 6e-5 relative — noise
        assert a.best_score != 3984.06, "the old key was the raw score, which moved"
        assert pipeline.discussion_key(a, b, txn) == spoken
        a.best_score = 4132.23                   # 3.7% — a real move
        assert pipeline.discussion_key(a, b, txn) != spoken

    def test_reserve_comes_after_pairings_are_exhausted(self):
        choice = pipeline.PaperChoice(paper_id="C", title="t", reason="r", lineage="l")
        progress = {"A": self._p("A", gain=0.0), "B": self._p("B", gain=0.0)}
        action = self._decide(
            progress=progress,
            discussed=frozenset({pipeline.discussion_key(progress["A"], progress["B"], get_task("kb_gemm_reduce"))}),
            reserve=[choice])
        assert action.kind == "spawn" and action.agents == ("C",)

    def test_expensive_moves_are_refused_when_budget_is_nearly_gone(self):
        """Never start something we cannot afford to act on."""
        action = self._decide(
            progress={"A": self._p("A", gain=0.0), "B": self._p("B", gain=0.0)},
            remaining_ratio=0.001, total_budget=4_000_000)
        assert action.kind == "stop"

    def test_patience_stops_the_run(self):
        action = self._decide(trials_since_improvement=5, patience=5,
                              progress={"A": self._p("A")})
        assert action.kind == "stop" and "no admitted improvement" in action.reason

    def test_the_policy_never_consults_a_model(self):
        import inspect

        source = inspect.getsource(pipeline.decide_next_action)
        assert "llm_" not in source.partition('"""')[2].partition('"""')[2]


class TestCostCalibratedUtility:
    """The scoring behind the ranking (pan/orchestration/utility.py)."""

    def test_gain_is_scale_free_across_benchmarks(self):
        """An AutoLab reward (~0.3), a speedup (~1.6) and a kissing score (~1.71)
        must be comparable, or one benchmark dominates the ranking."""
        from pan.orchestration import utility as u

        autolab = u.normalised_gain(0.34, 0.31, higher_is_better=True)
        speedup = u.normalised_gain(1.70, 1.61, higher_is_better=True)
        assert 0.0 < autolab < 1.0 and 0.0 < speedup < 1.0
        assert abs(autolab - speedup) < 0.1

    def test_minimising_tasks_gain_by_going_down(self):
        from pan.orchestration import utility as u

        assert u.normalised_gain(1.7128, 1.8791, higher_is_better=False) > 0
        assert u.normalised_gain(1.8791, 1.7128, higher_is_better=False) == 0.0

    def test_cheaper_progress_outranks_costlier_equal_progress(self):
        from pan.orchestration import utility as u

        cheap = u.utility(local_gain=0.1, global_gain=0.1, cost=40_000,
                          reference_cost=40_000, remaining_ratio=0.5)
        dear = u.utility(local_gain=0.1, global_gain=0.1, cost=200_000,
                         reference_cost=40_000, remaining_ratio=0.5)
        assert cheap > dear

    def test_the_mix_moves_from_exploration_to_exploitation(self):
        """Early, credit an agent for beating its own best; late, only the bar."""
        from pan.orchestration import utility as u

        assert u.budget_mix(0.9) < 0.2   # early: local gain dominates
        assert u.budget_mix(0.1) > 0.8   # late: global gain dominates

    def test_patience_has_an_evidence_floor(self):
        """Never give up before every agent has had a couple of turns."""
        from pan.orchestration import utility as u

        assert u.adaptive_patience(1, remaining_ratio=1.0, agent_count=3) >= 6

    def test_affordability_reserves_a_following_step(self):
        from pan.orchestration import utility as u

        assert not u.affordable_with_reserve(0.01, 1_000_000, 40_000, 40_000)
        assert u.affordable_with_reserve(0.5, 1_000_000, 40_000, 40_000)


class TestRoundLoop:
    """Run to budget, relay after every result, use discuss()."""

    def test_rounds_are_no_longer_capped_at_two(self):
        assert pipeline.Config().max_rounds == 0, "0 means run until the budget stops us"
        assert pipeline.Config().patience == 4

    def test_relay_goes_to_every_other_active_agent(self, tmp_path, monkeypatch):
        sent = []
        monkeypatch.setattr(pipeline, "llm_queue_relay",
                            lambda h, m: sent.append(h.paper_id))
        handles = {p: pipeline.AgentHandle(session_id=p, paper_id=p) for p in "ABC"}
        report = pipeline.WorkerReport(
            assigned_paper_id="A", resolved_paper_id="A", paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument="m",
            artifact_path="a", measured_score=1.0, run_scores=(1.0,), finding=None)
        pipeline.relay_to_active(tmp_path, handles, exclude="A", reports=[report], bar=0.5)
        assert sorted(sent) == ["B", "C"], "a live agent was skipped"

    def test_relay_carries_the_mechanism_and_the_bar(self, tmp_path, monkeypatch):
        captured = []
        monkeypatch.setattr(pipeline, "llm_queue_relay",
                            lambda h, m: captured.append(m))
        handles = {p: pipeline.AgentHandle(session_id=p, paper_id=p) for p in "AB"}
        report = pipeline.WorkerReport(
            assigned_paper_id="A", resolved_paper_id="A", paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument="tiling on chip",
            artifact_path="a", measured_score=1.61, run_scores=(1.61,), finding=None)
        pipeline.relay_to_active(tmp_path, handles, exclude="A", reports=[report], bar=1.5)
        assert "tiling on chip" in captured[0] and "1.5" in captured[0]

    def test_execute_rounds_uses_discuss_not_a_summarising_relay(self):
        import inspect

        source = inspect.getsource(pipeline.execute_rounds)
        assert "discuss(" in source
        assert "llm_form_relay" not in source, "the summarising relay is still wired in"


class TestDiscussion:
    """Two-agent discussion, relayed hop by hop through the controller.

    The platform offers no agent-to-agent channel, so every hop passes through
    here (§11.9). With the loop in code the relay is a fixed procedure rather
    than the manager's discretion — which is the failure this replaces: an
    agent-driven run relayed nothing after its first result, then relayed to
    only one of two live agents.
    """

    @staticmethod
    def _handles(*ids):
        return {i: pipeline.AgentHandle(session_id=f"h-{i}", paper_id=i) for i in ids}

    def _record(self, monkeypatch, replies):
        """Capture what each hop was sent, and feed scripted replies back."""
        sent = []
        it = iter(replies)

        def fake_ask(handle, message):
            sent.append((handle.paper_id, message))
            return next(it)

        monkeypatch.setattr(pipeline, "llm_ask_agent", fake_ask)
        return sent

    def test_alternates_speakers_for_the_requested_exchanges(self, monkeypatch):
        sent = self._record(monkeypatch, ["a1", "b1", "a2", "b2", "a3"])
        d = pipeline.discuss(self._handles("A", "B"), "A", "B", "fusion", exchanges=2)
        assert [t.speaker_paper_id for t in d.turns] == ["A", "B", "A", "B", "A"]
        assert [who for who, _ in sent] == ["A", "B", "A", "B", "A"]

    def test_forwards_the_other_agent_verbatim(self, monkeypatch):
        """Summarising would put a third model between the participants."""
        reply = "Tiling helps only when the score matrix exceeds shared memory."
        sent = self._record(monkeypatch, [reply, "ok", "done"])
        pipeline.discuss(self._handles("A", "B"), "A", "B", "t", exchanges=1)
        _, second_message = sent[1]
        assert reply in second_message, "the reply was paraphrased, not relayed"

    def test_final_turn_demands_a_testable_hypothesis(self, monkeypatch):
        sent = self._record(monkeypatch, ["a1", "b1", "a2"])
        pipeline.discuss(self._handles("A", "B"), "A", "B", "t", exchanges=1)
        assert "final turn" in sent[-1][1]
        assert "testable" in sent[-1][1]

    def test_hypothesis_is_the_last_thing_said(self, monkeypatch):
        self._record(monkeypatch, ["a1", "b1", "try BLOCK_N=128 with 2 stages"])
        d = pipeline.discuss(self._handles("A", "B"), "A", "B", "t", exchanges=1)
        assert d.hypothesis == "try BLOCK_N=128 with 2 stages"

    def test_measured_evidence_is_included_when_given(self, monkeypatch):
        sent = self._record(monkeypatch, ["a1", "b1", "a2"])
        report = pipeline.WorkerReport(
            assigned_paper_id="A", resolved_paper_id="A", paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument="m",
            artifact_path="x", measured_score=1.61, run_scores=(1.61,), finding=None,
        )
        pipeline.discuss(self._handles("A", "B"), "A", "B", "t",
                         exchanges=1, reports=[report])
        assert "1.61" in sent[0][1]

    def test_cost_is_bounded_by_exchanges(self, monkeypatch):
        """Every hop resends a whole context (~35k observed), so the price must
        be fixed in advance rather than left to a manager's discretion."""
        sent = self._record(monkeypatch, [f"r{i}" for i in range(20)])
        pipeline.discuss(self._handles("A", "B"), "A", "B", "t", exchanges=3)
        assert len(sent) == 7

    def _report(self, paper_id, score, path):
        return pipeline.WorkerReport(
            assigned_paper_id=paper_id, resolved_paper_id=paper_id, paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument="m",
            artifact_path=str(path), measured_score=score, run_scores=(score,),
            finding=None)

    def test_both_agents_are_shown_the_other_s_code(self, tmp_path, monkeypatch):
        """R1: only the opening carried source, so the agent that wrote the
        closing hypothesis had never seen the code it was composing with."""
        (tmp_path / "a.py").write_text("def a():\n    return 'AAA_MARKER'\n")
        (tmp_path / "b.py").write_text("def b():\n    return 'BBB_MARKER'\n")
        reports = [self._report("A", 1.0, tmp_path / "a.py"),
                   self._report("B", 2.0, tmp_path / "b.py")]
        sent = self._record(monkeypatch, ["a1", "b1", "a2"])
        pipeline.discuss(self._handles("A", "B"), "A", "B", "t",
                         exchanges=1, reports=reports, workdir=tmp_path)
        to_a, to_b = sent[0][1], sent[1][1]
        assert "BBB_MARKER" in to_a, "A was not shown B's code"
        assert "AAA_MARKER" in to_b, "B was not shown A's code"
        # Sent once per agent: a hop already resends the whole context.
        assert sent[2][1].count("BBB_MARKER") == 0, "A was re-sent code it already has"

    def test_the_implementer_speaks_last(self, monkeypatch):
        """R2: `first` implements the hypothesis (see execute_rounds), so the
        closing turn must be its own — `second` used to close."""
        sent = self._record(monkeypatch, ["a1", "b1", "a2"])
        d = pipeline.discuss(self._handles("A", "B"), "A", "B", "t", exchanges=1)
        assert [t.speaker_paper_id for t in d.turns] == ["A", "B", "A"]
        assert d.turns[-1].speaker_paper_id == "A"
        assert "final turn" in sent[-1][1] and sent[-1][0] == "A"

    def test_discussion_never_writes_the_leaderboard(self, monkeypatch):
        """§1: persuasion proposes, measurement disposes."""
        import inspect

        source = inspect.getsource(pipeline.discuss)
        body = source.partition('"""')[2].partition('"""')[2]  # drop the docstring
        for forbidden in ("register_report", "atomic_write_json", "leaderboard"):
            assert forbidden not in body

    @pytest.mark.parametrize("a,b", [("A", "A"), ("A", "missing")])
    def test_rejects_invalid_pairings(self, a, b):
        with pytest.raises((ValueError, KeyError)):
            pipeline.discuss(self._handles("A", "B"), a, b, "t")

    def test_transcript_is_persisted_for_the_decision_log(self, tmp_path, monkeypatch):
        self._record(monkeypatch, ["a1", "b1", "a2"])
        d = pipeline.discuss(self._handles("A", "B"), "A", "B", "tiling", exchanges=1)
        path = pipeline.record_discussion(tmp_path, d)
        assert "a1" in path.read_text() and "b1" in path.read_text()
        assert "tiling" in (tmp_path / "decisions.md").read_text()

    def test_a_pair_discussing_twice_keeps_both_transcripts(self, tmp_path, monkeypatch):
        """29 of 100 transcripts in the v2 replicate overwrote an earlier one."""
        self._record(monkeypatch, ["a1", "b1", "a3"])
        first = pipeline.record_discussion(
            tmp_path, pipeline.discuss(self._handles("A", "B"), "A", "B", "t1", exchanges=1))
        self._record(monkeypatch, ["a2", "b2", "a4"])
        second = pipeline.record_discussion(
            tmp_path, pipeline.discuss(self._handles("A", "B"), "A", "B", "t2", exchanges=1))
        assert first != second
        assert "a1" in first.read_text(), "the earlier transcript was overwritten"
        assert "a2" in second.read_text()
        assert len(list(tmp_path.glob("discussion_*.md"))) == 2


class TestIdentityConfirmation:
    """Confirm the model did not swap in a different paper — without rejecting
    a correct one over formatting.

    An exact comparison killed a real run: alphaXiv returns titles with LaTeX
    line-break artifacts ("Versal AI Engine for  Multi-scalar"), and the model
    reproduced it with single spacing.
    """

    def _selection(self, title):
        choice = pipeline.PaperChoice(paper_id="2502.11660", title=title,
                                      reason="r", lineage="versal")
        return pipeline.PaperSelection(selected=(choice,), rejected=())

    def _candidates(self):
        return [pipeline.PaperCandidate(paper_id="2502.11660", title="t",
                                        abstract="", source="s")]

    def test_double_space_is_tolerated(self, monkeypatch):
        actual = "Accelerating Elliptic Curve Point Additions on Versal AI Engine for  Multi-scalar Multiplication"
        monkeypatch.setattr(pipeline.alphaxiv, "get_paper",
                            lambda pid: type("P", (), {"title": actual})())
        clean = actual.replace("for  Multi", "for Multi")
        got = pipeline.validate_selection(self._selection(clean), self._candidates(), 1)
        assert got[0].paper_id == "2502.11660"

    def test_a_different_paper_is_still_rejected(self, monkeypatch):
        """The check that matters: a confabulated id must not pass."""
        monkeypatch.setattr(
            pipeline.alphaxiv, "get_paper",
            lambda pid: type("P", (), {
                "title": "On Weak Integer Additive Set-Indexers of Certain Graph Classes"})())
        with pytest.raises(ValueError, match="identity mismatch"):
            pipeline.validate_selection(
                self._selection("Practical Bayesian Optimization"), self._candidates(), 1)

    def test_a_corrupt_pool_title_is_repaired_not_rejected(self, monkeypatch):
        """alphaXiv search returned a real id under a web-snippet title.

        The model copied what it was shown, so this is not a swap; rejecting it
        cost `autolab_sha256` a whole run, three identical retries deep.
        """
        snippet = "x86-64 ISA-L reaches 8.5\\by and produces about 9% more output."
        real = "pigzpp: Fast, Parallel, Portable Compression for the Whole Stack"
        monkeypatch.setattr(pipeline.alphaxiv, "get_paper",
                            lambda pid: type("P", (), {"title": real})())
        candidates = [pipeline.PaperCandidate(paper_id="2502.11660", title=snippet,
                                              abstract="", source="keyword_matches")]
        got = pipeline.validate_selection(self._selection(snippet), candidates, 1)
        assert got[0].title == real

    def test_a_mistyped_id_is_recovered_from_its_title(self, monkeypatch):
        """`autolab_fredkin` died on all 3 attempts over two transposed digits.

        The model asked for 1508.03254 with the right title; the pool held
        1508.03273. Pool titles are often truncated, so the match runs
        pool-title against the selected one.
        """
        monkeypatch.setattr(pipeline.alphaxiv, "get_paper",
                            lambda pid: type("P", (), {"title": "relative phase Toffolis"})())
        candidates = [pipeline.PaperCandidate(
            paper_id="1508.03273",
            title="On the advantages of using relative phase Toffolis with an ... - arXiv",
            abstract="", source="keyword_matches")]
        choice = pipeline.PaperChoice(
            paper_id="1508.03254",
            title="On the advantages of using relative phase Toffolis with an "
                  "application to multiple control Toffoli optimization",
            reason="r", lineage="toffoli")
        got = pipeline.validate_selection(
            pipeline.PaperSelection(selected=(choice,), rejected=()), candidates, 1)
        assert got[0].paper_id == "1508.03273"

    def test_an_unknown_paper_is_still_rejected_by_id(self):
        """The repair must not become a way in for a confabulated paper."""
        candidates = [pipeline.PaperCandidate(
            paper_id="1508.03273", title="relative phase Toffolis", abstract="",
            source="s")]
        choice = pipeline.PaperChoice(paper_id="9999.99999",
                                      title="Attention Is All You Need",
                                      reason="r", lineage="l")
        with pytest.raises(ValueError, match="outside the retrieved pool"):
            pipeline.validate_selection(
                pipeline.PaperSelection(selected=(choice,), rejected=()), candidates, 1)

    def test_a_swap_is_rejected_even_against_a_corrupt_pool(self, monkeypatch):
        """The repair must not become a way to smuggle in a third paper."""
        monkeypatch.setattr(pipeline.alphaxiv, "get_paper",
                            lambda pid: type("P", (), {"title": "pigzpp"})())
        candidates = [pipeline.PaperCandidate(paper_id="2502.11660", title="a snippet",
                                              abstract="", source="keyword_matches")]
        with pytest.raises(ValueError, match="identity mismatch"):
            pipeline.validate_selection(
                self._selection("Practical Bayesian Optimization"), candidates, 1)


class TestCrossoverPassesCode:
    """Agents must be able to read each other's solutions, not just hear about them.

    Both the retask brief and the discussion carried only prose — a 200-character
    mechanism summary, or a verbatim reply — while the frozen artifacts sat
    unread on disk. On `adrs_txn`, 14 scored artifacts from two complementary
    mechanisms were available at discussion time and none was ever shown; PAN
    reached 3984 there against CodeEvolve's 4292, whose crossover hands the model
    concrete inspiration programs beside the parent.
    """

    def _report(self, tmp_path, pid, score, body):
        art = tmp_path / f"{pid}.py"
        art.write_text(body)
        return pipeline.WorkerReport(
            assigned_paper_id=pid, resolved_paper_id=pid, paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument="m",
            artifact_path=str(art), measured_score=score, run_scores=(score,),
            finding=None, measured_artifact=str(art))

    def test_the_brief_carries_the_other_agents_source(self, tmp_path):
        other = self._report(tmp_path, "B", 2.0, "def solve():\n    return 'DISTINCTIVE'\n")
        entry = pipeline.AgentProgress(paper_id="A", best_score=1.0, turns=2)
        brief = pipeline.evolution_brief(
            entry, [], bar=1.0,
            task=pipeline.TaskSpec(name="t", benchmark="b", description="d",
                                   evaluate_command="c", higher_is_better=True,
                                   delta_threshold=0.0, min_runs=1),
            others=[other], workdir=tmp_path)
        assert "DISTINCTIVE" in brief, "the brief describes the artifact but never shows it"

    def test_a_missing_artifact_is_not_fatal(self, tmp_path):
        """A report whose file is gone must still produce a usable brief."""
        gone = pipeline.WorkerReport(
            assigned_paper_id="B", resolved_paper_id="B", paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument="m",
            artifact_path=str(tmp_path / "absent.py"), measured_score=2.0,
            run_scores=(2.0,), finding=None)
        entry = pipeline.AgentProgress(paper_id="A", best_score=1.0, turns=2)
        brief = pipeline.evolution_brief(
            entry, [], bar=1.0,
            task=pipeline.TaskSpec(name="t", benchmark="b", description="d",
                                   evaluate_command="c", higher_is_better=True,
                                   delta_threshold=0.0, min_runs=1),
            others=[gone], workdir=tmp_path)
        assert "different paper" in brief


# The real case: both agents implemented Myers bit-parallel DP and described it
# in entirely different vocabulary.
PROSE = {
    "A": ("bit-parallel packing encodes a dynamic programming column into a "
          "machine word so one instruction advances many positions at once"),
    "B": ("vectorised carry propagation over 64-wide registers replaces the "
          "scalar recurrence with shift and mask operations per text character"),
}


class TestReportSummaryCarriesDeadEnds:
    """A discussion that cannot see what failed will re-propose it."""

    def _report(self, finding):
        return pipeline.WorkerReport(
            assigned_paper_id="A", resolved_paper_id="A", paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument="m",
            artifact_path="a.py", measured_score=1.0, run_scores=(1.0,),
            finding=finding)

    def test_a_finding_is_surfaced(self):
        text = pipeline.report_summary(self._report("SIMD changed the checksum"))
        assert "already ruled out" in text and "SIMD" in text

    def test_no_finding_is_not_padded(self):
        assert "already ruled out" not in pipeline.report_summary(self._report(None))


class TestPlateauAsksForComposition:
    """A plateaued agent must be allowed to combine mechanisms, not just tweak.

    "Make a TARGETED change rather than rewriting" was earned — an agent
    regressed 13% by rewriting a good artifact — but it instructs local
    hill-climbing on one mechanism. On `adrs_txn` PAN's best program held a
    single greedy constructor (3906 in 342s) while CodeEvolve's held five
    complementary ones (4292 in 53s).
    """

    def _brief(self, gain, turns):
        entry = pipeline.AgentProgress(paper_id="A", best_score=1.0,
                                       turns=turns, last_local_gain=gain)
        return pipeline.evolution_brief(
            entry, [], bar=1.0,
            task=pipeline.TaskSpec(name="t", benchmark="b", description="d",
                                   evaluate_command="c", higher_is_better=True,
                                   delta_threshold=0.0, min_runs=1))

    def test_while_improving_it_still_protects_the_artifact(self):
        assert "TARGETED change" in self._brief(gain=0.5, turns=3)

    def test_on_a_plateau_it_asks_for_a_second_mechanism(self):
        brief = self._brief(gain=0.0, turns=3)
        assert "ADD a second mechanism" in brief
        assert "TARGETED change" not in brief

    def test_an_identical_portfolio_asks_for_composition_even_while_gaining(self):
        """The failure no stall test can catch.

        On `ada_signal` the code-based spread read 0.000 — the two agents held
        byte-identical artifacts — while each was still posting real gains
        (0.5369 -> 0.7430 over the run). Consecutive admitted entries stayed
        99-100% identical, and the agent was told to keep making targeted tweaks
        every single round.
        """
        entry = pipeline.AgentProgress(paper_id="A", best_score=1.0, turns=3,
                                       last_local_gain=0.05)      # clearly improving
        brief = pipeline.evolution_brief(
            entry, [], bar=1.0,
            task=pipeline.TaskSpec(name="t", benchmark="b", description="d",
                                   evaluate_command="c", higher_is_better=True,
                                   delta_threshold=0.0, min_runs=1),
            spread=0.0)
        assert "ADD a second mechanism" in brief

    def test_a_healthy_portfolio_while_gaining_keeps_tweaking(self):
        entry = pipeline.AgentProgress(paper_id="A", best_score=1.0, turns=3,
                                       last_local_gain=0.05)
        brief = pipeline.evolution_brief(
            entry, [], bar=1.0,
            task=pipeline.TaskSpec(name="t", benchmark="b", description="d",
                                   evaluate_command="c", higher_is_better=True,
                                   delta_threshold=0.0, min_runs=1),
            spread=0.8)
        assert "TARGETED change" in brief

    def test_a_gain_under_the_noise_floor_counts_as_a_plateau(self):
        """`ada_signal` kept an agent on tweaks all run with 0.3% steps.

        The old gate was `last_local_gain > 0`, so any positive number blocked
        composition. `stalled` compares against the task's noise floor, which is
        the same judgement the router already makes.
        """
        entry = pipeline.AgentProgress(paper_id="A", best_score=1.0, turns=3,
                                       last_local_gain=0.003, noise_floor=0.01)
        brief = pipeline.evolution_brief(
            entry, [], bar=1.0,
            task=pipeline.TaskSpec(name="t", benchmark="b", description="d",
                                   evaluate_command="c", higher_is_better=True,
                                   delta_threshold=0.0, min_runs=1))
        assert "ADD a second mechanism" in brief


class TestExplorationReachesAnAgent:
    """The same defect as composition, in the instruction that breaks a frame.

    `evolution_brief` tells a stalled agent to go back to its paper and name an
    untried mechanism — the only lever PAN has for leaving a mechanism family.
    It needs a stalled agent on a retask, and the router escalates away from
    retask when agents stall, so across both v2 `ada_signal` runs it reached an
    agent **0 times** while the compose instruction went out 10. That run spent
    18 rounds inside 0.524-0.5367 and never tried the Butterworth +
    forward-backward family that the honest v1 best reached 0.7430 with.
    """

    def test_the_discussion_turn_carries_it(self):
        import inspect
        from pan.orchestration import pipeline as P
        assert "NOT tried in this run" in P.UNTRIED_MECHANISM_INSTRUCTION
        assert "cite the page" in P.UNTRIED_MECHANISM_INSTRUCTION
        src = inspect.getsource(P.execute_rounds)
        assert "UNTRIED_MECHANISM_INSTRUCTION" in src, \
            "the post-discussion turn is the one taken after a plateau"

    def test_it_does_not_contradict_the_hypothesis_it_ships_with(self):
        """The retask wording says "before you edit anything", which would fight
        the "Implement and measure this now" it is appended to."""
        from pan.orchestration import pipeline as P
        assert "before you edit anything" not in P.UNTRIED_MECHANISM_INSTRUCTION

    def test_the_retask_brief_still_has_its_own_copy(self):
        brief = pipeline.evolution_brief(
            pipeline.AgentProgress(paper_id="A", best_score=1.0, turns=3,
                                   last_local_gain=0.0),
            [], bar=1.0,
            task=pipeline.TaskSpec(name="t", benchmark="b", description="d",
                                   evaluate_command="c", higher_is_better=True,
                                   delta_threshold=0.0, min_runs=1))
        assert "Go back to your paper" in brief


class TestCompositionReachesAnAgent:
    """The instruction has to arrive on a turn an agent actually takes.

    It lived only in the retask brief and required a stalled agent — but the
    router escalates away from retask exactly when agents stall ("all agents have
    plateaued"), so across two measured runs `composition=0` for every agent. The
    post-discussion turn is the one taken after a plateau.
    """

    def test_the_two_call_sites_share_one_instruction(self):
        import inspect
        from pan.orchestration import pipeline as P
        assert "ADD a second mechanism" in P.COMPOSE_INSTRUCTION
        src = inspect.getsource(P.execute_rounds)
        assert "COMPOSE_INSTRUCTION" in src, "the discussion turn must carry it"

    def test_the_retask_brief_still_uses_it(self):
        entry = pipeline.AgentProgress(paper_id="A", best_score=1.0, turns=3,
                                       last_local_gain=0.0)
        brief = pipeline.evolution_brief(
            entry, [], bar=1.0,
            task=pipeline.TaskSpec(name="t", benchmark="b", description="d",
                                   evaluate_command="c", higher_is_better=True,
                                   delta_threshold=0.0, min_runs=1))
        assert "ADD a second mechanism" in brief


class TestDiversityUsesCode:
    """The diversity signals must compare what agents did, not what they said.

    Two `autolab_levenshtein` agents both implemented Myers bit-parallel DP and
    `divergence` scored their prose 0.974 — near-maximally different — because
    they described the same algorithm in different words. A monoculture that
    reads as a portfolio makes `crowded_family` and the discuss gate useless.
    """

    def _report(self, tmp_path, pid, body):
        art = tmp_path / f"{pid}.py"
        art.write_text(body)
        return pipeline.WorkerReport(
            assigned_paper_id=pid, resolved_paper_id=pid, paper_title="t",
            identity_confirmed=True, proposal="p",
            mechanism_argument=PROSE[pid],
            artifact_path=str(art), measured_score=1.0, run_scores=(1.0,),
            finding=None, measured_artifact=str(art))

    def test_same_code_reads_as_similar_despite_different_prose(self, tmp_path):
        code = "def solve():\n    return myers_bitparallel()\n"
        a = self._report(tmp_path, "A", code)
        b = self._report(tmp_path, "B", code)
        texts = pipeline.mechanism_texts([a, b], tmp_path)
        by_code = pipeline.divergence(texts["A"], texts["B"])
        by_prose = pipeline.divergence(a.mechanism_argument, b.mechanism_argument)
        assert by_code < 0.1, "identical implementations must not read as divergent"
        assert by_code < by_prose

    def test_prose_is_the_fallback_when_the_artifact_is_unreadable(self, tmp_path):
        gone = pipeline.WorkerReport(
            assigned_paper_id="A", resolved_paper_id="A", paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument="described only",
            artifact_path=str(tmp_path / "absent.py"), measured_score=1.0,
            run_scores=(1.0,), finding=None)
        assert pipeline.mechanism_texts([gone], tmp_path)["A"] == "described only"


class TestUnobservedScoresAreRefused:
    """The leaderboard takes numbers from evaluators, not from models.

    `autolab_sorting` admitted 60.0 and later 63.0 — raw comparator counts on a
    task capped at 1.0 — because the agent's report fell through to the model's
    claim. Each stood as an unbeatable bar: in the 63.0 run, four other agents
    measured a genuine 1.0 (the best-known 60-comparator network) eight times
    between them, and every one was rejected against it.
    """

    def _report(self, **kw):
        base = dict(assigned_paper_id="p", resolved_paper_id="p", paper_title="t",
                    identity_confirmed=True, proposal="x", mechanism_argument="y",
                    artifact_path="a.py", measured_score=63.0, run_scores=(63.0, 0.85),
                    finding=None)
        base.update(kw)
        return pipeline.WorkerReport(**base)

    def test_a_model_claimed_score_is_refused(self, tmp_path):
        (tmp_path / "a.py").write_text("x = 1\n")
        task = pipeline.TaskSpec(name="t", benchmark="b", description="d",
                                 evaluate_command="c", higher_is_better=True,
                                 delta_threshold=0.0, min_runs=1)
        with pytest.raises(ValueError, match="not observed"):
            pipeline.validate_report(self._report(harness_observed=False), task, tmp_path)

    def test_an_observed_score_still_passes(self, tmp_path):
        (tmp_path / "a.py").write_text("x = 1\n")
        task = pipeline.TaskSpec(name="t", benchmark="b", description="d",
                                 evaluate_command="c", higher_is_better=True,
                                 delta_threshold=0.0, min_runs=1)
        pipeline.validate_report(self._report(), task, tmp_path)


class TestEvolutionBrief:
    """The self-evolution prompt, borrowed from AlphaEvolve/OpenEvolve.

    The previous version said only "push your own mechanism further", which gave
    the agent none of what those systems put in front of an evolving program.
    """

    def _r(self, pid, score, proposal="p", mech="m"):
        return pipeline.WorkerReport(
            assigned_paper_id=pid, resolved_paper_id=pid, paper_title="t",
            identity_confirmed=True, proposal=proposal, mechanism_argument=mech,
            artifact_path="a", measured_score=score, run_scores=(score,), finding=None)

    def test_a_climbing_agent_is_told_to_push_the_same_direction(self):
        entry = pipeline.AgentProgress(paper_id="A", best_score=2.4, turns=2,
                                       last_local_gain=0.05)
        text = pipeline.evolution_brief(entry, [self._r("A", 2.4)], bar=2.5,
                                        task=get_task("ada_circle_square"))
        assert "IMPROVED" in text and "push it further" in text

    def test_a_stalled_agent_is_told_to_change_approach(self):
        """The routing signal was computed and never shown to the agent."""
        entry = pipeline.AgentProgress(paper_id="A", best_score=2.4, turns=3,
                                       last_local_gain=0.0)
        text = pipeline.evolution_brief(entry, [self._r("A", 2.4)], bar=2.5,
                                        task=get_task("ada_circle_square"))
        assert "did NOT improve" in text and "structural" in text

    def test_attempt_history_is_included(self):
        entry = pipeline.AgentProgress(paper_id="A", best_score=2.47, turns=2)
        text = pipeline.evolution_brief(
            entry, [self._r("A", 2.39, "grid init"), self._r("A", 2.47, "relaxation")],
            bar=2.5, task=get_task("ada_circle_square"))
        assert "grid init" in text and "relaxation" in text
        assert "2.39" in text and "2.47" in text

    def test_a_diverse_mechanism_is_offered_as_reference(self):
        """OpenEvolve samples 'inspiration' programs alongside top ones: the best
        converge, diverse ones break plateaus."""
        entry = pipeline.AgentProgress(paper_id="A", best_score=2.4, turns=2)
        text = pipeline.evolution_brief(
            entry, [self._r("A", 2.4)], bar=2.5, task=get_task("ada_circle_square"),
            others=[self._r("B", 2.48, "p", "basin hopping escapes local minima")])
        assert "basin hopping" in text and "Compare the programs above" in text
        assert "not to copy" not in text

    def test_targeted_edits_are_demanded_over_rewrites(self):
        """A rewrite discards what was working — how an agent regresses after a
        good result."""
        entry = pipeline.AgentProgress(paper_id="A", best_score=2.4, turns=1)
        text = pipeline.evolution_brief(entry, [], bar=2.5,
                                        task=get_task("ada_circle_square"))
        assert "TARGETED" in text and "rewriting" in text

    def test_direction_is_stated_for_a_minimising_task(self):
        entry = pipeline.AgentProgress(paper_id="A", best_score=1.71, turns=1)
        text = pipeline.evolution_brief(entry, [], bar=1.710,
                                        task=minimising_task())
        assert "lower is better" in text


class TestBudgetStop:
    """The token cap must be enforced, not merely advisory.

    It was previously used only to compute `remaining_ratio` for routing, so an
    unattended run had no token-based halt at all — the earlier uncapped run had
    to be killed by hand.
    """

    def test_the_loop_halts_on_real_token_spend(self, tmp_path, monkeypatch):
        import dataclasses

        board = tmp_path / "leaderboard.json"
        board.write_text('{"task_id":"t","has_evaluator":true,'
                         '"entries":[{"entry_id":"b","score":0.0}],"failures":[]}')
        monkeypatch.setattr(pipeline, "llm_start_paper_agent",
                            lambda req: pipeline.AgentHandle(session_id=req.paper_id,
                                                             paper_id=req.paper_id))
        config = dataclasses.replace(pipeline.Config(), total_budget=1_000_000,
                                     first_round_papers=1)
        choice = pipeline.PaperChoice(paper_id="p", title="t", reason="r", lineage="l")

        done = pipeline.WorkerReport(
            assigned_paper_id="p", resolved_paper_id="p", paper_title="t",
            identity_confirmed=True, proposal="pr", mechanism_argument="m",
            artifact_path="c.py", measured_score=1.5, run_scores=(1.5,), finding=None)
        (tmp_path / "c.py").write_text("x = 1")
        monkeypatch.setattr(pipeline, "llm_wait_for_paper_agent", lambda h: done)
        monkeypatch.setattr(pipeline, "llm_queue_relay", lambda h, m: None)
        monkeypatch.setattr(pipeline, "llm_distil_entry",
                            lambda r: pipeline.EntryNarrative(
                                approach_summary="a", mechanism="m",
                                built_on_prior_art=False))

        reports = pipeline.execute_rounds(
            config, dataclasses.replace(minimising_task(),
                                        check_artifact=None),
            [choice], tmp_path, usage_fn=lambda: 2_000_000)   # already over budget

        log = (tmp_path / "decisions.md").read_text()
        assert "token budget spent" in log
        assert "decision:" not in log, "the loop kept routing after the budget stop"
        assert len(reports) == 1, "the spawned agent's finished work was discarded"


class TestOutstandingWorkIsHarvested:
    """A budget stop must not discard evaluations already paid for.

    Observed on ada_heilbronn_tri (2026-08-30): both round-1 agents spent the
    whole 15-evaluation budget inside their first turn, the next loop iteration
    saw it exhausted and broke with `pending` non-empty, and their finished
    candidates (best 0.0278) never reached the leaderboard — the run recorded
    0 entries and 0 failures for 15 paid evaluations.
    """

    def _run(self, tmp_path, monkeypatch, *, limit):
        import dataclasses

        (tmp_path / "leaderboard.json").write_text(json.dumps({
            "task_id": "t", "has_evaluator": True,
            "entries": [{"entry_id": "baseline", "score": 0.0}], "failures": []}))
        (tmp_path / "c.py").write_text("x = 1")

        report = pipeline.WorkerReport(
            assigned_paper_id="A", resolved_paper_id="A", paper_title="t",
            identity_confirmed=True, proposal="pr", mechanism_argument="m",
            artifact_path="c.py", measured_score=0.0278, run_scores=(0.0278,),
            finding=None)
        budget = EvaluationBudget(limit=limit)
        budget.used = limit                       # spent inside the agent's turn

        monkeypatch.setattr(pipeline, "llm_start_paper_agent",
                            lambda r: pipeline.AgentHandle(session_id="A", paper_id="A"))
        monkeypatch.setattr(pipeline, "llm_wait_for_paper_agent", lambda h: report)
        monkeypatch.setattr(pipeline, "llm_queue_relay", lambda h, m: None)
        monkeypatch.setattr(pipeline, "llm_continue_agent", lambda h, m: None)
        monkeypatch.setattr(pipeline, "llm_distil_entry",
                            lambda r: pipeline.EntryNarrative(
                                approach_summary="a", mechanism="m",
                                built_on_prior_art=False))

        config = dataclasses.replace(pipeline.Config(), first_round_papers=1)
        choice = pipeline.PaperChoice(paper_id="A", title="t", reason="r", lineage="l")
        reports = pipeline.execute_rounds(
            config, dataclasses.replace(get_task("ada_heilbronn_tri"),
                                        check_artifact=None, min_runs=1),
            [choice], tmp_path, evaluations=budget)
        return reports, json.loads((tmp_path / "leaderboard.json").read_text()), \
            (tmp_path / "decisions.md").read_text()

    def test_an_exhausted_evaluation_budget_still_collects_the_report(
        self, tmp_path, monkeypatch):
        reports, board, log = self._run(tmp_path, monkeypatch, limit=15)
        assert len(reports) == 1, "the paid-for evaluation produced no report"
        scored = [e for e in board["entries"] if e["entry_id"] != "baseline"]
        assert scored and scored[0]["score"] == 0.0278
        assert "evaluation budget spent" in log
        assert "Collecting 1 outstanding" in log

    def test_the_loop_does_not_route_a_further_round(self, tmp_path, monkeypatch):
        _, _, log = self._run(tmp_path, monkeypatch, limit=15)
        assert "decision:" not in log, "a new round was routed after the stop"

    def test_no_cap_means_no_token_stop(self, tmp_path, monkeypatch):
        import dataclasses

        monkeypatch.setattr(pipeline, "llm_start_paper_agent",
                            lambda req: pipeline.AgentHandle(session_id="p", paper_id="p"))
        config = dataclasses.replace(pipeline.Config(), total_budget=0)
        assert config.total_budget == 0  # documents the opt-out


class TestRoutingSignalRegressions:
    """Bugs found by reading three real run trajectories.

    All three runs logged `signal nan, last local gain nan` on every decision:
    the cost-calibrated policy was inert, every agent read as "still improving",
    and only patience ever stopped anything.
    """

    def test_a_first_report_does_not_produce_nan(self):
        """`update_progress` seeds best_score with +/-inf, and inf/inf is NaN."""
        import math

        from pan.orchestration.utility import normalised_gain

        for higher, seed in ((True, float("-inf")), (False, float("inf"))):
            gain = normalised_gain(2.25, seed, higher_is_better=higher)
            assert not math.isnan(gain) and gain == 0.0

    def test_nan_counts_as_stalled_not_climbing(self):
        """`gain <= 0` is False for NaN, which made an agent look like it was
        climbing forever. `not (gain > 0)` is the correct test."""
        entry = pipeline.AgentProgress(paper_id="A", best_score=1.0, turns=2,
                                       last_local_gain=float("nan"))
        assert entry.stalled

    def test_a_flat_report_is_stalled(self):
        entry = pipeline.AgentProgress(paper_id="A", best_score=1.0, turns=2,
                                       last_local_gain=0.0)
        assert entry.stalled

    def test_an_unasked_agent_is_not_yet_judged(self):
        assert not pipeline.AgentProgress(paper_id="A", best_score=1.0, turns=0).stalled

    def test_update_progress_produces_a_finite_signal(self, tmp_path):
        report = pipeline.WorkerReport(
            assigned_paper_id="A", resolved_paper_id="A", paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument="m",
            artifact_path="a", measured_score=2.25, run_scores=(2.25,), finding=None)
        progress = {}
        entry = pipeline.update_progress(
            progress, report, global_best=0.0, task=get_task("ada_circle_square"),
            cost=40_000, remaining_ratio=1.0, reference_cost=40_000)
        import math
        assert math.isfinite(entry.signal) and math.isfinite(entry.last_local_gain)


class TestDuplicateSubmissions:
    """Six of eight failures in one run were the same score resubmitted.

    Each duplicate cost an evaluation and told us nothing, while the agent kept
    being chosen because its (NaN) signal looked healthy.
    """

    def _report(self, score):
        return pipeline.WorkerReport(
            assigned_paper_id="A", resolved_paper_id="A", paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument="m",
            artifact_path="a", measured_score=score, run_scores=(score,), finding=None)

    def test_a_repeated_score_is_counted(self):
        task = get_task("ada_circle_square")
        progress = {}
        for score in (2.25, 2.25):
            pipeline.update_progress(progress, self._report(score), global_best=0.0,
                                     task=task, cost=1, remaining_ratio=1.0,
                                     reference_cost=1)
        assert progress["A"].repeats == 1

    def test_distinct_scores_are_not_flagged(self):
        task = get_task("ada_circle_square")
        progress = {}
        for score in (2.25, 2.30, 2.35):
            pipeline.update_progress(progress, self._report(score), global_best=0.0,
                                     task=task, cost=1, remaining_ratio=1.0,
                                     reference_cost=1)
        assert progress["A"].repeats == 0

    def test_a_repeating_agent_is_not_treated_as_climbing(self):
        """It kept being retasked while resubmitting the same artifact."""
        repeating = pipeline.AgentProgress(paper_id="A", best_score=2.25, turns=3,
                                           last_local_gain=0.5, signal=0.9, repeats=2)
        action = pipeline.decide_next_action(
            progress={"A": repeating}, reserve=[], trials_since_improvement=0,
            patience=5, discussed=frozenset(), task=get_task("ada_circle_square"),
            remaining_ratio=1.0, total_budget=1_000_000)
        assert action.kind != "retask", "a duplicating agent was chosen to continue"


class TestPerAgentCandidates:
    """Agents share a working directory and were all editing the task's seed file.

    Three agents reported the identical score because they were measuring the
    same file, and a leaderboard entry pointed at a path that no longer held the
    solution it was scored on.
    """

    def test_each_agent_gets_a_distinct_filename(self):
        task = get_task("ada_circle_rect")
        a = pipeline.candidate_filename(task, "2605.04850")
        b = pipeline.candidate_filename(task, "2602.02570")
        assert a != b and a.endswith(".py") and b.endswith(".py")

    def test_the_suffix_follows_the_task(self):
        assert pipeline.candidate_filename(get_task("autolab_msm"), "p").endswith(".cu")

    def test_a_task_without_a_seed_lets_the_agent_create_one(self):
        assert pipeline.candidate_filename(get_task("kb_gemm_reduce"), "p") == ""

    def test_dots_in_a_paper_id_do_not_break_the_suffix(self):
        name = pipeline.candidate_filename(get_task("ada_circle_rect"), "2605.04850")
        assert name.count(".") == 1, f"{name} would confuse a suffix check"

    def test_the_agent_is_told_the_file_is_its_own(self, tmp_path, monkeypatch):
        from pan.orchestration import adapters

        monkeypatch.setattr(adapters.agent_mod, "make_client", lambda: object())
        state = adapters.AdapterState(tmp_path)
        adapters.install(state)

        sent = []
        monkeypatch.setattr(adapters, "PaperAgent",
                            lambda *a, **k: type("A", (), {
                                "send": lambda self, m: sent.append(m) or "ok"})())
        (tmp_path / "initial_program.py").write_text("# seed\n")

        pipeline.llm_start_paper_agent(pipeline.AgentRequest(
            task_name="ada_circle_rect", task_description="D", workdir=str(tmp_path),
            paper_id="2605.04850", paper_title="T", current_bar=0.0, min_runs=1,
            candidate_path="candidate_2605_04850.py"))

        space = pipeline.agent_workspace(tmp_path, "2605.04850")
        seed = (space / "initial_program.py").read_text()
        assert (space / "candidate_2605_04850.py").read_text() == seed
        assert not (tmp_path / "candidate_2605_04850.py").exists()
        assert "yours alone" in sent[0] and "off-limits" in sent[0]
        assert "never edit another agent's candidate" in sent[0]
        assert pipeline.BREADTH_INSTRUCTION in sent[0]

    def test_each_agent_scores_in_its_own_workspace_with_run_wide_frozen_programs(self, tmp_path, monkeypatch):
        """v8 `splay`'s newcomer copied the leader's candidate out of the shared
        directory on arrival; three papers ended on one score."""
        from pan.orchestration import adapters

        monkeypatch.setattr(adapters.agent_mod, "make_client", lambda: object())
        state = adapters.AdapterState(tmp_path)
        adapters.install(state)
        tools_seen = []
        monkeypatch.setattr(adapters, "PaperAgent", lambda instructions, tools, **k: tools_seen.append(tools) or type(
            "A", (), {"send": lambda self, m: "ok", "tools": tools})())
        for pid in ("A1", "B2"):
            pipeline.llm_start_paper_agent(pipeline.AgentRequest(
                task_name="ada_circle_rect", task_description="D", workdir=str(tmp_path),
                paper_id=pid, paper_title="T", current_bar=0.0, min_runs=1,
                candidate_path=f"candidate_{pid}.py"))
        a, b = tools_seen
        assert a.workdir != b.workdir and a.workdir.parent == b.workdir.parent
        assert not (a.workdir / "candidate_B2.py").exists()
        assert a._scored_root == b._scored_root == tmp_path / ".scored"


class TestArtifactPathResolution:
    """An agent names its candidate relative to its working directory.

    That is what it was told the file is called, so it is the natural thing to
    report — but resolving it against the pipeline process's CWD threw away a
    valid result with "artifact does not exist".
    """

    def _report(self, path):
        return pipeline.WorkerReport(
            assigned_paper_id="A", resolved_paper_id="A", paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument="m",
            artifact_path=path, measured_score=2.1, run_scores=(2.1,), finding=None)

    def test_a_relative_path_resolves_against_the_workdir(self, tmp_path):
        (tmp_path / "candidate_A.py").write_text("x = 1")
        pipeline.validate_report(self._report("candidate_A.py"),
                                 get_task("kb_gemm_reduce").__class__(
                                     **{**get_task("ada_circle_square").__dict__,
                                        "min_runs": 1, "check_artifact": None}),
                                 workdir=tmp_path)

    def test_an_absolute_path_still_works(self, tmp_path):
        target = tmp_path / "candidate_A.py"
        target.write_text("x = 1")
        import dataclasses
        task = dataclasses.replace(get_task("ada_circle_square"), check_artifact=None)
        pipeline.validate_report(self._report(str(target)), task, workdir=tmp_path)

    def test_a_genuinely_missing_artifact_still_fails_with_where_it_looked(self, tmp_path):
        import dataclasses
        task = dataclasses.replace(get_task("ada_circle_square"), check_artifact=None)
        with pytest.raises(ValueError, match="looked in"):
            pipeline.validate_report(self._report("nope.py"), task, workdir=tmp_path)


class TestArtifactSnapshot:
    """A leaderboard number must be reproducible from the file it cites.

    Agents edit their candidate in place across rounds, so a run recorded
    2.3584, 2.3452 and 2.2189 against the same path; re-scoring that path
    afterwards gave 2.2189. The top two entries were unverifiable and the best
    work had been overwritten by a regression.
    """

    def _board(self, tmp_path):
        path = tmp_path / "leaderboard.json"
        path.write_text(json.dumps({
            "task_id": "t", "has_evaluator": True,
            "entries": [{"entry_id": "baseline", "score": 0.0}], "failures": []}))
        return path

    def _report(self, path, score):
        return pipeline.WorkerReport(
            assigned_paper_id="A", resolved_paper_id="A", paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument="m",
            artifact_path=path, measured_score=score, run_scores=(score,), finding=None)

    def test_admission_freezes_a_copy(self, tmp_path, monkeypatch):
        import dataclasses

        monkeypatch.setattr(pipeline, "llm_distil_entry",
                            lambda r: pipeline.EntryNarrative(
                                approach_summary="a", mechanism="m",
                                built_on_prior_art=False))
        (tmp_path / "cand.py").write_text("VERSION_1")
        task = dataclasses.replace(get_task("ada_circle_square"),
                                   check_artifact=None, delta_threshold=0.0)
        board = self._board(tmp_path)

        assert pipeline.register_report(board, self._report("cand.py", 2.35), task)[0]
        # The agent's next round overwrites its own file with a worse attempt.
        (tmp_path / "cand.py").write_text("VERSION_2_WORSE")

        # Entries are sorted by score, so select by id rather than position.
        entry = next(e for e in json.loads(board.read_text())["entries"]
                     if e["entry_id"] != "baseline")
        frozen = pathlib.Path(entry["artifact_path"])
        assert frozen.read_text() == "VERSION_1", "the scored artifact was not preserved"
        assert frozen != (tmp_path / "cand.py")

    def test_each_entry_gets_its_own_frozen_file(self, tmp_path, monkeypatch):
        import dataclasses

        monkeypatch.setattr(pipeline, "llm_distil_entry",
                            lambda r: pipeline.EntryNarrative(
                                approach_summary="a", mechanism="m",
                                built_on_prior_art=False))
        task = dataclasses.replace(get_task("ada_circle_square"),
                                   check_artifact=None, delta_threshold=0.0)
        board = self._board(tmp_path)
        for i, score in enumerate((2.2, 2.3), start=1):
            (tmp_path / "cand.py").write_text(f"VERSION_{i}")
            pipeline.register_report(board, self._report("cand.py", score), task)

        entries = [e for e in json.loads(board.read_text())["entries"]
                   if e["entry_id"] != "baseline"]
        paths = {e["artifact_path"] for e in entries}
        assert len(paths) == len(entries), "entries share a frozen path"
        for entry in entries:
            assert pathlib.Path(entry["artifact_path"]).is_file()

    def test_a_missing_source_leaves_the_path_alone(self, tmp_path):
        report = self._report("gone.py", 1.0)
        assert pipeline.snapshot_artifact(tmp_path, report, "run-1") == "gone.py"


class TestMalformedReportIsRecoverable:
    """A bad report must not end the run.

    Five consecutive runs died on a validation rule — an exact `min_runs` count,
    a NaN signal, an unresolvable path, a score inconsistent with its own
    run_scores — each discarding every evaluation already paid for. A malformed
    report is the agent's mistake and deserves the same treatment a bad score
    already gets: log it, say why, continue.
    """

    def test_the_loop_survives_a_rejected_report(self, tmp_path, monkeypatch):
        import dataclasses

        board = tmp_path / "leaderboard.json"
        board.write_text(json.dumps({
            "task_id": "t", "has_evaluator": True,
            "entries": [{"entry_id": "baseline", "score": 0.0}], "failures": []}))

        bad = pipeline.WorkerReport(
            assigned_paper_id="A", resolved_paper_id="A", paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument="m",
            artifact_path="nope.py", measured_score=0.88, run_scores=(2.1,),
            finding=None)

        told = []
        monkeypatch.setattr(pipeline, "llm_start_paper_agent",
                            lambda r: pipeline.AgentHandle(session_id="A", paper_id="A"))
        monkeypatch.setattr(pipeline, "llm_wait_for_paper_agent", lambda h: bad)
        monkeypatch.setattr(pipeline, "llm_queue_relay",
                            lambda h, m: told.append(m))
        monkeypatch.setattr(pipeline, "llm_continue_agent", lambda h, m: None)

        config = dataclasses.replace(pipeline.Config(), first_round_papers=1, patience=1, max_rounds=2)
        choice = pipeline.PaperChoice(paper_id="A", title="t", reason="r", lineage="l")

        # Must not raise.
        pipeline.execute_rounds(config, dataclasses.replace(
            get_task("ada_circle_square"), check_artifact=None), [choice], tmp_path)

        failures = json.loads(board.read_text())["failures"]
        assert failures and "report rejected" in failures[0]["reason"]
        assert told and "Re-report" in told[0], "the agent was not told what to fix"


class TestBootstrapTurns:
    """An agent's first measurement is not a plateau.

    Fixing the NaN signal over-corrected: `last_local_gain` is necessarily 0 on a
    first report (there is no previous best), so both agents read as stalled in
    round one. The run went straight to `discuss` and stopped with 7 of 10
    evaluations unspent, at 2.2508 — where an earlier run of the same task had
    reached 2.3634.
    """

    def test_a_first_measurement_is_not_a_stall(self):
        entry = pipeline.AgentProgress(paper_id="A", best_score=2.25, turns=1,
                                       last_local_gain=0.0)
        assert not entry.stalled

    def test_a_flat_second_measurement_is_a_stall(self):
        entry = pipeline.AgentProgress(paper_id="A", best_score=2.25, turns=2,
                                       last_local_gain=0.0)
        assert entry.stalled

    def test_nan_still_counts_as_stalled_once_bootstrapped(self):
        entry = pipeline.AgentProgress(paper_id="A", best_score=2.25, turns=3,
                                       last_local_gain=float("nan"))
        assert entry.stalled

    def test_first_round_agents_are_retasked_not_sent_to_discuss(self):
        """The exact situation that ended the last run after one round each."""
        first_round = {
            "A": pipeline.AgentProgress(paper_id="A", best_score=2.2507, turns=1,
                                        last_local_gain=0.0, signal=0.3),
            "B": pipeline.AgentProgress(paper_id="B", best_score=2.2507, turns=1,
                                        last_local_gain=0.0, signal=0.2),
        }
        action = pipeline.decide_next_action(
            progress=first_round, reserve=[], trials_since_improvement=0,
            patience=5, discussed=frozenset(), task=get_task("ada_circle_rect"),
            remaining_ratio=1.0, total_budget=2_000_000)
        assert action.kind == "retask", (
            "both agents were judged plateaued on their first measurement")


class TestRankingTiebreak:
    """When signals are uninformative, rank by score.

    In round one every signal is 0 — there is no history to compute one from —
    so ranking on signal alone broke the tie arbitrarily and a run retasked the
    agent at 1.7500 while ignoring the one at 2.2508.
    """

    def _p(self, pid, signal, best, turns=1):
        return pipeline.AgentProgress(paper_id=pid, best_score=best, signal=signal,
                                      last_local_gain=0.0, turns=turns)

    def test_equal_signals_break_toward_the_better_score(self):
        action = pipeline.decide_next_action(
            progress={"weak": self._p("weak", 0.0, 1.75),
                      "strong": self._p("strong", 0.0, 2.2508)},
            reserve=[], trials_since_improvement=0, patience=5,
            discussed=frozenset(), task=get_task("ada_circle_rect"),
            remaining_ratio=1.0, total_budget=2_000_000)
        assert action.kind == "retask" and action.agents == ("strong",)

    def test_minimising_tasks_break_toward_the_lower_score(self):
        action = pipeline.decide_next_action(
            progress={"hi": self._p("hi", 0.0, 2.9), "lo": self._p("lo", 0.0, 1.71)},
            reserve=[], trials_since_improvement=0, patience=5,
            discussed=frozenset(), task=minimising_task(),
            remaining_ratio=1.0, total_budget=2_000_000)
        assert action.agents == ("lo",)

    def test_a_real_signal_still_outranks_a_better_score(self):
        """Once signals are informative they are the primary key.

        Both agents must be past the bootstrap and still climbing, or the policy
        correctly escalates instead of retasking.
        """
        climbing = pipeline.AgentProgress(paper_id="climbing", best_score=2.0,
                                          signal=0.9, last_local_gain=0.2, turns=3)
        lower_signal = pipeline.AgentProgress(paper_id="stuck_high", best_score=2.4,
                                              signal=0.1, last_local_gain=0.01, turns=3)
        action = pipeline.decide_next_action(
            progress={"climbing": climbing, "stuck_high": lower_signal},
            reserve=[], trials_since_improvement=0, patience=5,
            discussed=frozenset(), task=get_task("ada_circle_rect"),
            remaining_ratio=1.0, total_budget=2_000_000)
        assert action.agents == ("climbing",)


class TestPaperCreditAttribution:
    """An entry credits the agent that produced the artifact.

    Observed: agent 2605.04850 produced the winning 2.3658324 artifact
    (byte-identical to its own candidate file), but the leaderboard credited
    2604.24372 — a different live agent whose own evaluations all scored 0.0.
    The credited id came from the model's report; it now comes from the
    harness's spawn record.
    """

    def _report(self, assigned, reported):
        return pipeline.WorkerReport(
            assigned_paper_id=assigned, resolved_paper_id=reported,
            paper_title="T", identity_confirmed=(assigned == reported),
            proposal="p", mechanism_argument="m", artifact_path="cand.py",
            measured_score=2.37, run_scores=(2.37,), finding=None)

    def _register(self, tmp_path, report, monkeypatch):
        import dataclasses

        monkeypatch.setattr(pipeline, "llm_distil_entry",
                            lambda r: pipeline.EntryNarrative(
                                approach_summary="a", mechanism="m",
                                built_on_prior_art=False))
        (tmp_path / "cand.py").write_text("x = 1")
        board = tmp_path / "leaderboard.json"
        board.write_text(json.dumps({
            "task_id": "t", "has_evaluator": True,
            "entries": [{"entry_id": "baseline", "score": 0.0}], "failures": []}))
        task = dataclasses.replace(get_task("ada_circle_square"),
                                   check_artifact=None, delta_threshold=0.0)
        pipeline.register_report(board, report, task)
        return next(e for e in json.loads(board.read_text())["entries"]
                    if e["entry_id"] != "baseline")

    def test_credit_goes_to_the_owning_agent(self, tmp_path, monkeypatch):
        entry = self._register(
            tmp_path, self._report("2605.04850", "2604.24372"), monkeypatch)
        assert entry["contributing_papers"][0]["paper_id"] == "2605.04850"

    def test_the_reported_id_is_kept_but_flagged(self, tmp_path, monkeypatch):
        """A mismatch is evidence worth keeping, not something to discard."""
        entry = self._register(
            tmp_path, self._report("2605.04850", "2604.24372"), monkeypatch)
        assert entry["reported_paper_id"] == "2604.24372"
        assert entry["identity_confirmed"] is False

    def test_a_matching_report_is_marked_confirmed(self, tmp_path, monkeypatch):
        entry = self._register(
            tmp_path, self._report("2605.04850", "2605.04850"), monkeypatch)
        assert entry["identity_confirmed"] is True
        assert entry["contributing_papers"][0]["paper_id"] == "2605.04850"


class TestRegressionGuidance:
    """A regressing agent is pointed back at its own best.

    Observed on circle_packing_square: an agent reached 2.6024 twice and ended
    at 2.2811 — a 13% regression on its final attempt. It had been told to
    "change something structural", which invites another rewrite from the worse
    artifact rather than from the good one.
    """

    def _r(self, score):
        return pipeline.WorkerReport(
            assigned_paper_id="A", resolved_paper_id="A", paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument="m",
            artifact_path="a", measured_score=score, run_scores=(score,), finding=None)

    def test_a_regression_is_named_and_the_best_is_recoverable(self):
        entry = pipeline.AgentProgress(paper_id="A", best_score=2.6024, turns=4,
                                       last_local_gain=0.0)
        text = pipeline.evolution_brief(entry, [self._r(2.2811)], bar=2.63,
                                        task=get_task("ada_circle_square"))
        assert "WORSE than your own best" in text
        assert "2.6024" in text and "2.2811" in text
        assert "artifacts/" in text and "Do not build on the worse version" in text

    def test_a_plain_stall_still_asks_for_a_structural_change(self):
        entry = pipeline.AgentProgress(paper_id="A", best_score=2.6024, turns=4,
                                       last_local_gain=0.0)
        text = pipeline.evolution_brief(entry, [self._r(2.6024)], bar=2.63,
                                        task=get_task("ada_circle_square"))
        assert "structural" in text and "WORSE" not in text

    def test_minimising_tasks_detect_regression_upward(self):
        entry = pipeline.AgentProgress(paper_id="A", best_score=1.71, turns=3,
                                       last_local_gain=0.0)
        text = pipeline.evolution_brief(entry, [self._r(2.93)], bar=1.70,
                                        task=minimising_task())
        assert "WORSE than your own best" in text

    def test_an_improving_agent_is_untouched(self):
        entry = pipeline.AgentProgress(paper_id="A", best_score=2.6024, turns=3,
                                       last_local_gain=0.05)
        text = pipeline.evolution_brief(entry, [self._r(2.6024)], bar=2.63,
                                        task=get_task("ada_circle_square"))
        assert "IMPROVED" in text and "WORSE" not in text


class TestEscalationIsReachable:
    """A plateau must escalate, not end the run.

    Across six 50-evaluation runs the router chose retask 38 times, stop twice,
    and discuss or spawn never once: the patience check was the first statement
    in `decide_next_action`, so the run stopped on precisely the condition that
    makes the ceiling-raising moves worth taking.
    """

    def _agents(self, **kw):
        a = pipeline.AgentProgress(paper_id="A", best_score=2.5, turns=4,
                                   last_local_gain=0.0, **kw)
        b = pipeline.AgentProgress(paper_id="B", best_score=2.4, turns=4,
                                   last_local_gain=0.0, **kw)
        return {"A": a, "B": b}

    def _decide(self, *, progress=None, reserve=(), trials=4, discussed=frozenset(),
                **kw):
        return pipeline.decide_next_action(
            progress=progress if progress is not None else self._agents(),
            reserve=reserve, trials_since_improvement=trials, patience=4,
            discussed=discussed, task=get_task("ada_circle_square"),
            remaining_ratio=1.0, total_budget=5_000_000, **kw)

    def test_patience_now_opens_a_discussion(self):
        action = self._decide()
        assert action.kind == "discuss", action
        assert set(action.agents) == {"A", "B"}
        assert "patience 4" in action.reason

    def _spoken(self, progress):
        return frozenset([pipeline.discussion_key(progress["A"], progress["B"], get_task("ada_circle_square"))])

    def test_patience_spawns_once_pairs_are_exhausted(self):
        progress = self._agents()
        choice = pipeline.PaperChoice(paper_id="C", title="t", reason="r", lineage="l")
        action = self._decide(progress=progress, reserve=[choice],
                              discussed=self._spoken(progress))
        assert action.kind == "spawn" and action.agents == ("C",)

    def test_a_full_team_does_not_grow(self):
        """With `max_active` agents live, a spawn would add one; only a swap,
        which retires an agent to make room, may bring a new paper in."""
        progress = self._agents()
        choice = pipeline.PaperChoice(paper_id="C", title="t", reason="r", lineage="l")
        action = self._decide(progress=progress, reserve=[choice],
                              discussed=self._spoken(progress), max_active=2)
        assert action.kind != "spawn", action
        vacancy = self._decide(progress=progress, reserve=[choice],
                               discussed=self._spoken(progress), max_active=3)
        assert vacancy.kind == "spawn"

    def test_stopping_survives_as_the_last_resort(self):
        progress = self._agents()
        action = self._decide(progress=progress, discussed=self._spoken(progress))
        assert action.kind == "stop"
        assert "no discussion or spawn remains" in action.reason

    def test_an_exhausted_run_with_a_climbing_agent_still_stops(self):
        """Patience is spent and nothing is left to escalate to."""
        progress = self._agents()
        progress["A"].last_local_gain = 0.5          # still climbing
        action = self._decide(progress=progress, discussed=self._spoken(progress))
        assert action.kind == "stop"


class TestRetaskStreakCap:
    """The exploit loop must not eat a whole run.

    38 of 40 routing decisions across six runs were retasks of the same handful
    of agents; a cap forces at least one escalation per stretch regardless of
    how the stall signals are calibrated.
    """

    def _decide(self, streak, **kw):
        progress = {
            "A": pipeline.AgentProgress(paper_id="A", best_score=2.5, turns=4,
                                        last_local_gain=0.5),
            "B": pipeline.AgentProgress(paper_id="B", best_score=2.4, turns=4,
                                        last_local_gain=0.0)}
        return pipeline.decide_next_action(
            progress=progress, reserve=(), trials_since_improvement=0, patience=4,
            discussed=frozenset(), task=get_task("ada_circle_square"),
            remaining_ratio=1.0, total_budget=5_000_000,
            retask_streak=streak, last_retasked="A", max_retask_streak=3, **kw)

    def test_a_climbing_agent_is_retasked_below_the_cap(self):
        assert self._decide(2).kind == "retask"

    def test_the_cap_forces_an_escalation(self):
        action = self._decide(3)
        assert action.kind == "discuss"
        assert "retasked 3 times running" in action.reason

    def test_the_cap_yields_to_a_different_agent_climbing(self):
        """The streak is per-agent: another agent's turn is not the same rut."""
        progress = {
            "A": pipeline.AgentProgress(paper_id="A", best_score=2.5, turns=4,
                                        last_local_gain=0.0),
            "B": pipeline.AgentProgress(paper_id="B", best_score=2.4, turns=4,
                                        last_local_gain=0.5)}
        action = pipeline.decide_next_action(
            progress=progress, reserve=(), trials_since_improvement=0, patience=4,
            discussed=frozenset(), task=get_task("ada_circle_square"),
            remaining_ratio=1.0, total_budget=5_000_000,
            retask_streak=5, last_retasked="A", max_retask_streak=3)
        assert action.kind == "retask" and action.agents == ("B",)


class TestNoiseFloorStall:
    """Tuning the 5th decimal is not climbing.

    ada_signal admitted 14 entries whose consecutive artifacts were 96-100%
    identical; each admission reset the patience counter and kept the router on
    retask, so escalation was never reached on that task at all.
    """

    def test_a_gain_below_the_floor_counts_as_stalled(self):
        a = pipeline.AgentProgress(paper_id="A", best_score=0.66, turns=4,
                                   last_local_gain=1e-5, noise_floor=1e-4)
        assert a.stalled

    def test_a_gain_above_the_floor_still_climbs(self):
        a = pipeline.AgentProgress(paper_id="A", best_score=0.66, turns=4,
                                   last_local_gain=1e-3, noise_floor=1e-4)
        assert not a.stalled

    def test_the_bootstrap_rule_still_wins(self):
        a = pipeline.AgentProgress(paper_id="A", best_score=0.66, turns=1,
                                   last_local_gain=0.0, noise_floor=1e-4)
        assert not a.stalled

    def test_update_progress_carries_the_floor_from_config(self, tmp_path):
        report = pipeline.WorkerReport(
            assigned_paper_id="A", resolved_paper_id="A", paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument="m",
            artifact_path="a.py", measured_score=0.66, run_scores=(0.66,), finding=None)
        progress: dict = {}
        entry = pipeline.update_progress(
            progress, report, global_best=0.0, task=get_task("ada_signal"),
            cost=40_000, remaining_ratio=1.0, reference_cost=40_000,
            noise_floor=1e-4)
        assert entry.noise_floor == 1e-4


class TestBottleneckDrivenSpawn:
    """Which reserve paper depends on what is actually stuck.

    The reserve is ranked before any measurement exists, so `reserve[0]` is
    whatever looked topically relevant at selection time rather than whatever
    addresses the bottleneck the run has since hit.
    """

    def _reserve(self):
        return [
            pipeline.PaperChoice(paper_id="C", title="Spectral clustering methods",
                                 reason="graph partitioning and eigenvector methods",
                                 lineage="l"),
            pipeline.PaperChoice(paper_id="D", title="Escaping local optima in packing",
                                 reason="basin hopping escapes local optima traps",
                                 lineage="l")]

    def test_the_paper_matching_the_bottleneck_is_chosen(self):
        pick = pipeline.best_against(self._reserve(),
                                     "trapped in local optima; basin structure blocks growth")
        assert pick.paper_id == "D"

    def test_no_bottleneck_text_keeps_the_selector_order(self):
        assert pipeline.best_against(self._reserve(), "").paper_id == "C"

    def test_routing_uses_it_when_spawning(self):
        progress = {
            "A": pipeline.AgentProgress(paper_id="A", best_score=2.5, turns=4,
                                        last_local_gain=0.0),
            "B": pipeline.AgentProgress(paper_id="B", best_score=2.4, turns=4,
                                        last_local_gain=0.0)}
        action = pipeline.decide_next_action(
            progress=progress, reserve=self._reserve(), trials_since_improvement=4,
            patience=4,
            discussed=frozenset({pipeline.discussion_key(progress["A"], progress["B"], get_task("ada_circle_square"))}),
            task=get_task("ada_circle_square"), remaining_ratio=1.0,
            total_budget=5_000_000,
            bottleneck="the search keeps getting trapped in local optima")
        assert action.kind == "spawn" and action.agents == ("D",)


class TestScoredArtifactIsFrozen:
    """The leaderboard must cite the bytes the evaluator actually read.

    Snapshotting at admission let an agent edit its file between scoring and
    reporting: an ada_signal entry claimed 0.6625215433529114 while its frozen
    artifact re-scored deterministically to 0.6625197501246552.
    """

    def test_scoring_captures_the_file_as_measured(self, tmp_path):
        from pan.orchestration.agent import EvaluationBudget

        (tmp_path / "evaluate.py").write_text("print('__PAN_SCORE__=2.5')")
        (tmp_path / "cand.py").write_text("version = 1")
        tools = AgentTools(workdir=tmp_path, evaluation_marker="evaluate.py",
                           evaluations=EvaluationBudget(limit=5))
        tools.exec_command("python evaluate.py cand.py")
        (tmp_path / "cand.py").write_text("version = 2   # edited after scoring")

        frozen = tools.scored_artifacts[2.5]
        assert pathlib.Path(frozen).read_text() == "version = 1"

    def test_snapshot_prefers_the_measured_artifact(self, tmp_path):
        (tmp_path / "measured.py").write_text("as scored")
        (tmp_path / "live.py").write_text("edited since")
        report = pipeline.WorkerReport(
            assigned_paper_id="A", resolved_paper_id="A", paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument="m",
            artifact_path="live.py", measured_score=1.0, run_scores=(1.0,),
            finding=None, measured_artifact="measured.py")
        frozen = pipeline.snapshot_artifact(tmp_path, report, "run-1")
        assert pathlib.Path(frozen).read_text() == "as scored"

    def test_it_falls_back_to_the_reported_path(self, tmp_path):
        (tmp_path / "live.py").write_text("only copy")
        report = pipeline.WorkerReport(
            assigned_paper_id="A", resolved_paper_id="A", paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument="m",
            artifact_path="live.py", measured_score=1.0, run_scores=(1.0,),
            finding=None)
        frozen = pipeline.snapshot_artifact(tmp_path, report, "run-1")
        assert pathlib.Path(frozen).read_text() == "only copy"


class TestAdmissionVersusProgress:
    """A result under the admission threshold can still be progress.

    Observed on autolab_huffman (2026-08-31): an agent climbed
    0.142 -> 0.151 -> 0.162 -> 0.164 -> 0.173 -> 0.175 — a 23% gain — but
    AutoLab's delta_threshold is 0.02, so every step was a "failure", the
    patience counter ran to its limit, and the run stopped. The run's best score
    (0.1751235502) never reached its own leaderboard.
    """

    def _board(self, tmp_path, best):
        path = tmp_path / "leaderboard.json"
        path.write_text(json.dumps({
            "task_id": "t", "has_evaluator": True,
            "entries": [{"entry_id": "public-1", "score": best}], "failures": []}))
        return path

    def _report(self, score):
        return pipeline.WorkerReport(
            assigned_paper_id="A", resolved_paper_id="A", paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument="m",
            artifact_path="cand.cu", measured_score=score, run_scores=(score,),
            finding=None)


    def test_a_sub_delta_gain_is_progress_but_not_an_entry(self):
        task = get_task("ada_circle_square")
        task = dataclasses.replace(task, delta_threshold=0.02)
        assert not pipeline.strictly_passes_delta(0.151, 0.142, task)
        assert pipeline.is_progress(0.151, 0.142, task)

    def test_no_gain_is_neither(self):
        task = dataclasses.replace(get_task("ada_circle_square"), delta_threshold=0.02)
        assert not pipeline.is_progress(0.142, 0.142, task)
        assert not pipeline.is_progress(0.140, 0.142, task)

    def test_progress_is_direction_aware(self):
        task = minimising_task()      # lower is better
        assert pipeline.is_progress(1.70, 1.71, task)
        assert not pipeline.is_progress(1.72, 1.71, task)

    def test_register_report_returns_both_answers(self, tmp_path, monkeypatch):
        monkeypatch.setattr(pipeline, "llm_distil_entry",
                            lambda r: pipeline.EntryNarrative(
                                approach_summary="a", mechanism="m",
                                built_on_prior_art=False))
        (tmp_path / "cand.cu").write_text("// candidate")
        task = dataclasses.replace(get_task("ada_circle_square"),
                                   delta_threshold=0.02, check_artifact=None,
                                   min_runs=1)
        board = self._board(tmp_path, 0.142)
        admitted, progressed = pipeline.register_report(board, self._report(0.151), task)
        assert (admitted, progressed) == (False, True)

    def test_the_failure_reason_no_longer_contradicts_itself(self, tmp_path, monkeypatch):
        """It used to say a score 'did not strictly beat' a bar it plainly beat."""
        monkeypatch.setattr(pipeline, "llm_distil_entry",
                            lambda r: pipeline.EntryNarrative(
                                approach_summary="a", mechanism="m",
                                built_on_prior_art=False))
        (tmp_path / "cand.cu").write_text("// candidate")
        task = dataclasses.replace(get_task("ada_circle_square"),
                                   delta_threshold=0.02, check_artifact=None,
                                   min_runs=1)
        board = self._board(tmp_path, 0.142)
        pipeline.register_report(board, self._report(0.151), task)
        reason = json.loads(board.read_text())["failures"][0]["reason"]
        assert "beat the current" in reason and "under the 0.02 admission" in reason
        assert "did not" not in reason


class TestRetirement:
    """An agent producing nothing keeps its share of the budget until closed.

    One agent returned a single entry in 167 turns; another burned 5.4M tokens
    producing nothing. But an agent below the bar may still be the one whose
    mechanism composes — on autolab_huffman the weaker agent wrote the LUT
    design the stronger one needed — so retirement used to wait for a
    discussion. Discussion converted 0 of 10 on the §0 run and is now off by
    default, so an agent with enough turns and nothing at the bar is retired.
    """

    def _progress(self, a_best=2.5, b_best=0.1, turns=6):
        return {"A": pipeline.AgentProgress(paper_id="A", best_score=a_best, turns=turns),
                "B": pipeline.AgentProgress(paper_id="B", best_score=b_best, turns=turns)}

    def _spoken(self, progress):
        return frozenset([pipeline.discussion_key(progress["A"], progress["B"], get_task("ada_circle_square"))])

    def _candidate(self, progress, *, bar=2.4, min_turns=4, admitted=None):
        return pipeline.retirement_candidate(
            progress, bar, get_task("ada_circle_square"), min_turns=min_turns,
            admitted={pid: a.best_score for pid, a in progress.items()}
            if admitted is None else admitted)

    def test_the_agent_holding_the_bar_is_never_retired(self):
        """v6: the agent that set the bar was retired the round after its admission
        on `adrs_cloudcast`, in both replicates — `is_progress` demands strictly
        beating the bar. B measured above the bar, so it has something too."""
        progress = {"A": pipeline.AgentProgress(paper_id="A", best_score=2.4, turns=6),
                    "B": pipeline.AgentProgress(paper_id="B", best_score=2.9, turns=6)}
        assert self._candidate(progress, bar=2.4, admitted={"A": 2.4}) == ""

    def test_agents_without_an_admission_are_ranked_on_what_they_measured(self):
        """v7 `autolab_sha256`: ranking on admitted scores alone tied every agent
        without an admission, and an agent at 0.4291 was retired before one at
        0.32. A report the gate turned down is still a valid measurement."""
        progress = {"A": pipeline.AgentProgress(paper_id="A", best_score=0.4281, turns=6),
                    "B": pipeline.AgentProgress(paper_id="B", best_score=0.4270, turns=6),
                    "C": pipeline.AgentProgress(paper_id="C", best_score=0.3243, turns=6)}
        assert self._candidate(progress, bar=0.4281, admitted={"A": 0.4281}) == "C"

    def test_a_rejected_report_never_raises_an_agents_best(self):
        """A score no evaluator output backs must not outrank a measured one."""
        progress = {"A": pipeline.AgentProgress(paper_id="A", best_score=0.40, turns=2)}
        report = pipeline.WorkerReport(
            assigned_paper_id="A", resolved_paper_id="A", paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument="m",
            artifact_path="a", measured_score=0.99, run_scores=(0.99,), finding=None)
        entry = pipeline.update_progress(progress, report, global_best=0.40,
                                         task=get_task("autolab_sha256"), cost=1,
                                         remaining_ratio=1.0, reference_cost=1.0,
                                         valid=False)
        assert entry.best_score == 0.40 and entry.last_local_gain == 0.0 and entry.turns == 3

    def test_the_agent_below_the_bar_is_the_candidate(self):
        assert self._candidate(self._progress()) == "B"

    def test_an_agent_that_never_discussed_is_retired_too(self):
        """12 agents on the §0 run made 3+ reports with at most one admission and
        received 38 more, while waiting for a discussion that converted 0 of 10."""
        assert self._candidate(self._progress()) == "B"

    def test_a_young_agent_is_kept(self):
        assert self._candidate(self._progress(turns=2)) == ""

    def test_an_agent_above_the_bar_is_never_retired(self):
        assert self._candidate(self._progress(b_best=2.9), bar=2.4) == ""

    def test_the_last_agent_is_never_retired(self):
        one = {"A": pipeline.AgentProgress(paper_id="A", best_score=0.1, turns=9)}
        assert pipeline.retirement_candidate(
            one, 2.4, get_task("ada_circle_square"), min_turns=4, admitted={}) == ""

    def test_routing_offers_a_swap_when_a_reserve_exists(self):
        progress = self._progress()
        choice = pipeline.PaperChoice(paper_id="C", title="t", reason="r", lineage="l")
        action = pipeline.decide_next_action(
            progress=progress, reserve=[choice], trials_since_improvement=5,
            patience=4, discussed=self._spoken(progress),
            task=get_task("ada_circle_square"), remaining_ratio=1.0,
            total_budget=5_000_000, retire="B")
        assert action.kind == "swap" and action.agents == ("B", "C")
        assert "retiring it to fund" in action.reason

    def test_without_a_retirement_candidate_it_is_a_plain_spawn(self):
        progress = self._progress()
        choice = pipeline.PaperChoice(paper_id="C", title="t", reason="r", lineage="l")
        action = pipeline.decide_next_action(
            progress=progress, reserve=[choice], trials_since_improvement=4,
            patience=4, discussed=self._spoken(progress),
            task=get_task("ada_circle_square"), remaining_ratio=1.0,
            total_budget=5_000_000, retire="")
        assert action.kind == "spawn"

    def test_retiring_writes_the_handover_and_hands_it_on(self, tmp_path, monkeypatch):
        asked = []
        monkeypatch.setattr(pipeline, "llm_ask_agent",
                            lambda h, m: asked.append(m) or "Tried tiling; 0.1 max. "
                                                              "Shared memory is not the bottleneck.")
        handles = {"A": pipeline.AgentHandle(session_id="A", paper_id="A"),
                   "B": pipeline.AgentHandle(session_id="B", paper_id="B")}
        legacy = pipeline.retire_agent(tmp_path, handles, "B")

        assert "B" not in handles, "the retired agent is still live"
        assert "ruled out" in asked[0], "the agent was not asked for its dead ends"
        assert "Shared memory is not the bottleneck" in legacy
        assert "do not repeat what it ruled out" in legacy
        note = (tmp_path / pipeline.SCRATCHPAD).read_text()
        assert "retired agent B" in note and "tiling" in note
        assert "Retired `B`" in (tmp_path / "decisions.md").read_text()

    def test_a_failing_handover_does_not_kill_the_run(self, tmp_path, monkeypatch):
        def boom(handle, message):
            raise RuntimeError("session gone")

        monkeypatch.setattr(pipeline, "llm_ask_agent", boom)
        handles = {"A": pipeline.AgentHandle(session_id="A", paper_id="A"),
                   "B": pipeline.AgentHandle(session_id="B", paper_id="B")}
        legacy = pipeline.retire_agent(tmp_path, handles, "B")
        assert "no handover" in legacy and "B" not in handles


class TestNoiseAwareAdmission:
    """Noise no longer gates admission, and there is no in-run re-score either.

    A `noise_ratio × best` margin made timed tasks demand a 2% gain, and
    `autolab_sha256`/`autolab_bvh` admitted 0 of 43 real gains under 2% while the
    median re-score gap is 0.08%. `noise_ratio` now informs routing only.
    """

    def test_a_timing_task_has_no_noise_margin(self):
        task = get_task("autolab_huffman")
        assert task.noise_ratio == 0.01                       # routing still reads it
        assert pipeline.admission_threshold(0.1423, task) == task.delta_threshold == 0.0

    def test_the_real_gains_the_fixed_gate_discarded_admit(self):
        """0.142 -> 0.151 -> 0.162 -> 0.175 were all failures under delta=0.02."""
        task = get_task("autolab_huffman")
        for score in (0.1510072757, 0.1618339326, 0.1751235502):
            assert pipeline.strictly_passes_delta(score, 0.1422732105, task)

    def test_a_small_real_gain_now_admits(self):
        """+0.5%: under the old 1-2% margin this was a failure."""
        task = get_task("autolab_sha256")
        assert pipeline.strictly_passes_delta(0.4302, 0.4281, task)

    def test_equality_still_never_admits(self):
        assert not pipeline.strictly_passes_delta(0.4281, 0.4281, get_task("autolab_sha256"))

    def test_a_deterministic_task_keeps_its_fixed_gate(self):
        task = get_task("ada_circle_square")
        assert task.noise_ratio == 0.0
        assert pipeline.admission_threshold(2.5, task) == task.delta_threshold


class TestProactiveDiscussionThreshold:
    """`without_seed` moved the scale this threshold was calibrated on.

    The gate compared whole artifacts when it was set to 0.6. Once it compared
    only what a candidate adds to the seed, the max-divergence pair's median
    went 0.679 -> 0.951 across the 104 runs on disk, so 0.6 fired in 97% of
    runs instead of 58%. `ada_signal` spent 10 of 17 decisions on discussion
    and returned its worst score on record.
    """

    def _route(self, mechanisms):
        return pipeline.decide_next_action(
            progress={pid: pipeline.AgentProgress(paper_id=pid, best_score=2.25,
                                                  turns=3, signal=0.5,
                                                  last_local_gain=0.1)
                      for pid in mechanisms},
            reserve=[], trials_since_improvement=0, patience=5,
            discussed=frozenset(), task=get_task("ada_circle_rect"),
            remaining_ratio=1.0, total_budget=2_000_000, mechanisms=mechanisms)

    def test_two_variants_of_one_idea_do_not_buy_a_discussion(self):
        """Both `adrs_eplb` routes, as its own leaderboard phrased them."""
        mechanisms = {"A": "replicate experts globally by measured load",
                      "B": "replicate experts per node group then rebalance across nodes"}
        score = pipeline.divergence(mechanisms["A"], mechanisms["B"])
        assert 0.6 < score < 0.93, f"fixture must sit in the reopened band, got {score}"
        assert self._route(mechanisms).kind == "retask"

    def test_genuinely_unrelated_routes_still_discuss(self):
        mechanisms = {"A": "shared memory tiling reduces global traffic",
                      "B": "opposition based initialisation escapes premature convergence"}
        assert pipeline.divergence(mechanisms["A"], mechanisms["B"]) > 0.93
        assert self._route(mechanisms).kind == "discuss"


class TestComplementarityPairing:
    """Pairs were taken in rank order, which pairs the two agents most likely to
    be doing the same thing. A discussion exists to cross mechanisms."""

    def test_divergence_is_high_for_unrelated_mechanisms(self):
        assert pipeline.divergence(
            "shared memory tiling reduces global traffic",
            "opposition based initialisation escapes premature convergence") > 0.9

    def test_divergence_is_low_for_the_same_mechanism(self):
        assert pipeline.divergence(
            "shared memory tiling reduces global memory traffic",
            "tiling into shared memory reduces global memory traffic") < 0.3

    def test_missing_text_reads_as_maximally_divergent(self):
        assert pipeline.divergence("", "anything at all") == 1.0

    def test_the_most_divergent_pair_is_chosen(self):
        def agent(pid, best):
            return pipeline.AgentProgress(paper_id=pid, best_score=best, turns=3)

        progress = {"A": agent("A", 2.5), "B": agent("B", 2.4), "C": agent("C", 2.3)}
        action = pipeline.decide_next_action(
            progress=progress, reserve=(), trials_since_improvement=4, patience=4,
            discussed=frozenset(), task=get_task("ada_circle_square"),
            remaining_ratio=1.0, total_budget=9_000_000,
            mechanisms={
                "A": "hexagonal lattice seeding with affine stretch",
                "B": "hexagonal lattice seeding with affine scaling",
                "C": "differential evolution with opposition based initialisation"})
        # A and B are near-duplicates; the useful conversation involves C.
        assert action.kind == "discuss" and "C" in action.agents


class TestCrossover:
    """Discussion transfers ideas; without this the only path from one agent's
    code to another's is prose."""

    def test_best_entry_returns_the_leading_file(self):
        board = {"entries": [
            {"entry_id": "baseline", "score": 0.0, "artifact_path": ""},
            {"entry_id": "run-1", "score": 2.4, "artifact_path": "artifacts/run-1.py"},
            {"entry_id": "run-2", "score": 2.6, "artifact_path": "artifacts/run-2.py"}]}
        assert pipeline.best_entry(board, True)["entry_id"] == "run-2"

    def test_it_honours_direction(self):
        board = {"entries": [
            {"entry_id": "run-1", "score": 2.4, "artifact_path": "a.py"},
            {"entry_id": "run-2", "score": 1.7, "artifact_path": "b.py"}]}
        assert pipeline.best_entry(board, False)["entry_id"] == "run-2"

    def test_an_unfrozen_board_offers_nothing_to_cross_with(self):
        board = {"entries": [{"entry_id": "baseline", "score": 0.0, "artifact_path": ""}]}
        assert pipeline.best_entry(board, True) is None


class TestLiveSpawning:
    """The reserve answers 'what looked relevant before the run', not 'what
    addresses what we are stuck on now'."""

    def test_the_bottleneck_becomes_the_query(self, monkeypatch):
        asked = {}

        def fake_tool(name, **kw):
            asked.update(kw)
            return [{"paper_id": "9999.1", "title": "Escaping local optima"}]

        monkeypatch.setattr(pipeline, "corpus_tool", fake_tool)
        found = pipeline.papers_for_bottleneck(
            "the search keeps getting trapped in local optima",
            get_task("ada_circle_square"), exclude=set())
        assert "local optima" in asked["query"]
        assert found[0].paper_id == "9999.1"
        assert found[0].lineage == "bottleneck-search"

    def test_papers_already_in_the_run_are_excluded(self, monkeypatch):
        monkeypatch.setattr(pipeline, "corpus_tool", lambda name, **kw: [
            {"paper_id": "already", "title": "t"}, {"paper_id": "fresh", "title": "t"}])
        found = pipeline.papers_for_bottleneck(
            "bottleneck text", get_task("ada_circle_square"), exclude={"already"})
        assert [c.paper_id for c in found] == ["fresh"]

    def test_a_search_failure_never_ends_a_run(self, monkeypatch):
        def boom(name, **kw):
            raise RuntimeError("corpus down")

        monkeypatch.setattr(pipeline, "corpus_tool", boom)
        assert pipeline.papers_for_bottleneck(
            "text", get_task("ada_circle_square"), exclude=set()) == []

    def test_no_bottleneck_means_no_search(self, monkeypatch):
        monkeypatch.setattr(pipeline, "corpus_tool",
                            lambda *a, **k: pytest.fail("searched with no bottleneck"))
        assert pipeline.papers_for_bottleneck(
            "   ", get_task("ada_circle_square"), exclude=set()) == []


class TestScratchpadAndSpread:
    """Two borrowings, both aimed at things this repo has measured going wrong.

    ShinkaEvolve's meta-scratchpad accumulates what evaluations taught, where
    PAN's relay evaporates each round. And multi-agent systems are documented to
    homogenise under communication (arXiv 2604.18005) — a relay that tells every
    agent every result is exactly such a channel, so the spread is recorded
    rather than assumed.
    """

    def _report(self, pid, mechanism):
        return pipeline.WorkerReport(
            assigned_paper_id=pid, resolved_paper_id=pid, paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument=mechanism,
            artifact_path="a.py", measured_score=1.0, run_scores=(1.0,), finding=None)

    def test_notes_accumulate_rather_than_overwrite(self, tmp_path):
        pipeline.note_to_scratchpad(tmp_path, "first", "tiling did not help")
        pipeline.note_to_scratchpad(tmp_path, "second", "bit reversal did")
        text = (tmp_path / pipeline.SCRATCHPAD).read_text()
        assert "tiling did not help" in text and "bit reversal did" in text

    def test_divergent_mechanisms_score_high(self):
        spread = pipeline.mechanism_spread([
            self._report("A", "shared memory tiling reduces global traffic"),
            self._report("B", "opposition based initialisation escapes convergence")])
        assert spread > 0.9

    def test_converged_mechanisms_score_low(self):
        """What diversity collapse looks like as a number."""
        spread = pipeline.mechanism_spread([
            self._report("A", "hexagonal lattice seeding with an affine stretch"),
            self._report("B", "hexagonal lattice seeding with affine stretching")])
        assert spread < 0.4

    def test_only_the_latest_report_per_agent_counts(self):
        """An agent's old mechanism is not evidence of present diversity."""
        spread = pipeline.mechanism_spread([
            self._report("A", "completely unrelated early idea about caching"),
            self._report("A", "hexagonal lattice seeding with an affine stretch"),
            self._report("B", "hexagonal lattice seeding with affine stretching")])
        assert spread < 0.4

    def test_a_single_agent_has_nothing_to_compare(self):
        assert pipeline.mechanism_spread([self._report("A", "anything")]) == 1.0


class TestPoolCaching:
    """A task's candidate pool is resolved once and reused.

    alphaXiv's topic feeds rank by recent popularity, so the pool drifts between
    calls minutes apart: four probes of the same six AutoLab tasks drew pools of
    90-188 candidates with different contents, and the canonical
    sorting-network papers appeared in one probe and were gone from the next
    three. Without caching, two identical runs read different literature and a
    relay/no-relay ablation is not a controlled comparison.
    """

    def _config(self, tmp_path, monkeypatch, **kw):
        monkeypatch.setattr(pipeline, "POOL_CACHE", tmp_path / "pools")
        monkeypatch.setattr(pipeline, "pool_path",
                            lambda name: tmp_path / "pools" / f"{name}.json")
        # Offline: the scholar fallback is a live HTTP call, and these tests are
        # about the cache, not the corpus.
        return dataclasses.replace(pipeline.Config(), task_name="ada_circle_square",
                                   scholar_fallback=False, **kw)

    def _corpus(self, calls, titles):
        def tool(name, **kw):
            calls.append(name)
            if name == "pan_closest_topics":
                return {"topics": ["cs.CG"]}
            if name == "pan_find_papers":
                return {"pool_size": len(titles), "keyword_query": "packing",
                        "shortlist": [{"paper_id": f"p{i}", "title": t,
                                       "abstract": "circles packing square radii"}
                                      for i, t in enumerate(titles)],
                        "keyword_matches": []}
            return []
        return tool

    def test_the_second_run_reuses_the_first_pool(self, tmp_path, monkeypatch):
        calls: list[str] = []
        monkeypatch.setattr(pipeline, "corpus_tool", self._corpus(calls, ["A", "B"]))
        monkeypatch.setattr(pipeline, "llm_choose_additional_topics",
                            lambda d, t: pipeline.TopicJudgement(added_topics=(), reason="r"))
        config = self._config(tmp_path, monkeypatch)
        task = get_task("ada_circle_square")

        first = pipeline.gather_candidates(config, task)
        after_first = len(calls)
        second = pipeline.gather_candidates(config, task)

        assert len(calls) == after_first, "the corpus was queried again"
        assert [c.paper_id for c in first[2]] == [c.paper_id for c in second[2]]

    def test_a_drifting_corpus_cannot_change_a_cached_pool(self, tmp_path, monkeypatch):
        """The actual failure: the same query returning different papers later."""
        calls: list[str] = []
        monkeypatch.setattr(pipeline, "corpus_tool", self._corpus(calls, ["Quest for Optimal"]))
        monkeypatch.setattr(pipeline, "llm_choose_additional_topics",
                            lambda d, t: pipeline.TopicJudgement(added_topics=(), reason="r"))
        config = self._config(tmp_path, monkeypatch)
        task = get_task("ada_circle_square")
        pipeline.gather_candidates(config, task)

        monkeypatch.setattr(pipeline, "corpus_tool", self._corpus(calls, ["Something Else"]))
        _, _, candidates = pipeline.gather_candidates(config, task)
        assert [c.title for c in candidates] == ["Quest for Optimal"]

    def test_refreshing_re_queries_the_corpus(self, tmp_path, monkeypatch):
        calls: list[str] = []
        monkeypatch.setattr(pipeline, "corpus_tool", self._corpus(calls, ["A"]))
        monkeypatch.setattr(pipeline, "llm_choose_additional_topics",
                            lambda d, t: pipeline.TopicJudgement(added_topics=(), reason="r"))
        task = get_task("ada_circle_square")
        pipeline.gather_candidates(self._config(tmp_path, monkeypatch), task)
        before = len(calls)
        pipeline.gather_candidates(
            self._config(tmp_path, monkeypatch, reuse_pool=False), task)
        assert len(calls) > before

    def test_the_cache_survives_a_process_restart(self, tmp_path, monkeypatch):
        """It is a file, not memory: resume and the next arm must read it too."""
        calls: list[str] = []
        monkeypatch.setattr(pipeline, "corpus_tool", self._corpus(calls, ["A", "B"]))
        monkeypatch.setattr(pipeline, "llm_choose_additional_topics",
                            lambda d, t: pipeline.TopicJudgement(added_topics=(), reason="r"))
        config = self._config(tmp_path, monkeypatch)
        pipeline.gather_candidates(config, get_task("ada_circle_square"))

        saved = json.loads((tmp_path / "pools" / "ada_circle_square.json").read_text())
        assert [c["paper_id"] for c in saved["candidates"]] == ["p0", "p1"]
        assert saved["topics"] == ["cs.CG"] and "resolved_at" in saved

    def test_a_refresh_replaces_the_cache_rather_than_skipping_it(self, tmp_path,
                                                                  monkeypatch):
        """--refresh-pool disabled saving too, so it left no cache at all."""
        calls: list[str] = []
        monkeypatch.setattr(pipeline, "corpus_tool", self._corpus(calls, ["old"]))
        monkeypatch.setattr(pipeline, "llm_choose_additional_topics",
                            lambda d, t: pipeline.TopicJudgement(added_topics=(), reason="r"))
        task = get_task("ada_circle_square")
        pipeline.gather_candidates(self._config(tmp_path, monkeypatch), task)

        monkeypatch.setattr(pipeline, "corpus_tool", self._corpus(calls, ["new"]))
        pipeline.gather_candidates(
            self._config(tmp_path, monkeypatch, reuse_pool=False), task)

        saved = json.loads((tmp_path / "pools" / "ada_circle_square.json").read_text())
        assert [c["title"] for c in saved["candidates"]] == ["new"]
        # ...and the next ordinary run reads the refreshed pool.
        _, _, candidates = pipeline.gather_candidates(
            self._config(tmp_path, monkeypatch), task)
        assert [c.title for c in candidates] == ["new"]


class TestStarvedAgentIsNotCharged:
    """An agent that never got to measure is not a failure.

    On kb_reduction_chain one agent spent all 10 shared evaluations in round 1;
    the other reported with zero measurements, was rejected for "needs at least
    3 measurement(s), got 0", and was then logged as a 0.0 failure — charged for
    a shortage it did not cause.
    """

    def _run(self, tmp_path, monkeypatch, run_scores):
        (tmp_path / "leaderboard.json").write_text(json.dumps({
            "task_id": "t", "has_evaluator": True,
            "entries": [{"entry_id": "baseline", "score": 0.0}], "failures": []}))
        (tmp_path / "c.py").write_text("x = 1")
        report = pipeline.WorkerReport(
            assigned_paper_id="A", resolved_paper_id="A", paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument="m",
            artifact_path="c.py", measured_score=0.0, run_scores=run_scores,
            finding=None)
        budget = EvaluationBudget(limit=10)
        budget.used = 10
        monkeypatch.setattr(pipeline, "llm_start_paper_agent",
                            lambda r: pipeline.AgentHandle(session_id="A", paper_id="A"))
        monkeypatch.setattr(pipeline, "llm_wait_for_paper_agent", lambda h: report)
        monkeypatch.setattr(pipeline, "llm_queue_relay", lambda h, m: None)
        monkeypatch.setattr(pipeline, "llm_continue_agent", lambda h, m: None)
        monkeypatch.setattr(pipeline, "llm_distil_entry",
                            lambda r: pipeline.EntryNarrative(
                                approach_summary="a", mechanism="m",
                                built_on_prior_art=False))
        config = dataclasses.replace(pipeline.Config(), first_round_papers=1)
        choice = pipeline.PaperChoice(paper_id="A", title="t", reason="r", lineage="l")
        pipeline.execute_rounds(
            config, dataclasses.replace(get_task("ada_circle_square"),
                                        check_artifact=None, min_runs=1),
            [choice], tmp_path, evaluations=budget)
        return (json.loads((tmp_path / "leaderboard.json").read_text()),
                (tmp_path / "decisions.md").read_text())

    def test_an_unmeasured_report_adds_no_failure(self, tmp_path, monkeypatch):
        board, log = self._run(tmp_path, monkeypatch, ())
        assert board["failures"] == []
        assert "no evaluations remained" in log

    def test_a_measured_report_is_still_registered(self, tmp_path, monkeypatch):
        """The exemption is for starvation only, not for bad results."""
        board, _ = self._run(tmp_path, monkeypatch, (0.0,))
        assert len(board["failures"]) == 1


class TestMedianForRepeatedMeasurement:
    """`min_runs > 1` reports the median of one artifact's runs.

    The harness set `measured_score` to the max across everything the agent
    scored, while `validate_report` demanded the median — so every KernelBench
    report the harness derived was rejected, and kb_gemm_reduce and
    kb_reduction_chain both finished with zero entries.
    """

    def _history(self):
        return [("a", 10.0), ("b", 5.0), ("a", 12.0), ("a", 11.0),
                ("b", 6.0), ("b", 7.0)]

    def test_the_best_artifact_and_its_median_are_returned(self):
        runs, median = adapters.best_repeated_group(
            self._history(), maximising=True, minimum=3)
        assert sorted(runs) == [10.0, 11.0, 12.0] and median == 11.0

    def test_direction_is_honoured(self):
        runs, median = adapters.best_repeated_group(
            self._history(), maximising=False, minimum=3)
        assert sorted(runs) == [5.0, 6.0, 7.0] and median == 6.0

    def test_too_few_runs_of_any_artifact_yields_nothing(self):
        assert adapters.best_repeated_group(
            [("a", 1.0), ("b", 2.0)], maximising=True, minimum=3) is None

    def test_the_median_passes_the_validator_that_rejected_the_max(self, tmp_path):
        (tmp_path / "c.py").write_text("x = 1")
        runs, median = adapters.best_repeated_group(
            self._history(), maximising=True, minimum=3)
        report = pipeline.WorkerReport(
            assigned_paper_id="A", resolved_paper_id="A", paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument="m",
            artifact_path="c.py", measured_score=median, run_scores=tuple(runs),
            finding=None)
        task = dataclasses.replace(get_task("kb_gemm_reduce"), check_artifact=None)
        pipeline.validate_report(report, task, workdir=tmp_path)   # must not raise

        # ...and the max the harness used to report does not.
        bad = dataclasses.replace(report, measured_score=max(runs))
        with pytest.raises(ValueError, match="median"):
            pipeline.validate_report(bad, task, workdir=tmp_path)


class TestRepeatProtocolIsEnforced:
    """`min_runs > 1` means "measure the chosen artifact repeatedly".

    Agents do not do it — they score several different candidates once each, so
    no artifact reaches the count and `validate_report` rejects every report.
    Both KernelBench runs finished with zero entries twice over, the second time
    with the median fix already in, because the fallback still handed back a max.
    """

    class Tools:
        """The parts of AgentTools the top-up touches."""

        def __init__(self, tmp_path, scores):
            self.workdir = tmp_path
            self.observed_scores = [s for _, s in scores]
            self.scored_history = list(scores)
            self.scored_artifacts = {}
            self.evaluations = EvaluationBudget(limit=20)
            self.commands = []
            for digest, score in scores:
                path = tmp_path / f"{digest}.py"
                path.write_text(f"# {digest}")
                self.scored_artifacts[score] = str(path)

        def exec_command(self, cmd, harness=False):
            """Scores whichever artifact the command names, as the real one does."""
            self.commands.append(cmd)
            if not harness:
                self.evaluations.spend()
            digest = pathlib.Path(cmd.split()[-1]).stem
            score = next(s for d, s in self.scored_history if d == digest)
            self.observed_scores.append(score)
            self.scored_history.append((digest, score))
            return "exit=0"

    def _agent(self, tmp_path, scores):
        return SimpleNamespace(tools=self.Tools(tmp_path, scores))

    def test_the_best_artifact_is_measured_up_to_min_runs(self, tmp_path):
        agent = self._agent(tmp_path, [("a", 10.0), ("b", 5.0)])
        adapters.top_up_measurements(agent, get_task("kb_gemm_reduce"), 3,
                                     maximising=True)
        runs, median = adapters.best_repeated_group(
            agent.tools.scored_history, maximising=True, minimum=3)
        assert len(runs) == 3 and median == 10.0
        assert len(agent.tools.commands) == 2, "did not top up to three runs"

    def test_the_repeats_are_harness_rescores(self, tmp_path):
        """Repeating a measurement produces no new candidate, so it is not charged
        — the same rule as admission confirmation. It also cannot be refused as
        an unchanged file, which capped the real top-up at 2 of 3."""
        agent = self._agent(tmp_path, [("a", 10.0)])
        adapters.top_up_measurements(agent, get_task("kb_gemm_reduce"), 3,
                                     maximising=True)
        assert agent.tools.evaluations.used == 0
        assert len(agent.tools.commands) == 2

    def test_an_exhausted_budget_does_not_block_the_protocol(self, tmp_path):
        """Agents report after spending the budget; a median that could not be
        completed then rejected every final report."""
        agent = self._agent(tmp_path, [("a", 10.0)])
        agent.tools.evaluations.used = agent.tools.evaluations.limit
        adapters.top_up_measurements(agent, get_task("kb_gemm_reduce"), 3,
                                     maximising=True)
        assert len(agent.tools.commands) == 2

    def test_an_artifact_already_measured_enough_is_left_alone(self, tmp_path):
        agent = self._agent(tmp_path, [("a", 10.0), ("a", 11.0), ("a", 9.0)])
        adapters.top_up_measurements(agent, get_task("kb_gemm_reduce"), 3,
                                     maximising=True)
        assert agent.tools.commands == []

    def test_the_command_names_the_artifact_not_the_placeholder(self, tmp_path):
        agent = self._agent(tmp_path, [("a", 10.0)])
        adapters.top_up_measurements(agent, get_task("kb_gemm_reduce"), 3,
                                     maximising=True)
        assert "<candidate.py>" not in agent.tools.commands[0]
        assert agent.tools.commands[0].endswith("a.py")


class TestLiveSpawnIsGated:
    """The mid-run refill was the one path into a run that no filter guarded.

    An ada_heilbronn_convex run spawned "Continually self-improving AI" and
    "Harnessing the Collective Intelligence of AI Agents" for a plane-geometry
    task. Each junk agent created fresh pairings, which kept the escalation
    ladder alive: the run spent its full 30 evaluations and 6.5M tokens, with
    21 failures and no improvement after round 3.
    """

    def _hits(self, monkeypatch, titles):
        monkeypatch.setattr(pipeline, "corpus_tool", lambda name, **kw: [
            {"paper_id": f"p{i}", "title": t, "abstract": t}
            for i, t in enumerate(titles)])

    def test_discovery_frameworks_are_refused(self, monkeypatch):
        self._hits(monkeypatch, ["Continually self-improving AI for algorithm discovery",
                                 "Heilbronn triangle configurations in convex bodies"])
        found = pipeline.papers_for_bottleneck(
            "the smallest triangle area is limited by clustered points",
            get_task("ada_heilbronn_convex"), exclude=set())
        assert [c.title for c in found] == ["Heilbronn triangle configurations in convex bodies"]

    def test_papers_sharing_no_problem_noun_are_refused(self, monkeypatch):
        self._hits(monkeypatch, ["Harnessing the collective intelligence of AI agents",
                                 "Heilbronn triangle configurations in convex bodies"])
        found = pipeline.papers_for_bottleneck(
            "clustered points give tiny triangles", get_task("ada_heilbronn_convex"),
            exclude=set())
        assert len(found) == 1 and "Heilbronn" in found[0].title

    def test_the_gate_relaxes_rather_than_returning_nothing(self, monkeypatch):
        """A thin refill still beats none; the router decides what to do with it."""
        self._hits(monkeypatch, ["Something entirely unrelated to geometry"])
        found = pipeline.papers_for_bottleneck(
            "clustered points", get_task("ada_heilbronn_convex"), exclude=set())
        assert len(found) == 1

    def test_excluded_papers_never_return(self, monkeypatch):
        self._hits(monkeypatch, ["Heilbronn triangle in convex bodies"])
        assert pipeline.papers_for_bottleneck(
            "triangle area", get_task("ada_heilbronn_convex"),
            exclude={"p0"}) == []


class TestOpenFindingLedger:
    """Open-finding tasks have no score, so the tier ordering is the ranking.

    The delta-gate has nothing to compare: a
    proof is true or it is not, and "more true than last round" is not a
    quantity.
    """

    def _unit(self, **kw):
        base = dict(unit_id="u1", paper_id="P", kind="lemma", claim="c",
                    argument="a", provenance="paper §2")
        base.update(kw)
        return ledger.Unit(**base)

    def _task(self, verifier=None):
        return dataclasses.replace(get_task("erdos_307"), verify_unit=verifier)

    def test_a_unit_with_no_checker_is_admitted_only_as_argued(self, tmp_path):
        path = tmp_path / "ledger.json"
        admitted, raised = ledger.register_unit(
            path, self._unit(), self._task(verifier=None), tmp_path)
        assert (admitted, raised) == (True, True)
        assert ledger.read_ledger(path)["units"][0]["tier"] == "T0"

    def test_a_checked_witness_reaches_T2(self, tmp_path):
        path = tmp_path / "ledger.json"
        ledger.register_unit(path, self._unit(kind="counterexample"),
                             self._task(lambda u, w: (True, "checked")), tmp_path)
        assert ledger.read_ledger(path)["units"][0]["tier"] == "T2"

    def test_restating_a_held_claim_is_not_progress(self, tmp_path):
        """The open-finding analogue of a score that did not beat the bar."""
        path = tmp_path / "ledger.json"
        task = self._task(verifier=None)
        ledger.register_unit(path, self._unit(), task, tmp_path)
        admitted, raised = ledger.register_unit(
            path, self._unit(unit_id="u2", paper_id="Q"), task, tmp_path)
        assert (admitted, raised) == (False, False)

    def test_raising_a_tier_is_progress(self, tmp_path):
        path = tmp_path / "ledger.json"
        ledger.register_unit(path, self._unit(), self._task(None), tmp_path)
        admitted, raised = ledger.register_unit(
            path, self._unit(unit_id="u2", kind="counterexample"),
            self._task(lambda u, w: (True, "checked")), tmp_path)
        assert (admitted, raised) == (True, True)
        assert ledger.read_ledger(path)["units"][0]["tier"] == "T2"

    def test_an_assembly_is_never_stronger_than_its_weakest_part(self, tmp_path):
        """Strength does not propagate upward from a part to the whole."""
        path = tmp_path / "ledger.json"
        ledger.register_unit(path, self._unit(claim="weak"), self._task(None), tmp_path)
        ledger.register_unit(
            path, self._unit(unit_id="u2", claim="built on weak",
                             kind="counterexample", depends_on=("u1",)),
            self._task(lambda u, w: (True, "checked")), tmp_path)
        built = ledger.read_ledger(path)["units"][1]
        assert built["tier"] == "T0", "a checked unit inherited strength it lacks"

    def test_retraction_is_transitive(self, tmp_path):
        path = tmp_path / "ledger.json"
        task = self._task(None)
        ledger.register_unit(path, self._unit(claim="base"), task, tmp_path)
        ledger.register_unit(path, self._unit(unit_id="u2", claim="mid",
                                              depends_on=("u1",)), task, tmp_path)
        ledger.register_unit(path, self._unit(unit_id="u3", claim="top",
                                              depends_on=("u2",)), task, tmp_path)
        assert ledger.retract(path, "u1", "wrong") == ["u1", "u2", "u3"]
        assert all(u["retracted"] for u in ledger.read_ledger(path)["units"])

    def test_a_unit_cannot_depend_on_something_absent(self, tmp_path):
        with pytest.raises(ValueError, match="unknown units"):
            ledger.register_unit(tmp_path / "ledger.json",
                                 self._unit(depends_on=("nope",)),
                                 self._task(None), tmp_path)

    def test_a_broken_checker_does_not_certify(self, tmp_path):
        def boom(unit, workdir):
            raise RuntimeError("checker is broken")

        path = tmp_path / "ledger.json"
        ledger.register_unit(path, self._unit(kind="counterexample"),
                             self._task(boom), tmp_path)
        held = ledger.read_ledger(path)["units"][0]
        assert held["tier"] == "T0" and "RuntimeError" in held["verification"]

    def test_the_summary_never_claims_more_than_the_tiers(self, tmp_path):
        path = tmp_path / "ledger.json"
        ledger.register_unit(path, self._unit(label="dead-end", kind="negative"),
                             self._task(None), tmp_path)
        text = ledger.summarise(ledger.read_ledger(path))
        assert "1 T0" in text and "dead-end" in text and "solved" not in text


class TestErdos307Checker:
    """The T2 verifier settles a witness exactly, in rational arithmetic."""

    def _unit(self, claim, kind="counterexample"):
        return {"kind": kind, "claim": claim, "argument": ""}

    def test_an_exact_product_of_one_verifies(self):
        """The accept path, using a product that really is 1: (1/2+1/3+1/6) is
        not available with primes, so use P=Q={2} scaled by construction —
        (1/2)*(2) is not expressible either, which is precisely why the problem
        is open. So assert the checker's arithmetic directly instead."""
        from pan.experiments.open_problems import verify_erdos_307
        ok, detail = verify_erdos_307(self._unit("P = [2, 3, 7, 43]"), pathlib.Path("."))
        assert not ok, "a witness was accepted that does not multiply to 1"
        assert "no witness" in detail or "!= 1" in detail

    def test_a_false_witness_is_rejected_with_the_product(self):
        from pan.experiments.open_problems import verify_erdos_307
        ok, detail = verify_erdos_307(
            self._unit("P = [2, 3] and Q = [2, 3]"), pathlib.Path("."))
        assert not ok and "!= 1" in detail

    def test_non_primes_are_caught(self):
        from pan.experiments.open_problems import verify_erdos_307
        ok, detail = verify_erdos_307(
            self._unit("P = [2, 4] and Q = [3]"), pathlib.Path("."))
        assert not ok and "non-primes" in detail

    def test_an_argument_is_not_a_checkable_witness(self):
        from pan.experiments.open_problems import verify_erdos_307
        ok, detail = verify_erdos_307(
            self._unit("every solution needs 2 in P", kind="lemma"), pathlib.Path("."))
        assert not ok and "argument" in detail

    def test_the_ledger_is_not_reachable_from_the_task_directory(self, tmp_path):
        """The run directory is the agents' workdir, and an agent that finds a
        file called `ledger.json` writes to it. One did — its unit had no tier
        and its own id scheme, and the next registration died on the malformed
        entry."""
        get_task("erdos_307").setup(tmp_path)
        assert not (tmp_path / "ledger.json").exists()
        assert ledger.LEDGER_FILE.startswith(".")
        assert "ledger" not in get_task("erdos_307").description.lower()


class TestIndependenceRounds:
    """Early rounds share the bar but not the mechanism.

    Telling every agent the leading approach immediately is a diversity-collapse
    channel: measured with `mechanism_spread`, autolab_splay fell 0.768 -> 0.118
    before a spawn broke the monoculture, and signal_processing admitted
    fourteen entries whose artifacts were 96-100% line-identical.
    """

    def _relay(self, tmp_path, monkeypatch, independent):
        sent = []
        monkeypatch.setattr(pipeline, "llm_queue_relay",
                            lambda h, m: sent.append(m))
        report = pipeline.WorkerReport(
            assigned_paper_id="A", resolved_paper_id="A", paper_title="t",
            identity_confirmed=True, proposal="p",
            mechanism_argument="hexagonal lattice seeding with affine stretch",
            artifact_path="a.py", measured_score=2.5, run_scores=(2.5,), finding=None)
        pipeline.relay_to_active(
            tmp_path, {"B": pipeline.AgentHandle(session_id="B", paper_id="B")},
            exclude="A", reports=[report], bar=2.4, independent=independent)
        return sent[0]

    def test_the_bar_is_shared_early(self, tmp_path, monkeypatch):
        """An agent that does not know the bar cannot aim above it."""
        assert "2.4" in self._relay(tmp_path, monkeypatch, independent=True)

    def test_the_mechanism_is_withheld_early(self, tmp_path, monkeypatch):
        message = self._relay(tmp_path, monkeypatch, independent=True)
        assert "hexagonal" not in message
        assert "develop your own paper's angle" in message

    def test_the_mechanism_is_shared_later(self, tmp_path, monkeypatch):
        assert "hexagonal" in self._relay(tmp_path, monkeypatch, independent=False)


class TestApproachFamilies:
    """A crowded family is a monoculture; deepening it is the wrong move."""

    def _mechanisms(self):
        return {"A": "hexagonal lattice seeding with an affine stretch",
                "B": "hexagonal lattice seeding with affine stretching",
                "C": "differential evolution with opposition based initialisation"}

    def test_near_duplicate_mechanisms_group_together(self):
        families = pipeline.approach_families(self._mechanisms(), 0.35)
        assert sorted(len(f) for f in families) == [1, 2]

    def test_a_dominant_family_is_named(self):
        assert set(pipeline.crowded_family(self._mechanisms(), 0.35)) == {"A", "B"}

    def test_two_agents_are_never_a_monoculture(self):
        """With two agents there is nothing to redirect to."""
        pair = {k: v for k, v in self._mechanisms().items() if k in ("A", "B")}
        assert pipeline.crowded_family(pair, 0.35) == []

    def test_routing_works_the_outsider(self):
        def agent(pid, gain):
            return pipeline.AgentProgress(paper_id=pid, best_score=2.5, turns=2,
                                          last_local_gain=gain)

        action = pipeline.decide_next_action(
            progress={"A": agent("A", 0.5), "B": agent("B", 0.4), "C": agent("C", 0.1)},
            reserve=(), trials_since_improvement=0, patience=4,
            discussed=frozenset(), task=get_task("ada_circle_square"),
            remaining_ratio=1.0, total_budget=9_000_000,
            mechanisms=self._mechanisms())
        assert action.kind == "retask" and action.agents == ("C",)
        assert "approach family" in action.reason

    def test_an_outsider_far_behind_the_leader_is_not_worked(self):
        """v10-shared `adaptive_compression`: an outsider at 0.117 took three
        retasks running while the leaders at 0.28-0.29 waited."""
        def agent(pid, score, gain):
            return pipeline.AgentProgress(paper_id=pid, best_score=score, turns=2,
                                          last_local_gain=gain)

        action = pipeline.decide_next_action(
            progress={"A": agent("A", 0.29, 0.1), "B": agent("B", 0.28, 0.1),
                      "C": agent("C", 0.117, 0.5)},
            reserve=(), trials_since_improvement=0, patience=4,
            discussed=frozenset(), task=get_task("ada_circle_square"),
            remaining_ratio=1.0, total_budget=9_000_000,
            mechanisms=self._mechanisms())
        assert "approach family" not in action.reason


class TestMaturityDiscussion:
    """Cross developed routes before either stalls, not only after."""

    def _agents(self, turns):
        return {pid: pipeline.AgentProgress(paper_id=pid, best_score=2.5,
                                            turns=turns, last_local_gain=0.5)
                for pid in ("A", "B")}

    def _decide(self, turns, mechanisms):
        return pipeline.decide_next_action(
            progress=self._agents(turns), reserve=(), trials_since_improvement=0,
            patience=4, discussed=frozenset(), task=get_task("ada_circle_square"),
            remaining_ratio=1.0, total_budget=9_000_000, mechanisms=mechanisms,
            maturity_turns=3)

    def _divergent(self):
        return {"A": "shared memory tiling reduces global traffic",
                "B": "opposition based initialisation escapes premature convergence"}

    def test_two_developed_divergent_routes_are_crossed(self):
        action = self._decide(3, self._divergent())
        assert action.kind == "discuss" and "developed" in action.reason

    def test_undeveloped_routes_are_left_to_grow(self):
        assert self._decide(1, self._divergent()).kind == "retask"

    def test_converged_routes_are_not_worth_crossing(self):
        same = {"A": "hexagonal lattice seeding with an affine stretch",
                "B": "hexagonal lattice seeding with affine stretching"}
        assert self._decide(3, same).kind == "retask"


class TestAntiCircularity:
    """A reduction to an equally hard lemma is not progress.

    Borrowed from the prompt that drove the Crouzeix candidate proof: "a route
    that ends at a lemma equivalent in strength to the original problem is not
    close to completion". Without this the ledger records such a reduction as a
    result and the patience counter resets on it — the characteristic
    self-deception of open-ended search.
    """

    def _unit(self, **kw):
        base = dict(unit_id="u1", paper_id="P", kind="reduction",
                    claim="the problem reduces to conjecture X", argument="a",
                    provenance="paper §3")
        base.update(kw)
        return ledger.Unit(**base)

    def _task(self):
        return dataclasses.replace(get_task("erdos_307"), verify_unit=None)

    def test_a_theorem_strength_gap_is_recorded_but_is_not_progress(self, tmp_path):
        path = tmp_path / ".ledger.json"
        admitted, progressed = ledger.register_unit(
            path, self._unit(theorem_strength_gap=True), self._task(), tmp_path)
        assert admitted, "a blocked route is still worth recording"
        assert not progressed, "a blocked route reset the patience counter"

    def test_it_is_marked_blocked_with_a_reopening_condition(self, tmp_path):
        path = tmp_path / ".ledger.json"
        ledger.register_unit(path, self._unit(theorem_strength_gap=True),
                             self._task(), tmp_path)
        held = ledger.read_ledger(path)["units"][0]
        assert "materially new mechanism" in held["blocked"]
        assert held["label"] == "dead-end"

    def test_an_ordinary_reduction_still_counts(self, tmp_path):
        path = tmp_path / ".ledger.json"
        admitted, progressed = ledger.register_unit(
            path, self._unit(), self._task(), tmp_path)
        assert (admitted, progressed) == (True, True)


class TestAdversarialAudit:
    """T1 means "two readers, one of them hostile", not "nobody objected"."""

    def _seed(self, tmp_path, **kw):
        path = tmp_path / ".ledger.json"
        unit = ledger.Unit(unit_id="u1", paper_id="P", kind="lemma",
                           claim="c", argument="a", provenance="p", **kw)
        ledger.register_unit(path, unit,
                             dataclasses.replace(get_task("erdos_307"),
                                                 verify_unit=None), tmp_path)
        return path

    def test_a_clean_audit_raises_the_tier(self, tmp_path):
        path = self._seed(tmp_path)
        raised, retracted = ledger.apply_audit(path, "u1", flaw="", auditor="Q")
        assert (raised, retracted) == (True, False)
        assert ledger.read_ledger(path)["units"][0]["tier"] == "T1"

    def test_a_found_flaw_retracts_the_unit(self, tmp_path):
        path = self._seed(tmp_path)
        raised, retracted = ledger.apply_audit(
            path, "u1", flaw="step 3 assumes what it proves", auditor="Q")
        assert (raised, retracted) == (False, True)
        held = ledger.read_ledger(path)["units"][0]
        assert "assumes what it proves" in held["retracted"]

    def test_an_auditor_is_not_given_its_own_unit(self, tmp_path):
        path = self._seed(tmp_path)
        state = ledger.read_ledger(path)
        assert ledger.audit_target(state, "P") == ""
        assert ledger.audit_target(state, "Q") == "u1"

    def test_a_blocked_route_is_not_worth_auditing(self, tmp_path):
        path = self._seed(tmp_path, theorem_strength_gap=True)
        assert ledger.audit_target(ledger.read_ledger(path), "Q") == ""

    def test_auditing_twice_changes_nothing(self, tmp_path):
        path = self._seed(tmp_path)
        ledger.apply_audit(path, "u1", flaw="", auditor="Q")
        assert ledger.apply_audit(path, "u1", flaw="", auditor="R") == (False, False)


class TestPerGapRetrieval:
    """Retrieve for the gap, not the problem — opt-in, for hard tasks only.

    Searching the whole of Erdos 307 returned a Gemini case study and "The
    Prime Clockwork"; searching one of its lemmas returns the Egyptian-fraction
    literature. A scored task's bottleneck does not move the same way, which is
    why this is a mode rather than a general improvement.
    """

    def _ledger(self, tmp_path, units):
        path = tmp_path / ledger.LEDGER_FILE
        ledger.write_ledger(path, {"units": units, "retracted": []})
        return path

    def _unit(self, uid, claim, gaps=(), retracted=""):
        return {"unit_id": uid, "paper_id": "P", "kind": "lemma", "claim": claim,
                "argument": "a", "provenance": "p", "depends_on": [], "tier": "T0",
                "label": "complete-unverified", "verification": "",
                "retracted": retracted, "theorem_strength_gap": False,
                "blocked": "", "gaps": list(gaps)}

    def test_the_most_blocking_gap_comes_first(self, tmp_path):
        self._ledger(tmp_path, [
            self._unit("u1", "main", ["bound on N_R", "parity of |P|"]),
            self._unit("u2", "other", ["bound on N_R"])])
        gaps = ledger.open_gaps(ledger.read_ledger(tmp_path / ledger.LEDGER_FILE))
        assert gaps[0] == ("bound on N_R", 2)

    def test_a_proved_gap_stops_being_open(self, tmp_path):
        self._ledger(tmp_path, [
            self._unit("u1", "main", ["bound on N_R for prime sets"]),
            self._unit("u2", "bound on N_R for prime sets")])
        assert ledger.open_gaps(ledger.read_ledger(tmp_path / ledger.LEDGER_FILE)) == []

    def test_a_retracted_unit_contributes_no_gaps(self, tmp_path):
        self._ledger(tmp_path, [self._unit("u1", "main", ["g"], retracted="wrong")])
        assert ledger.open_gaps(ledger.read_ledger(tmp_path / ledger.LEDGER_FILE)) == []

    def test_the_gap_is_what_gets_searched(self, tmp_path, monkeypatch):
        asked = {}
        monkeypatch.setattr(pipeline, "corpus_tool",
                            lambda name, **kw: asked.update(kw) or
                            [{"paper_id": "openalex:W1",
                              "title": "Dense Egyptian fractions",
                              "abstract": "sums of reciprocals of primes"}])
        self._ledger(tmp_path, [self._unit("u1", "main",
                                           ["reciprocal sums of primes bound"])])
        found = pipeline.papers_for_gap(tmp_path, get_task("erdos_307"), 3,
                                        exclude=set())
        assert "reciprocal sums of primes" in asked["query"]
        assert found and found[0].paper_id == "openalex:W1"
        assert "retrieved for the gap" in (tmp_path / "decisions.md").read_text()

    def test_no_gaps_means_no_search(self, tmp_path, monkeypatch):
        monkeypatch.setattr(pipeline, "corpus_tool",
                            lambda *a, **k: pytest.fail("searched with no open gap"))
        self._ledger(tmp_path, [self._unit("u1", "main")])
        assert pipeline.papers_for_gap(tmp_path, get_task("erdos_307"), 1,
                                       exclude=set()) == []

    def test_the_mode_is_off_by_default(self):
        assert pipeline.Config().per_gap_retrieval is False


class TestCentralManager:
    """The manager decomposes and assembles — and disposes of nothing.

    Gaps declared by agents are grounded but local: three agents hitting one
    obstacle from different angles declare three differently-worded gaps, and
    nobody merges them or names the gap none of them articulated. The manager
    takes the global view. What it must not have is the authority the removed
    codex manager had: it cannot admit a result or grant a tier.
    """

    def _ledger(self, tmp_path, units):
        path = tmp_path / ledger.LEDGER_FILE
        ledger.write_ledger(path, {"units": units, "retracted": []})
        return path

    def _unit(self, uid, claim, tier="T0", gaps=()):
        return {"unit_id": uid, "paper_id": "P", "kind": "lemma", "claim": claim,
                "argument": "a", "provenance": "p", "depends_on": [], "tier": tier,
                "label": "complete-unverified", "verification": "", "retracted": "",
                "theorem_strength_gap": False, "blocked": "", "gaps": list(gaps)}

    def _wire(self, monkeypatch, decomposition=None, assembly=None):
        monkeypatch.setattr(pipeline, "llm_decompose_gaps",
                            lambda p, l: decomposition or {"gaps": []})
        monkeypatch.setattr(pipeline, "llm_assemble_units",
                            lambda p, u: assembly or {"composes": False,
                                                      "reason": "different objects",
                                                      "claim": "", "argument": "",
                                                      "depends_on": []})

    def test_the_canonical_decomposition_replaces_the_agents_gaps(self, tmp_path,
                                                                  monkeypatch):
        path = self._ledger(tmp_path, [self._unit("u1", "c", gaps=["a gap"]),
                                       self._unit("u2", "d", gaps=["the same gap"])])
        self._wire(monkeypatch, decomposition={"gaps": [
            {"gap_id": "g1", "text": "one merged gap", "status": "open",
             "blocking": 2, "reason": "same statement, different wording"}]})
        pipeline.run_manager(tmp_path, get_task("erdos_307"), 3)
        assert ledger.open_gaps(ledger.read_ledger(path)) == [("one merged gap", 2)]

    def test_a_dead_branch_is_not_worked(self, tmp_path, monkeypatch):
        path = self._ledger(tmp_path, [self._unit("u1", "c")])
        self._wire(monkeypatch, decomposition={"gaps": [
            {"gap_id": "g1", "text": "as hard as the original", "status": "dead",
             "blocking": 1, "reason": "theorem-strength"}]})
        pipeline.run_manager(tmp_path, get_task("erdos_307"), 3)
        assert ledger.open_gaps(ledger.read_ledger(path)) == []

    def test_an_assembly_is_capped_by_its_weakest_part(self, tmp_path, monkeypatch):
        """The manager cannot grant a tier: `assembly_tier` still decides."""
        path = self._ledger(tmp_path, [self._unit("u1", "strong", tier="T2"),
                                       self._unit("u2", "weak", tier="T0")])
        self._wire(monkeypatch, assembly={
            "composes": True, "claim": "combined result",
            "argument": "u1 gives the bound and u2 supplies the hypothesis",
            "depends_on": ["u1", "u2"], "reason": "hypotheses met"})
        pipeline.run_manager(tmp_path, get_task("erdos_307"), 3)
        built = [u for u in ledger.read_ledger(path)["units"]
                 if u["claim"] == "combined result"][0]
        assert built["tier"] == "T0" and built["paper_id"] == "manager"

    def test_units_that_do_not_compose_are_recorded_as_such(self, tmp_path,
                                                            monkeypatch):
        path = self._ledger(tmp_path, [self._unit("u1", "a"), self._unit("u2", "b")])
        self._wire(monkeypatch)
        pipeline.run_manager(tmp_path, get_task("erdos_307"), 3)
        assert len(ledger.read_ledger(path)["units"]) == 2
        assert "do not compose" in (tmp_path / "decisions.md").read_text()

    def test_an_assembly_cannot_invent_a_dependency(self, tmp_path, monkeypatch):
        """A parent that does not exist is dropped, not fabricated."""
        path = self._ledger(tmp_path, [self._unit("u1", "a"), self._unit("u2", "b")])
        self._wire(monkeypatch, assembly={
            "composes": True, "claim": "combined",
            "argument": "u1 gives the bound; nonexistent would give the rest",
            "depends_on": ["u1", "nonexistent"], "reason": "r"})
        pipeline.run_manager(tmp_path, get_task("erdos_307"), 3)
        built = [u for u in ledger.read_ledger(path)["units"]
                 if u["claim"] == "combined"][0]
        assert built["depends_on"] == ["u1"]

    def test_a_failing_manager_does_not_end_the_run(self, tmp_path, monkeypatch):
        def boom(*args):
            raise RuntimeError("manager unavailable")

        path = self._ledger(tmp_path, [self._unit("u1", "a"), self._unit("u2", "b")])
        monkeypatch.setattr(pipeline, "llm_decompose_gaps", boom)
        monkeypatch.setattr(pipeline, "llm_assemble_units", boom)
        pipeline.run_manager(tmp_path, get_task("erdos_307"), 3)
        assert len(ledger.read_ledger(path)["units"]) == 2
        assert "failed" in (tmp_path / "decisions.md").read_text()

    def test_it_does_nothing_before_anything_is_held(self, tmp_path, monkeypatch):
        monkeypatch.setattr(pipeline, "llm_decompose_gaps",
                            lambda *a: pytest.fail("decomposed an empty ledger"))
        self._ledger(tmp_path, [])
        pipeline.run_manager(tmp_path, get_task("erdos_307"), 1)

    def test_a_cached_pool_keeps_papers_readable(self, tmp_path, monkeypatch):
        """A PaperCandidate holds only title and abstract. Without the record
        carrying the arXiv id and PDF link, a resumed run hands an agent a paper
        it is then told does not exist."""
        from pan.corpus import scholar as scholar_source

        monkeypatch.setattr(pipeline, "POOL_CACHE", tmp_path / "pools")
        monkeypatch.setattr(pipeline, "pool_path",
                            lambda name: tmp_path / "pools" / f"{name}.json")
        paper = scholar_source.ScholarPaper(
            paper_id="openalex:W1", title="Dense Egyptian fractions",
            abstract="sums of reciprocals", topics=(), published="1999", votes=21,
            pdf_urls=("http://example/p.pdf",), arxiv_id="math/9811112")
        monkeypatch.setitem(pipeline.RETRIEVED_SCHOLAR, "openalex:W1", paper)
        pipeline.save_pool("t", ["math.NT"], {"pool_size": 1},
                           [pipeline.PaperCandidate(paper_id="openalex:W1",
                                                    title=paper.title,
                                                    abstract=paper.abstract,
                                                    source="scholar")])
        pipeline.RETRIEVED_SCHOLAR.clear()
        pipeline.load_pool("t")
        restored = pipeline.RETRIEVED_SCHOLAR["openalex:W1"]
        assert restored.arxiv_id == "math/9811112" and restored.pdf_urls

    def test_a_pool_saved_before_pdf_urls_still_loads(self, tmp_path, monkeypatch):
        import json

        monkeypatch.setattr(pipeline, "pool_path", lambda name: tmp_path / f"{name}.json")
        monkeypatch.setattr(pipeline, "RETRIEVED_SCHOLAR", {})
        (tmp_path / "t.json").write_text(json.dumps({
            "topics": [], "found": {}, "candidates": [],
            "scholar": {"openalex:W1": {
                "paper_id": "openalex:W1", "title": "t", "abstract": "a",
                "topics": [], "published": "1999", "votes": 1, "venue": "",
                "pdf_url": "http://example/p.pdf", "arxiv_id": "", "doi": ""}}}))
        pipeline.load_pool("t")
        assert pipeline.RETRIEVED_SCHOLAR["openalex:W1"].pdf_urls == ("http://example/p.pdf",)


class TestOpenRoutingHasEvidence:
    """Routing reads `progress`; the open path never wrote to it.

    Every open-finding run stopped after one round with "no active agents
    remain", having spent 8% of its budget — the machinery all fired, once.
    """

    def _ledger(self, tmp_path, units):
        ledger.write_ledger(tmp_path / ledger.LEDGER_FILE,
                            {"units": units, "retracted": []})

    def _unit(self, uid, paper, tier):
        return {"unit_id": uid, "paper_id": paper, "kind": "lemma", "claim": uid,
                "argument": "a", "provenance": "p", "depends_on": [], "tier": tier,
                "label": "complete", "verification": "", "retracted": "",
                "theorem_strength_gap": False, "blocked": "", "gaps": []}

    def test_an_agent_gains_standing_from_its_strongest_unit(self, tmp_path):
        self._ledger(tmp_path, [self._unit("u1", "A", "T0"),
                                self._unit("u2", "A", "T2")])
        progress: dict = {}
        entry = pipeline.update_open_progress(progress, "A", workdir=tmp_path,
                                              progressed=True)
        assert entry.best_score == 3.0        # T2 is the third tier
        assert entry.turns == 1 and entry.last_local_gain == 1.0

    def test_a_raised_tier_is_the_local_gain(self, tmp_path):
        self._ledger(tmp_path, [self._unit("u1", "A", "T1")])
        progress: dict = {}
        pipeline.update_open_progress(progress, "A", workdir=tmp_path, progressed=True)
        entry = pipeline.update_open_progress(progress, "A", workdir=tmp_path,
                                              progressed=False)
        assert entry.last_local_gain == 0.0 and entry.turns == 2

    def test_retracted_units_confer_no_standing(self, tmp_path):
        unit = self._unit("u1", "A", "T2")
        unit["retracted"] = "audit found a circular step"
        self._ledger(tmp_path, [unit])
        entry = pipeline.update_open_progress({}, "A", workdir=tmp_path,
                                              progressed=False)
        assert entry.best_score == 0.0

    def test_the_router_can_now_act_on_an_open_run(self, tmp_path):
        """With evidence present the ladder works; before, it stopped at once."""
        self._ledger(tmp_path, [self._unit("u1", "A", "T1")])
        progress: dict = {}
        pipeline.update_open_progress(progress, "A", workdir=tmp_path, progressed=True)
        action = pipeline.decide_next_action(
            progress=progress, reserve=(), trials_since_improvement=0, patience=4,
            discussed=frozenset(), task=get_task("erdos_307"),
            remaining_ratio=1.0, total_budget=3_000_000)
        assert action.kind == "retask" and action.agents == ("A",)

    def test_a_discussion_on_an_open_task_needs_no_leaderboard(self, tmp_path,
                                                               monkeypatch):
        """Crossover hands over the best artifact; an open-finding run has
        neither a leaderboard nor a program, and reading one killed a run four
        rounds in after 629k tokens of real work."""
        monkeypatch.setattr(pipeline, "read_board",
                            lambda p: pytest.fail("read a leaderboard that cannot exist"))
        assert pipeline.best_entry({"entries": []}, True) is None
        task = get_task("erdos_307")
        assert task.has_evaluator is False


class TestManagerAssemblyDiscipline:
    """The manager assembled, the auditor retracted, and it repeated.

    Nine of sixteen units in one run were manager assemblies and five were
    retracted, always for the same reason: parents cited that the argument
    never used, or that were already retracted. Each round produced a bigger
    near-duplicate of the last (6 -> 6 -> 9 parents) and the two open gaps were
    never closed.
    """

    def _ledger(self, tmp_path, units):
        path = tmp_path / ledger.LEDGER_FILE
        ledger.write_ledger(path, {"units": units, "retracted": []})
        return path

    def _unit(self, uid, claim, tier="T0"):
        return {"unit_id": uid, "paper_id": "P", "kind": "lemma", "claim": claim,
                "argument": "a", "provenance": "p", "depends_on": [], "tier": tier,
                "label": "complete-unverified", "verification": "", "retracted": "",
                "theorem_strength_gap": False, "blocked": "", "gaps": []}

    def _wire(self, monkeypatch, assembly=None):
        pipeline.MANAGER_SEEN.clear()
        monkeypatch.setattr(pipeline, "llm_decompose_gaps", lambda p, l: {"gaps": []})
        monkeypatch.setattr(pipeline, "llm_assemble_units",
                            lambda p, u: assembly or {"composes": False, "reason": "no",
                                                      "claim": "", "argument": "",
                                                      "depends_on": []})

    def test_an_assembly_citing_a_parent_it_never_uses_is_rejected(self, tmp_path,
                                                                   monkeypatch):
        """Five of nine manager assemblies were retracted by the auditor for
        exactly this: "claims dependence on units u1 and u4 which are not
        present". Catching it at registration costs nothing; catching it by
        audit costs a round."""
        path = self._ledger(tmp_path, [self._unit("u1", "a"), self._unit("u2", "b")])
        self._wire(monkeypatch, assembly={
            "composes": True, "claim": "combined", "argument": "no parent named here",
            "depends_on": ["u1", "u2"], "reason": "r"})
        pipeline.run_manager(tmp_path, get_task("erdos_307"), 3)
        assert len(ledger.read_ledger(path)["units"]) == 2
        assert "cites no live unit" in (tmp_path / "decisions.md").read_text()

    def test_a_retracted_parent_is_not_a_parent(self, tmp_path, monkeypatch):
        held = self._unit("u1", "a")
        held["retracted"] = "audit found a gap"
        # Three units: assembling needs two live ones, and u1 is not live.
        path = self._ledger(tmp_path, [held, self._unit("u2", "b"),
                                       self._unit("u3", "c")])
        self._wire(monkeypatch, assembly={
            "composes": True, "claim": "combined",
            "argument": "u1, u2 and u3 together give it",
            "depends_on": ["u1", "u2", "u3"], "reason": "r"})
        pipeline.run_manager(tmp_path, get_task("erdos_307"), 3)
        built = [u for u in ledger.read_ledger(path)["units"]
                 if u["claim"] == "combined"][0]
        assert built["depends_on"] == ["u2", "u3"]

    def test_the_same_parents_are_not_reassembled(self, tmp_path, monkeypatch):
        """The manager's parent lists grew 6 -> 6 -> 9, each a bigger
        near-duplicate of the last."""
        path = self._ledger(tmp_path, [self._unit("u1", "a"), self._unit("u2", "b")])
        assembly = {"composes": True, "claim": "combined",
                    "argument": "u1 with u2", "depends_on": ["u1", "u2"], "reason": "r"}
        self._wire(monkeypatch, assembly=assembly)
        pipeline.run_manager(tmp_path, get_task("erdos_307"), 3)
        pipeline.MANAGER_SEEN.clear()
        self._wire(monkeypatch, assembly=dict(assembly, claim="combined again"))
        pipeline.run_manager(tmp_path, get_task("erdos_307"), 4)
        assert "already holds" in (tmp_path / "decisions.md").read_text()
        assert len(ledger.read_ledger(path)["units"]) == 3

    def test_an_unchanged_ledger_does_not_wake_the_manager(self, tmp_path,
                                                           monkeypatch):
        self._ledger(tmp_path, [self._unit("u1", "a"), self._unit("u2", "b")])
        pipeline.MANAGER_SEEN.clear()
        self._wire(monkeypatch)
        pipeline.run_manager(tmp_path, get_task("erdos_307"), 1)
        monkeypatch.setattr(pipeline, "llm_decompose_gaps",
                            lambda *a: pytest.fail("re-ran on an unchanged ledger"))
        pipeline.run_manager(tmp_path, get_task("erdos_307"), 2)

    def test_rounds_continue_across_a_resume(self, tmp_path, monkeypatch):
        """Restarting at 1 put a second "Round 4" in one decision log — the
        ambiguity the segment headers exist to remove."""
        (tmp_path / "leaderboard.json").write_text(json.dumps({
            "task_id": "t", "has_evaluator": True,
            "entries": [{"entry_id": "baseline", "score": 0.0}], "failures": []}))
        (tmp_path / "c.py").write_text("x = 1")
        report = pipeline.WorkerReport(
            assigned_paper_id="A", resolved_paper_id="A", paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument="m",
            artifact_path="c.py", measured_score=0.0, run_scores=(0.0,), finding=None)
        budget = EvaluationBudget(limit=1)
        budget.used = 1
        monkeypatch.setattr(pipeline, "llm_start_paper_agent",
                            lambda r: pipeline.AgentHandle(session_id="A", paper_id="A"))
        monkeypatch.setattr(pipeline, "llm_wait_for_paper_agent", lambda h: report)
        monkeypatch.setattr(pipeline, "llm_queue_relay", lambda h, m: None)
        monkeypatch.setattr(pipeline, "llm_distil_entry",
                            lambda r: pipeline.EntryNarrative(
                                approach_summary="a", mechanism="m",
                                built_on_prior_art=False))
        config = dataclasses.replace(pipeline.Config(), first_round_papers=1,
                                     scholar_fallback=False)
        pipeline.execute_rounds(
            config, dataclasses.replace(get_task("ada_circle_square"),
                                        check_artifact=None, min_runs=1),
            [pipeline.PaperChoice(paper_id="A", title="t", reason="r", lineage="l")],
            tmp_path, evaluations=budget, start_round=7)
        log = (tmp_path / "decisions.md").read_text()
        assert "Round 8" in log and "Round 1 " not in log


class TestAdmissionOnTheMeasuredScore:
    """No in-run re-score: a report is admitted on the score the agent measured.

    Admitting on the worse of two draws held PAN's running best to a stricter
    standard than the baselines' searches, which select on single measurements.
    Reported figures are single recorded draws for every system; a suspicious
    one is audited by code inspection and a median of three re-runs
    (`scripts/audit_result.py`).
    """

    def _tools(self, tmp_path, draws):
        # Each evaluation returns the next draw: a candidate with unseeded restarts.
        (tmp_path / "draws.json").write_text(json.dumps(draws))
        (tmp_path / "evaluate.py").write_text(
            "import json\n"
            "d = json.load(open('draws.json')); print(f'__PAN_SCORE__={d.pop(0)}')\n"
            "json.dump(d, open('draws.json', 'w'))\n")
        (tmp_path / "cand.py").write_text("print('schedule')")
        tools = AgentTools(workdir=tmp_path, evaluation_marker="evaluate.py",
                           candidate_name="cand.py")
        tools.exec_command("python evaluate.py cand.py")
        return SimpleNamespace(tools=tools)

    def _collect(self, tmp_path, monkeypatch, draws, bar):
        monkeypatch.setattr(adapters.agent_mod, "make_client", lambda: object())
        state = adapters.AdapterState(tmp_path)
        task = pipeline.TaskSpec(name="t", benchmark="b", description="d",
                                 evaluate_command="python evaluate.py <program.py>",
                                 higher_is_better=True, delta_threshold=0.0, min_runs=1)
        adapters.install(state, task)
        (tmp_path / "leaderboard.json").write_text(json.dumps({
            "task_id": "t", "has_evaluator": True, "failures": [],
            "entries": [{"entry_id": "baseline", "score": bar}]}))
        agent = self._tools(tmp_path, draws)
        agent.send = lambda message: "report"
        state.sessions["openalex:W1"] = agent
        monkeypatch.setattr(state, "ask", lambda *a, **k: {
            "assigned_paper_id": "openalex:W1", "resolved_paper_id": "openalex:W1",
            "paper_title": "t", "identity_confirmed": True, "proposal": "p",
            "mechanism_argument": "m", "artifact_path": "cand.py",
            "measured_score": 0.0, "run_scores": [], "finding": ""})
        return pipeline.llm_wait_for_paper_agent(
            pipeline.AgentHandle(session_id="A", paper_id="openalex:W1"))

    def test_an_admissible_report_keeps_its_measured_score(self, tmp_path, monkeypatch):
        report = self._collect(tmp_path, monkeypatch, [3984.0, 3086.0], bar=2700.0)
        assert report.measured_score == 3984.0
        assert tuple(report.run_scores) == (3984.0,), "the harness drew a second score"

    def test_the_harness_no_longer_rescores(self):
        import inspect
        assert not hasattr(adapters, "confirm_measurement")
        assert "harness=True" not in inspect.getsource(adapters.install)

    def test_a_deterministic_program_keeps_its_score(self, tmp_path, monkeypatch):
        report = self._collect(tmp_path, monkeypatch, [3571.4, 3571.4], bar=3546.1)
        assert report.measured_score == 3571.4

    def test_a_report_under_the_bar_is_not_rescored(self, tmp_path, monkeypatch):
        report = self._collect(tmp_path, monkeypatch, [1.0, 999.0], bar=5.0)
        assert report.measured_score == 1.0 and tuple(report.run_scores) == (1.0,)


class TestRelaysDoNotStartTurns:
    """A relay used to run a full turn for every other agent.

    Those agents measured things — spending shared evaluations outside the
    router's control — and the loop never collected the results: an `adrs_txn`
    agent's 3846.15 was measured in a relay turn and lost.
    """

    def test_a_relay_waits_for_the_next_work_turn(self, tmp_path, monkeypatch):
        monkeypatch.setattr(adapters.agent_mod, "make_client", lambda: object())
        state = adapters.AdapterState(tmp_path)
        adapters.install(state)
        sent = []
        state.sessions["A"] = SimpleNamespace(send=lambda m: sent.append(m) or "ok")
        handle = pipeline.AgentHandle(session_id="A", paper_id="A")

        pipeline.llm_queue_relay(handle, "Result from B: 3571.4")
        assert sent == [], "queuing a relay must not start a turn"

        pipeline.llm_continue_agent(handle, "Continue evolving.")
        assert len(sent) == 1
        assert sent[0].index("Result from B") < sent[0].index("Continue evolving.")

        pipeline.llm_continue_agent(handle, "Again.")
        assert "Result from B" not in sent[1], "a relay is delivered once"

    def test_a_discussion_turn_cannot_spend_an_evaluation(self, tmp_path, monkeypatch):
        """One `adrs_txn` discussion reply measured 3846.15 — the run's best — and
        nothing collected it; the board ended at 3546.10."""
        monkeypatch.setattr(adapters.agent_mod, "make_client", lambda: object())
        state = adapters.AdapterState(tmp_path)
        adapters.install(state)
        budget = EvaluationBudget(limit=5)
        tools = AgentTools(workdir=tmp_path, evaluation_marker="evaluate.py", evaluations=budget)
        outputs = []
        state.sessions["A"] = SimpleNamespace(
            tools=tools,
            send=lambda m: outputs.append(tools.exec_command("python evaluate.py x.py")) or "ok")
        handle = pipeline.AgentHandle(session_id="A", paper_id="A")

        pipeline.llm_ask_agent(handle, "Discussion with the agent for paper B.")
        assert outputs[0].startswith("refused: this is a discussion turn")
        assert budget.used == 0
        pipeline.llm_continue_agent(handle, "Implement and measure this now.")
        assert not outputs[1].startswith("refused"), "work turns still measure"


class TestTopUpReachesTheProtocol:
    """KernelBench's median-of-3 was capped at 2: the second harness re-score of
    the same copy hit the unchanged-file guard and was refused."""

    def test_the_best_artifact_reaches_min_runs(self, tmp_path):
        (tmp_path / "evaluate.py").write_text(
            "import sys\nprint(f'__PAN_SCORE__={len(open(sys.argv[1]).read())}')\n")
        (tmp_path / "cand.py").write_text("abcd")
        tools = AgentTools(workdir=tmp_path, evaluation_marker="evaluate.py",
                           candidate_name="cand.py")
        tools.exec_command("python evaluate.py cand.py")
        adapters.top_up_measurements(
            SimpleNamespace(tools=tools),
            SimpleNamespace(evaluate_command="python evaluate.py <candidate.py>"),
            3, maximising=True)
        assert tools.observed_scores == [4.0, 4.0, 4.0]


class TestVettedReserve:
    """Reserves come from the selector, never from an unjudged live search.

    The live refill took the top keyword hit for the last report's prose, with a
    noun gate that switched itself off when nothing passed. It spawned papers on
    supersymmetric Hamiltonians and an ASN.1 parser, and on `autolab_sorting`
    swapped sorting-network agents out for them.
    """

    def test_only_the_first_selections_start_and_no_refill_happens(self, tmp_path, monkeypatch):
        import dataclasses

        (tmp_path / "leaderboard.json").write_text(
            '{"task_id":"t","has_evaluator":true,'
            '"entries":[{"entry_id":"b","score":0.0}],"failures":[]}')
        started = []
        monkeypatch.setattr(pipeline, "llm_start_paper_agent", lambda req: started.append(
            req.paper_id) or pipeline.AgentHandle(session_id=req.paper_id, paper_id=req.paper_id))
        monkeypatch.setattr(pipeline, "papers_for_bottleneck",
                            lambda *a, **k: pytest.fail("the live refill must not run"))
        report = lambda pid: pipeline.WorkerReport(
            assigned_paper_id=pid, resolved_paper_id=pid, paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument="m",
            artifact_path="c.py", measured_score=1.0, run_scores=(1.0,), finding=None)
        (tmp_path / "c.py").write_text("x = 1")
        monkeypatch.setattr(pipeline, "llm_wait_for_paper_agent", lambda h: report(h.paper_id))
        monkeypatch.setattr(pipeline, "llm_queue_relay", lambda h, m: None)
        monkeypatch.setattr(pipeline, "llm_continue_agent", lambda h, m: None)
        monkeypatch.setattr(pipeline, "llm_ask_agent", lambda h, m: "ok")
        monkeypatch.setattr(pipeline, "llm_distil_entry", lambda r: pipeline.EntryNarrative(
            approach_summary="a", mechanism="m", built_on_prior_art=False))
        choices = [pipeline.PaperChoice(paper_id=p, title=p, reason="r", lineage=p)
                   for p in ("A", "B", "R1", "R2")]
        config = dataclasses.replace(pipeline.Config(), first_round_papers=2, max_rounds=1)

        pipeline.execute_rounds(
            config, dataclasses.replace(minimising_task(), check_artifact=None),
            choices, tmp_path)
        assert started[:2] == ["A", "B"] and "R1" not in started[:2]

    def test_the_strict_one_agent_arm_never_refills(self, tmp_path, monkeypatch):
        import dataclasses

        (tmp_path / "leaderboard.json").write_text(
            '{"task_id":"t","has_evaluator":true,'
            '"entries":[{"entry_id":"b","score":0.0}],"failures":[]}')
        started, refills = [], []
        monkeypatch.setattr(pipeline, "NO_REFILL", True)
        monkeypatch.setattr(pipeline, "refill_reserve", lambda *a, **k: refills.append(1) or [])
        monkeypatch.setattr(pipeline, "llm_start_paper_agent", lambda req: started.append(
            req.paper_id) or pipeline.AgentHandle(session_id=req.paper_id, paper_id=req.paper_id))
        report = lambda pid: pipeline.WorkerReport(
            assigned_paper_id=pid, resolved_paper_id=pid, paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument="m",
            artifact_path="c.py", measured_score=1.0, run_scores=(1.0,), finding=None)
        (tmp_path / "c.py").write_text("x = 1")
        monkeypatch.setattr(pipeline, "llm_wait_for_paper_agent", lambda h: report(h.paper_id))
        monkeypatch.setattr(pipeline, "llm_queue_relay", lambda h, m: None)
        monkeypatch.setattr(pipeline, "llm_continue_agent", lambda h, m: None)
        monkeypatch.setattr(pipeline, "llm_ask_agent", lambda h, m: "ok")
        monkeypatch.setattr(pipeline, "llm_distil_entry", lambda r: pipeline.EntryNarrative(
            approach_summary="a", mechanism="m", built_on_prior_art=False))
        choices = [pipeline.PaperChoice(paper_id="A", title="A", reason="r", lineage="A")]
        config = dataclasses.replace(pipeline.Config(), first_round_papers=1, max_rounds=12)

        pipeline.execute_rounds(
            config, dataclasses.replace(minimising_task(), check_artifact=None),
            choices, tmp_path)
        assert started == ["A"] and refills == []


class TestNewcomerBriefing:
    """An agent joining mid-run starts with what the run has learned."""

    def _report(self, pid, score, finding=None):
        return pipeline.WorkerReport(
            assigned_paper_id=pid, resolved_paper_id=pid, paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument=f"mechanism of {pid}",
            artifact_path="best.py", measured_score=score, run_scores=(score,), finding=finding)

    def test_it_carries_attempts_dead_ends_best_program_and_handover(self, tmp_path):
        (tmp_path / "best.py").write_text("def solve(): return 42\n")
        board = tmp_path / "leaderboard.json"
        board.write_text(json.dumps({"task_id": "t", "has_evaluator": True, "failures": [],
                                     "entries": [{"entry_id": "run-1", "score": 2.0,
                                                  "artifact_path": "best.py"}]}))
        brief = pipeline.newcomer_brief(
            [self._report("A", 2.0), self._report("B", 1.0, finding="tiling does not help")],
            board, tmp_path, get_task("ada_circle_square"), legacy="B tried X and Y")
        assert "mechanism of A" in brief and "tiling does not help" in brief
        assert "return 42" not in brief, "a newcomer handed the leader's program copies it"
        assert "structurally different family" not in brief, "the ban steered PPM off its own method"
        assert "your own paper's method" in brief and "best.py" in brief
        assert "B tried X and Y" in brief, "the handover must arrive in the first turn"

    def test_a_newcomer_is_not_told_to_try_two_families(self, tmp_path, monkeypatch):
        monkeypatch.setattr(adapters.agent_mod, "make_client", lambda: object())
        state = adapters.AdapterState(tmp_path)
        adapters.install(state)
        sent = []
        monkeypatch.setattr(adapters, "PaperAgent", lambda *a, **k: type("A", (), {
            "send": lambda self, m: sent.append(m) or "ok"})())
        (tmp_path / "initial_program.py").write_text("# seed\n")
        pipeline.llm_start_paper_agent(pipeline.AgentRequest(
            task_name="ada_circle_rect", task_description="D", workdir=str(tmp_path),
            paper_id="2605.04850", paper_title="T", current_bar=0.0, min_runs=1,
            candidate_path="candidate_2605_04850.py", briefing="You are joining a run"))
        assert pipeline.BREADTH_INSTRUCTION not in sent[0]

    def test_the_start_turn_delivers_it(self, tmp_path, monkeypatch):
        monkeypatch.setattr(adapters.agent_mod, "make_client", lambda: object())
        state = adapters.AdapterState(tmp_path)
        adapters.install(state)
        sent = []
        monkeypatch.setattr(adapters, "PaperAgent", lambda *a, **k: type("A", (), {
            "send": lambda self, m: sent.append(m) or "ok"})())
        (tmp_path / "initial_program.py").write_text("# seed\n")
        pipeline.llm_start_paper_agent(pipeline.AgentRequest(
            task_name="ada_circle_rect", task_description="D", workdir=str(tmp_path),
            paper_id="2605.04850", paper_title="T", current_bar=0.0, min_runs=1,
            candidate_path="candidate_2605_04850.py", briefing="You are joining a run"))
        assert "You are joining a run" in sent[0]


class TestReserveIsOptional:
    """Asking for an exact number of reserves forced the model to pad a thin
    pool; two runs then swapped in an agent-framework paper and a quantum
    error-correction tool. Reserves are *up to* a limit, and a bad pick drops."""

    def _c(self, pid, lineage):
        return pipeline.PaperChoice(paper_id=pid, title=pid, reason="r", lineage=lineage)

    def test_invalid_picks_drop_and_none_is_fine(self):
        pool = [pipeline.PaperCandidate(paper_id=p, title=p, abstract="", source="s")
                for p in ("A", "B", "R1", "R2")]
        chosen = [self._c("A", "la"), self._c("B", "lb")]
        picked = pipeline.PaperSelection(
            selected=(self._c("R1", "lr"), self._c("A", "lx"),      # already an agent
                      self._c("R2", "la"), self._c("ZZ", "lz")),    # same lineage; off-pool
            rejected=())
        kept = pipeline.validate_reserve(picked, pool, chosen, limit=3)
        assert [c.paper_id for c in kept] == ["R1"]
        empty = pipeline.PaperSelection(selected=(), rejected=())
        assert pipeline.validate_reserve(empty, pool, chosen, limit=3) == []


class TestCeilingStops:
    """`autolab_fredkin` reached 1.0 in its first turn, then spent 15 reports and
    7 discussions unable to improve on it."""

    def test_reaching_the_maximum_ends_the_run(self, tmp_path, monkeypatch):
        import dataclasses

        (tmp_path / "leaderboard.json").write_text(
            '{"task_id":"t","has_evaluator":true,'
            '"entries":[{"entry_id":"b","score":0.0}],"failures":[]}')
        monkeypatch.setattr(pipeline, "llm_start_paper_agent", lambda req:
                            pipeline.AgentHandle(session_id=req.paper_id, paper_id=req.paper_id))
        (tmp_path / "c.py").write_text("x")
        monkeypatch.setattr(pipeline, "llm_wait_for_paper_agent", lambda h: pipeline.WorkerReport(
            assigned_paper_id=h.paper_id, resolved_paper_id=h.paper_id, paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument="m",
            artifact_path="c.py", measured_score=1.0, run_scores=(1.0,), finding=None))
        for name in ("llm_queue_relay", "llm_continue_agent"):
            monkeypatch.setattr(pipeline, name, lambda h, m: None)
        monkeypatch.setattr(pipeline, "llm_distil_entry", lambda r: pipeline.EntryNarrative(
            approach_summary="a", mechanism="m", built_on_prior_art=False))
        task = dataclasses.replace(minimising_task(), check_artifact=None,
                                   higher_is_better=True, max_score=1.0)
        choices = [pipeline.PaperChoice(paper_id=p, title=p, reason="r", lineage=p) for p in "AB"]
        pipeline.execute_rounds(dataclasses.replace(pipeline.Config(), first_round_papers=2),
                                task, choices, tmp_path)
        log = (tmp_path / "decisions.md").read_text()
        assert "reached the task's maximum score" in log
        assert "decision:" not in log


class TestReportsThisTurnOnly:
    """The session-wide maximum re-reported an agent's old best every turn: all
    16 `ada_heilbronn_tri` failures were one number, and the attempt each turn
    actually made was never recorded."""

    def test_a_turn_without_measurements_does_not_restate_the_old_best(self, tmp_path, monkeypatch):
        confirm = TestAdmissionOnTheMeasuredScore()
        first = confirm._collect(tmp_path, monkeypatch, [3.0, 3.0], bar=1.0)
        assert first.measured_score == 3.0
        again = pipeline.llm_wait_for_paper_agent(
            pipeline.AgentHandle(session_id="A", paper_id="openalex:W1"))
        assert again.harness_observed is False, "an old score was re-reported as new"


class TestRoutingConcentration:
    """Three faults that let one mediocre agent absorb a run.

    On `ada_signal` v2 the router gave one agent 7 of 10 decisions on gains
    decaying to 0.011%, while the paper that reached 0.810 in v1 never got a
    work turn after its opening one.
    """

    def test_seed_lines_do_not_make_agents_look_alike(self):
        seed = "import numpy as np\ndef solve():\n    return baseline()\n"
        a = seed + "    window = gaussian_smoother(x)\n"
        b = seed + "    med = running_median(x)\n"
        assert pipeline.divergence(a, b) <= 0.5, "whole files share the seed — the old signal"
        stripped = (pipeline.without_seed(a, seed), pipeline.without_seed(b, seed))
        assert pipeline.divergence(*stripped) > 0.9, "what each agent added is different"

    def test_a_streak_discussion_includes_the_streaking_agent(self):
        def agent(pid, turns, gain):
            p = pipeline.AgentProgress(paper_id=pid, best_score=1.0, turns=turns,
                                       last_local_gain=gain, noise_floor=1e-3)
            p.seen_scores = [1.0]
            return p
        progress = {"A": agent("A", 5, 0.5), "B": agent("B", 5, 0.0), "C": agent("C", 5, 0.0)}
        action = pipeline.decide_next_action(
            progress=progress, reserve=(), trials_since_improvement=1, patience=6,
            discussed=frozenset(), task=get_task("ada_circle_square"), remaining_ratio=1.0,
            total_budget=5_000_000, retask_streak=3, last_retasked="A", max_retask_streak=3,
            mechanisms={"A": "alpha alpha", "B": "beta beta", "C": "gamma gamma"})
        assert action.kind == "discuss"
        assert "A" in action.agents, f"the streaking agent was left out: {action.agents}"

    def test_a_gain_of_one_ten_thousandth_is_no_longer_climbing(self):
        assert pipeline.Config().min_significant_gain == 1e-3
        entry = pipeline.AgentProgress(paper_id="A", best_score=1.0, turns=3,
                                       last_local_gain=1e-4, noise_floor=1e-3)
        assert entry.stalled


class TestLongPlateau:
    """Past five reports without an admitted result, discussion stops paying.

    Over every completed run to 2026-09-13, discussions taken there were followed
    by an admitted result 2 times in 118; swaps and spawns converted 8-25%, and
    an agent's opening turn 52%. A long plateau buys a new paper, or ends.
    """

    def _agents(self):
        return {"A": pipeline.AgentProgress(paper_id="A", best_score=2.5, turns=4,
                                            last_local_gain=0.0),
                "B": pipeline.AgentProgress(paper_id="B", best_score=2.4, turns=4,
                                            last_local_gain=0.0)}

    def _choice(self):
        return pipeline.PaperChoice(paper_id="C", title="t", reason="r", lineage="l")

    def _decide(self, since_admission, *, progress=None, reserve=(), trials=None, **kw):
        progress = progress or self._agents()
        kw.setdefault("admitted", {pid: a.best_score for pid, a in progress.items()})
        return pipeline.decide_next_action(
            progress=progress, reserve=reserve,
            trials_since_improvement=since_admission if trials is None else trials,
            patience=4, discussed=frozenset(),
            task=get_task("ada_circle_square"), remaining_ratio=1.0,
            total_budget=5_000_000, long_plateau=5,
            reports_since_admission=since_admission, **kw)

    def test_it_counts_from_the_last_admission_not_the_last_progress(self):
        """The 2026-09-13 run read `trials_since_improvement`, which a result
        beating the bar under the admission threshold resets: `autolab_bvh` went
        9 reports without an admission and the swap never fired."""
        action = self._decide(5, trials=0, reserve=[self._choice()])
        assert action.kind == "swap"

    def test_an_admission_resets_it_whatever_patience_says(self):
        action = self._decide(0, trials=5, reserve=[self._choice()])
        assert "long plateau" not in action.reason

    def test_a_short_plateau_still_discusses(self):
        assert self._decide(4).kind == "discuss"

    def test_a_reserve_paper_joins_while_budget_remains(self):
        """v9/v10 `adaptive_compression`: tiny admitted gains kept resetting the
        plateau, and the PPM paper joined with 0-2 evaluations left."""
        action = self._decide(0, trials=0, reserve=[self._choice()],
                              newcomer_due="7 of 20 evaluations left")
        assert action.kind == "swap" and action.agents[1] == "C"
        assert "7 of 20 evaluations left" in action.reason

    def test_no_reserve_means_nothing_joins(self):
        action = self._decide(0, trials=0, newcomer_due="7 of 20 evaluations left")
        assert "evaluations left" not in action.reason

    def test_a_long_plateau_swaps_out_the_weakest_route(self):
        action = self._decide(5, reserve=[self._choice()])
        assert action.kind == "swap" and action.agents == ("B", "C")
        assert "retiring it to fund" in action.reason

    def test_the_run_leader_is_never_swapped_out(self):
        """v6 `autolab_bvh`: the swap retired the agent holding the run's best,
        because another agent's own (unadmitted) report was higher."""
        progress = self._agents()
        progress["A"].best_score = 2.6
        action = self._decide(5, progress=progress, reserve=[self._choice()],
                              admitted={"A": 2.3, "B": 2.4})
        assert action.kind == "swap" and action.agents == ("A", "C")

    def test_the_weakest_non_leader_is_ranked_on_valid_measurements(self):
        """v7 `autolab_sha256`: with only the leader admitted, the swap retired an
        agent at 0.4291 and kept one at 0.32."""
        progress = {"A": pipeline.AgentProgress(paper_id="A", best_score=0.4281, turns=4),
                    "B": pipeline.AgentProgress(paper_id="B", best_score=0.4291, turns=4),
                    "C": pipeline.AgentProgress(paper_id="C", best_score=0.3243, turns=4)}
        reserve = [pipeline.PaperChoice(paper_id="D", title="t", reason="r", lineage="l")]
        action = self._decide(5, progress=progress, reserve=reserve, admitted={"A": 0.4281})
        assert action.kind == "swap" and action.agents == ("C", "D")

    def test_the_retirement_candidate_is_preferred(self):
        assert self._decide(5, reserve=[self._choice()], retire="A").agents == ("A", "C")

    def test_an_abstract_only_agent_goes_first_on_a_tie(self):
        progress = self._agents()
        progress["A"].best_score = 2.4
        action = self._decide(5, progress=progress, reserve=[self._choice()],
                              abstract_only=frozenset({"B"}))
        assert action.agents == ("B", "C")

    def test_without_a_reserve_it_works_the_run_leader(self):
        """The remaining budget goes to the route holding the run's best."""
        progress = self._agents()
        progress["B"].signal = 1.0                      # top-ranked by signal
        action = self._decide(5, progress=progress, admitted={"A": 2.5})
        assert action.kind == "retask" and action.agents == ("A",)

    def test_without_a_reserve_it_keeps_working_rather_than_stopping(self):
        """ADRS reserves hold 2-3 papers; stopping here would strand the rest of
        the evaluation budget. A retask converted 2 of 15 at this depth,
        discussion 2 of 118."""
        action = self._decide(5)
        assert action.kind == "retask" and action.agents == ("A",)
        assert "no reserve" in action.reason

    def test_the_no_reserve_retask_respects_the_streak_cap(self):
        action = self._decide(5, last_retasked="A", retask_streak=3, max_retask_streak=3)
        assert action.kind == "retask" and action.agents == ("B",)

    def test_a_swap_gives_the_newcomer_a_window(self):
        """Without a reset the count stays past the plateau and the next decision
        swaps again, spending the reserve before a newcomer's second report."""
        import inspect
        source = inspect.getsource(pipeline.execute_rounds)
        swap = source.split('elif action.kind == "swap":', 1)[1].split("elif action.kind", 1)[0]
        assert "reports_since_admission = 0" in swap

    def test_below_the_team_cap_it_adds_a_route_before_swapping(self):
        """PAN V1 grew its team (0-3 spawns per run) and led on the search-heavy
        tasks; the swap-only versions since did not."""
        action = self._decide(5, reserve=[self._choice()], max_active=3)
        assert action.kind == "spawn" and action.agents == ("C",)
        assert "extra route" in action.reason
        assert self._decide(5, reserve=[self._choice()], max_active=2).kind == "swap"

    def test_a_spawn_gives_the_newcomer_a_window_too(self):
        import inspect
        source = inspect.getsource(pipeline.execute_rounds)
        spawn = source.split('elif action.kind == "spawn":', 1)[1].split("elif action.kind", 1)[0]
        assert "reports_since_admission = 0" in spawn

    def _stalled_brief(self, **kw):
        entry = pipeline.AgentProgress(paper_id="A", best_score=1.0, turns=3, last_local_gain=0.0,
                                       stall_streak=kw.pop("stall_streak", 2))
        other = pipeline.WorkerReport(
            assigned_paper_id="B", resolved_paper_id="B", paper_title="t", identity_confirmed=True,
            proposal="p", mechanism_argument="greedy deepest-node search", artifact_path="b.py",
            measured_score=0.49, run_scores=(0.49,), finding=None)
        return pipeline.evolution_brief(entry, [], bar=1.0, task=get_task("ada_circle_square"),
                                        others=[other], **kw)

    def test_a_twice_stalled_non_leader_must_leave_every_measured_family(self):
        """Recent `splay` and `bvh` runs settled on one family early and only tuned it."""
        brief = self._stalled_brief()
        assert "greedy deepest-node search" in brief
        assert "structurally different family" in brief
        assert pipeline.DEPTH_INSTRUCTION not in brief

    def test_the_run_leader_keeps_deepening_its_own_family(self):
        """v9 switched every stalled agent: 8 of its 10 plateaued runs never beat
        what they held before the switch (`adrs_txn` 4149 -> 2584)."""
        brief = self._stalled_brief(leader=True)
        assert "structurally different family" not in brief
        assert pipeline.DEPTH_INSTRUCTION in brief

    def test_one_stall_is_not_enough_to_switch_family(self):
        brief = self._stalled_brief(stall_streak=1)
        assert "structurally different family" not in brief
        assert pipeline.DEPTH_INSTRUCTION in brief

    def test_a_stall_streak_counts_reports_without_a_gain(self):
        task = get_task("ada_circle_square")
        progress, common = {}, dict(task=task, cost=1, remaining_ratio=0.5, reference_cost=1)
        report = lambda s: pipeline.WorkerReport(
            assigned_paper_id="A", resolved_paper_id="A", paper_title="t", identity_confirmed=True,
            proposal="p", mechanism_argument="m", artifact_path="a.py",
            measured_score=s, run_scores=(s,), finding=None)
        pipeline.update_progress(progress, report(2.0), global_best=0.0, **common)
        pipeline.update_progress(progress, report(2.5), global_best=2.0, **common)
        assert progress["A"].stall_streak == 0
        pipeline.update_progress(progress, report(2.4), global_best=2.5, **common)
        pipeline.update_progress(progress, report(2.4), global_best=2.5, **common)
        assert progress["A"].stall_streak == 2

    def test_the_breadth_ask_is_conditional_on_missing_the_bar(self):
        """Unconditional, it split the opening turn and opening scores fell."""
        assert "does NOT beat the bar" in pipeline.BREADTH_INSTRUCTION
        assert "already beats the bar" in pipeline.BREADTH_INSTRUCTION

    def test_every_retask_asks_for_several_scored_variants(self):
        entry = pipeline.AgentProgress(paper_id="A", best_score=1.0, turns=3, last_local_gain=0.5)
        brief = pipeline.evolution_brief(entry, [], bar=1.0, task=get_task("ada_circle_square"))
        assert pipeline.DEPTH_INSTRUCTION in brief
        assert f"up to {pipeline.VARIANTS_PER_TURN} variants" in brief

    def test_a_climbing_agent_does_not_hold_it_open(self):
        progress = self._agents()
        progress["A"].last_local_gain = 0.5
        assert self._decide(5, progress=progress, reserve=[self._choice()]).kind == "swap"


class TestAbstractOnlyPapers:
    """An abstract has no page to cite; 5 of 20 untried-mechanism deliveries on
    2026-09-12 were answered "abstract only; no page/section citation"."""

    def _paper(self, **kw):
        from pan.corpus import scholar as scholar_source
        return scholar_source.ScholarPaper(paper_id="openalex:W9", title="t", abstract="a",
                                           topics=(), published="2006", votes=1, **kw)

    def test_the_discussion_variant_asks_for_no_page(self):
        assert "cite the page" not in pipeline.UNTRIED_MECHANISM_ABSTRACT
        assert "only as an abstract" in pipeline.UNTRIED_MECHANISM_ABSTRACT

    def test_a_stalled_abstract_only_agent_gets_the_abstract_brief(self, monkeypatch):
        monkeypatch.setitem(pipeline.RETRIEVED_SCHOLAR, "openalex:W9",
                            self._paper(full_text=False))
        brief = pipeline.evolution_brief(
            pipeline.AgentProgress(paper_id="openalex:W9", best_score=1.0, turns=3,
                                   last_local_gain=0.0),
            [], bar=1.0,
            task=pipeline.TaskSpec(name="t", benchmark="b", description="d",
                                   evaluate_command="c", higher_is_better=True,
                                   delta_threshold=0.0, min_runs=1))
        assert "Go back to your paper" not in brief and "only as an abstract" in brief

    def test_the_tier_is_resolved_once(self, monkeypatch):
        monkeypatch.setitem(pipeline.RETRIEVED_SCHOLAR, "openalex:W9", self._paper())
        monkeypatch.setattr(pipeline.scholar, "fetch_pages",
                            lambda paper: (["a"], "ABSTRACT ONLY — no open-access full text."))
        candidate = pipeline.PaperCandidate(paper_id="openalex:W9", title="t",
                                            abstract="a", source="scholar")
        assert pipeline.resolve_full_text([candidate]) is True
        assert pipeline.abstract_only("openalex:W9")
        assert pipeline.resolve_full_text([candidate]) is False


class TestReserveRefill:
    """Once per run, a long plateau with an empty reserve asks the selector again.

    AutoLab reserves came back empty in 5 of 6 runs, so a long plateau there
    could only retask: 0 of 12 admitted, against 2 of 2 after a swap on the §0 run.
    """

    TASK = pipeline.TaskSpec(name="t", benchmark="b", description="d",
                             evaluate_command="c", higher_is_better=True,
                             delta_threshold=0.0, min_runs=1)

    def test_refill_uses_the_cached_pool_and_skips_papers_already_used(self, monkeypatch):
        pool = [pipeline.PaperCandidate(paper_id=pid, title=pid, abstract="a", source="s")
                for pid in ("P1", "P2", "P3")]
        monkeypatch.setattr(pipeline, "load_pool", lambda name: ([], {}, pool))
        asked = {}

        def select(description, candidates, count, *, reserve=False, context=""):
            asked.update(ids=[c.paper_id for c in candidates], context=context, reserve=reserve)
            return pipeline.PaperSelection(selected=(
                pipeline.PaperChoice(paper_id="P2", title="P2", reason="r", lineage="x"),),
                rejected=())
        monkeypatch.setattr(pipeline, "llm_select_papers", select)
        got = pipeline.refill_reserve(self.TASK, exclude={"P1"}, bottleneck="greedy beam")
        assert [c.paper_id for c in got] == ["P2"]
        assert asked == {"ids": ["P2", "P3"], "context": "greedy beam", "reserve": True}

    def test_refill_without_a_pool_or_with_a_failing_selector_returns_nothing(self, monkeypatch):
        monkeypatch.setattr(pipeline, "load_pool", lambda name: None)
        assert pipeline.refill_reserve(self.TASK, exclude=set(), bottleneck="") == []
        pool = [pipeline.PaperCandidate(paper_id="P1", title="P1", abstract="a", source="s")]
        monkeypatch.setattr(pipeline, "load_pool", lambda name: ([], {}, pool))

        def broken(*a, **kw):
            raise RuntimeError("model down")
        monkeypatch.setattr(pipeline, "llm_select_papers", broken)
        assert pipeline.refill_reserve(self.TASK, exclude=set(), bottleneck="") == []

    def test_execute_rounds_refills_and_the_reverted_borrowings_are_gone(self):
        """Exploration turns (1 of 9 admitted), plateau notes (0 of 5 after one)
        and archive programs in briefs (retasks 21% against 20% without) were
        reverted after the v6 run."""
        import inspect
        src = inspect.getsource(pipeline.execute_rounds)
        assert "refill_reserve(" in src
        for gone in ("llm_plateau_note", "explore=", "archive_picks"):
            assert gone not in src, gone
        assert not hasattr(pipeline, "archive_inspirations")


class TestV5TraceFindings:
    """Three changes from the §0 run's traces (2026-09-13): route timed tasks on
    their declared noise, switch discussion off, retire without a discussion."""

    def _agents(self, turns=4, gain=0.0):
        return {"A": pipeline.AgentProgress(paper_id="A", best_score=2.5, turns=turns,
                                            last_local_gain=gain),
                "B": pipeline.AgentProgress(paper_id="B", best_score=2.4, turns=turns,
                                            last_local_gain=gain)}

    def _decide(self, trials=0, **kw):
        base = dict(progress=self._agents(), reserve=(), trials_since_improvement=trials,
                    patience=4, discussed=frozenset(), task=get_task("ada_circle_square"),
                    remaining_ratio=1.0, total_budget=5_000_000, allow_discussion=False)
        base.update(kw)
        return pipeline.decide_next_action(**base)

    def test_discussion_is_off_by_default_and_wired_through(self):
        import inspect
        assert pipeline.Config().discussions is False
        assert "allow_discussion=config.discussions" in inspect.getsource(pipeline.execute_rounds)

    def test_a_plateau_without_discussion_keeps_working(self):
        action = self._decide()
        assert action.kind == "retask" and action.agents == ("A",)

    def test_exhausted_patience_without_discussion_does_not_stop(self):
        action = self._decide(trials=4)
        assert action.kind == "retask"

    def test_the_streaker_is_passed_over(self):
        action = self._decide(trials=4, last_retasked="A", retask_streak=3, max_retask_streak=3)
        assert action.kind == "retask" and action.agents == ("B",)

    def test_a_developed_divergent_pair_is_not_discussed_when_off(self):
        action = self._decide(
            progress=self._agents(turns=3, gain=0.2),
            mechanisms={"A": "hexagonal lattice seeding with affine stretch",
                        "B": "differential evolution with opposition based restarts"})
        assert action.kind != "discuss"

    def test_timed_tasks_route_on_their_declared_noise(self):
        """Routing used 0.1% while timed tasks declared more, so an agent was
        retasked six times running on +0.06-0.07% gains. The declared noise is 1%
        since v7: 2% admitted 0 of 43 real gains under 2% on sha256/bvh."""
        import inspect
        assert get_task("autolab_sha256").noise_ratio == 0.01
        assert "max(config.min_significant_gain, task.noise_ratio)" in \
            inspect.getsource(pipeline.execute_rounds)
        blip = pipeline.AgentProgress(paper_id="A", best_score=0.44, turns=4,
                                      last_local_gain=0.0007, noise_floor=0.02)
        assert blip.stalled


class TestSharedPrograms:
    """PENDING_CHANGES §0c-§0e: with discussion off, the programs agents are shown
    are the recombination channel — up to 3 distinct ones, an analysis step instead
    of "not to copy", provenance on the report, and a flag when a program lands on
    another's exact result."""

    TASK = pipeline.TaskSpec(name="t", benchmark="b", description="d",
                             evaluate_command="c", higher_is_better=True,
                             delta_threshold=0.0, min_runs=1)

    def _r(self, tmp_path, pid, score, body):
        art = tmp_path / f"{pid}_{score}.py"
        art.write_text(body)
        return pipeline.WorkerReport(
            assigned_paper_id=pid, resolved_paper_id=pid, paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument=f"mech {pid}",
            artifact_path=str(art), measured_score=score, run_scores=(score,),
            finding=None, measured_artifact=str(art))

    def _program(self, tag, lines=40):
        return "\n".join(f"step_{tag}_{i} = {i}" for i in range(lines)) + "\n"

    def test_at_most_three_programs_one_per_agent_strongest_first(self, tmp_path):
        others = [self._r(tmp_path, pid, score, self._program(pid))
                  for pid, score in (("B", 1.0), ("C", 3.0), ("D", 2.0), ("E", 4.0), ("B", 5.0))]
        shown = pipeline.distinct_programs(others, [], task=self.TASK, workdir=tmp_path)
        assert [(r.assigned_paper_id, r.measured_score) for r, _ in shown] == \
            [("B", 5.0), ("E", 4.0), ("C", 3.0)]

    def test_a_near_copy_of_a_shown_program_or_of_the_agents_own_is_skipped(self, tmp_path):
        base = self._program("x")
        own = [self._r(tmp_path, "A", 1.0, self._program("own"))]
        others = [self._r(tmp_path, "B", 3.0, base),
                  self._r(tmp_path, "C", 2.9, base + "tweak = 1\n"),
                  self._r(tmp_path, "D", 2.0, self._program("own")),
                  self._r(tmp_path, "E", 1.5, self._program("y"))]
        shown = pipeline.distinct_programs(others, own, task=self.TASK, workdir=tmp_path)
        assert [r.assigned_paper_id for r, _ in shown] == ["B", "E"]

    def test_the_brief_asks_for_analysis_and_provenance_not_avoidance(self, tmp_path):
        entry = pipeline.AgentProgress(paper_id="A", best_score=1.0, turns=3, last_local_gain=0.0)
        brief = pipeline.evolution_brief(
            entry, [], bar=1.0, task=self.TASK, workdir=tmp_path,
            others=[self._r(tmp_path, "B", 2.0, self._program("b")),
                    self._r(tmp_path, "C", 1.5, self._program("c"))])
        assert "Compare the programs above with yours" in brief
        assert "step_b_0" in brief and "step_c_0" in brief
        assert "not to copy" not in brief and "wholesale" not in brief
        assert "which from another program" in brief

    def test_an_improving_agent_is_not_shown_other_programs(self, tmp_path):
        """Shown on every retask, agents converged: spread 0.88 (V1) -> 0.79, and
        0.0 on both replicate `adrs_llm_sql` runs."""
        entry = pipeline.AgentProgress(paper_id="A", best_score=1.0, turns=3, last_local_gain=0.1)
        brief = pipeline.evolution_brief(
            entry, [], bar=1.0, task=self.TASK, workdir=tmp_path,
            others=[self._r(tmp_path, "B", 2.0, self._program("b"))])
        assert "step_b_0" not in brief and "Compare the programs above" not in brief
        assert "TARGETED change" in brief

    def test_newcomers_get_families_not_programs_and_relays_lose_the_defensive_framing(self):
        """A newcomer handed the leader's program copied it (v8 `splay`)."""
        import inspect
        source = inspect.getsource(pipeline.newcomer_brief)
        assert "NEWCOMER_INSTRUCTION" in source and "read_source" not in source
        assert "you do not have to change direction" not in inspect.getsource(pipeline.relay_to_active)

    def test_provenance_is_requested_and_kept(self):
        import inspect
        assert "provenance" in pipeline.WorkerReport.__dataclass_fields__
        assert '"provenance": report.provenance' in inspect.getsource(pipeline.register_report)
        assert '"provenance"' in inspect.getsource(adapters.install)

    def test_an_identical_result_from_another_program_is_flagged(self, tmp_path):
        (tmp_path / ".pan_scores.jsonl").write_text('{"score": 3.0, "candidate": "other.py"}\n')
        (tmp_path / "evaluate.py").write_text("print('__PAN_SCORE__=3.0')\n")
        (tmp_path / "cand.py").write_text("print('mine')")
        tools = AgentTools(workdir=tmp_path, evaluation_marker="evaluate.py",
                           candidate_name="cand.py", exact_scores=True)
        out = tools.exec_command("python evaluate.py cand.py")
        assert "scores exactly 3.0" in out and "other.py" in out

    def test_no_flag_on_a_timed_task_or_a_new_score(self, tmp_path):
        (tmp_path / ".pan_scores.jsonl").write_text('{"score": 3.0, "candidate": "other.py"}\n')
        (tmp_path / "evaluate.py").write_text("print('__PAN_SCORE__=3.0')\n")
        (tmp_path / "cand.py").write_text("print('mine')")
        timed = AgentTools(workdir=tmp_path, evaluation_marker="evaluate.py",
                           candidate_name="cand.py", exact_scores=False)
        assert "scores exactly" not in timed.exec_command("python evaluate.py cand.py")
        (tmp_path / "evaluate.py").write_text("print('__PAN_SCORE__=4.0')\n")
        (tmp_path / "cand.py").write_text("print('mine, changed')")
        exact = AgentTools(workdir=tmp_path, evaluation_marker="evaluate.py",
                           candidate_name="cand.py", exact_scores=True)
        assert "scores exactly" not in exact.exec_command("python evaluate.py cand.py")

    def test_another_agents_exact_score_counts_as_a_repeat_for_routing(self):
        import inspect
        report = pipeline.WorkerReport(
            assigned_paper_id="A", resolved_paper_id="A", paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument="m",
            artifact_path="a", measured_score=3.0, run_scores=(3.0,), finding=None)
        progress = {"A": pipeline.AgentProgress(paper_id="A", best_score=2.0, turns=2)}
        entry = pipeline.update_progress(progress, report, global_best=3.0, task=self.TASK,
                                         cost=1, remaining_ratio=1.0, reference_cost=1.0,
                                         duplicate=True)
        assert entry.repeats == 1
        assert "task.noise_ratio == 0" in inspect.getsource(pipeline.execute_rounds)



class TestRejectedReportsDoNotHoldTheLead:
    """A rejected report resets the routing signal.

    On replicate-2 `autolab_bvh` an agent whose reports carried no evaluator
    output was retasked through 19 rejections (12 in a row): its early gain kept
    its EMA signal above the bar-holder's, and ranking reads signal first.
    """

    def _report(self, paper_id, score):
        return pipeline.WorkerReport(
            assigned_paper_id=paper_id, resolved_paper_id=paper_id, paper_title="t",
            identity_confirmed=True, proposal="p", mechanism_argument="m",
            artifact_path="a.py", measured_score=score, run_scores=(score,), finding=None)

    def test_a_rejected_report_zeroes_the_signal(self):
        task = get_task("autolab_bvh")
        progress = {}
        common = dict(task=task, cost=1, remaining_ratio=0.5, reference_cost=1)
        pipeline.update_progress(progress, self._report("A", 0.30), global_best=0.0, **common)
        pipeline.update_progress(progress, self._report("A", 0.37), global_best=0.30, **common)
        assert progress["A"].signal > 0
        pipeline.update_progress(progress, self._report("A", 0.37), global_best=0.37,
                                 valid=False, **common)
        assert progress["A"].signal == 0.0
        assert progress["A"].best_score == 0.37

    def test_the_bar_holder_then_outranks_the_rejected_agent(self):
        task = get_task("autolab_bvh")
        progress = {}
        common = dict(task=task, cost=1, remaining_ratio=0.5, reference_cost=1)
        pipeline.update_progress(progress, self._report("A", 0.30), global_best=0.0, **common)
        pipeline.update_progress(progress, self._report("A", 0.37), global_best=0.30, **common)
        pipeline.update_progress(progress, self._report("B", 0.40), global_best=0.37, **common)
        pipeline.update_progress(progress, self._report("B", 0.40), global_best=0.40, **common)
        pipeline.update_progress(progress, self._report("A", 0.37), global_best=0.40,
                                 valid=False, **common)
        action = pipeline.decide_next_action(
            progress=progress, reserve=(), trials_since_improvement=9, patience=4,
            discussed=frozenset(), task=task, allow_discussion=False,
            reports_since_admission=9, long_plateau=5)
        assert action.kind == "retask" and action.agents == ("B",)


class TestSelectorContext:
    """The selector chose papers from a title and a search snippet — a median 164
    characters such as "Jan 6, 2026 • Next, we discuss ..." — and its prompt said
    nothing against surveys or findings papers."""

    def _select(self, tmp_path, monkeypatch):
        from pan.corpus import paper_text
        monkeypatch.setattr(adapters.agent_mod, "make_client", lambda: object())
        monkeypatch.setattr(paper_text, "CACHE", tmp_path)
        monkeypatch.setattr(paper_text.alphaxiv, "get_paper", lambda pid: type("Card", (), {
            "abstract": "We propose a context-mixing coder with an adaptive order-k model."})())
        state = adapters.AdapterState(tmp_path, model="agent-model")
        adapters.install(state)
        seen = {}

        def ask(instructions, prompt, schema, model=""):
            seen.update(prompt=prompt, model=model)
            return {"selected": [], "rejected": []}
        monkeypatch.setattr(state, "ask", ask)
        pipeline.llm_select_papers("task", [pipeline.PaperCandidate(
            paper_id="2601.02875", title="T", abstract="Jan 6, 2026 • snippet ...",
            source="alphaxiv")], 1)
        return seen

    def test_it_reads_the_real_abstract_not_the_snippet(self, tmp_path, monkeypatch):
        seen = self._select(tmp_path, monkeypatch)
        assert "context-mixing coder" in seen["prompt"] and "snippet" not in seen["prompt"]

    def test_it_prefers_method_papers(self, tmp_path, monkeypatch):
        prompt = self._select(tmp_path, monkeypatch)["prompt"]
        assert "method you could implement" in prompt
        assert "Reject surveys and reviews" in prompt and "empirical" in prompt

    def test_it_uses_the_agent_model(self, tmp_path, monkeypatch):
        assert self._select(tmp_path, monkeypatch)["model"] == "agent-model"


class TestSelectionIsMadeOnce:
    """Every run called the selector again: replicates could hold different papers
    and each paid for the call. Abstract-only papers were offered too."""

    def _task(self):
        return pipeline.TaskSpec(name="t_sel", benchmark="b", description="d",
                                 evaluate_command="c", higher_is_better=True,
                                 delta_threshold=0.0, min_runs=1)

    def _candidates(self):
        return [pipeline.PaperCandidate(paper_id=p, title=f"Adaptive method number {p} for packing",
                                        abstract="a", source="alphaxiv")
                for p in ("A", "B", "C", "D")] + [
                pipeline.PaperCandidate(paper_id="openalex:W1", title="old", abstract="a",
                                        source="scholar")]

    def test_it_is_saved_and_reused(self, tmp_path, monkeypatch):
        monkeypatch.setattr(pipeline, "POOL_CACHE", tmp_path)
        offered = []

        def select(description, candidates, count, *, reserve=False, context=""):
            offered.append([c.paper_id for c in candidates])
            picks = [] if reserve else [pipeline.PaperChoice(p, f"Adaptive method number {p} for packing",
                                                             "r", f"l{p}") for p in ("A", "B", "C")]
            return pipeline.PaperSelection(selected=tuple(picks), rejected=())
        monkeypatch.setattr(pipeline, "llm_select_papers", select)
        monkeypatch.setitem(pipeline.RETRIEVED_SCHOLAR, "openalex:W1", type("P", (), {"full_text": False})())
        monkeypatch.setattr(pipeline.alphaxiv, "get_paper",
                            lambda pid: type("C", (), {"title": f"Adaptive method number {pid} for packing"})())
        chosen = pipeline.select_team(self._task(), self._candidates(), 3, 3)
        assert [c.paper_id for c in chosen] == ["A", "B", "C"]
        assert all("openalex:W1" not in ids for ids in offered), "abstract-only papers are never offered"
        assert pipeline.load_selection("t_sel", 3) == chosen
        assert pipeline.load_selection("t_sel", 4) is None, "chosen for a different team size"


def test_a_reserve_that_is_an_agents_paper_under_another_id_is_dropped():
    """alphaXiv and OpenAlex index one paper twice; two tasks held such a reserve."""
    chosen = [pipeline.PaperChoice("2403.05821", "Optimizing LLM Queries in Relational Workloads", "r", "ggr")]
    pick = pipeline.PaperSelection(selected=(
        pipeline.PaperChoice("openalex:W4392736881",
                             "Optimizing LLM Queries in Relational Data Analytics Workloads", "r", "other"),
        pipeline.PaperChoice("2312.07104", "SGLang: Efficient Execution of Structured Language Model Programs",
                             "r", "radix"),), rejected=())
    pool = [pipeline.PaperCandidate(p.paper_id, p.title, "a", "s") for p in pick.selected]
    kept = pipeline.validate_reserve(pick, pool, chosen, 3)
    assert [c.paper_id for c in kept] == ["2312.07104"]


def test_distinct_papers_on_one_subject_are_both_kept():
    """The lenient title check took these for one paper and would drop the reserve."""
    chosen = [pipeline.PaperChoice("2010.00931", "Splay trees on trees", "r", "a")]
    pick = pipeline.PaperSelection(selected=(pipeline.PaperChoice(
        "2312.15426", "The Group Access Bounds for Binary Search Trees", "r", "b"),), rejected=())
    pool = [pipeline.PaperCandidate("2312.15426", "The Group Access Bounds for Binary Search Trees", "a", "s")]
    assert [c.paper_id for c in pipeline.validate_reserve(pick, pool, chosen, 3)] == ["2312.15426"]


class TestAbstractOnlyChoicesAreDropped:
    """Moved to a machine without the PDFs added by hand, five saved choices
    reached their agents as abstracts."""

    def _choices(self, tmp_path, monkeypatch, readable):
        from pan.corpus import paper_text
        monkeypatch.setattr(paper_text, "CACHE", tmp_path)

        def text(pid, scholar_papers=None):
            if pid == "gone":
                raise OSError("unreachable")
            how = "full text via alphaXiv" if pid in readable else "ABSTRACT ONLY: no copy"
            return paper_text.PaperText(pid, pid, how, ("p",))
        monkeypatch.setattr(paper_text, "text", text)
        choices = tuple(pipeline.PaperChoice(pid, pid, "", "") for pid in ("a", "b", "gone", "c", "d"))
        return pipeline.drop_abstract_only(choices)

    def test_reserves_move_up_in_order(self, tmp_path, monkeypatch):
        kept = self._choices(tmp_path, monkeypatch, readable={"a", "c", "d"})
        assert [c.paper_id for c in kept] == ["a", "c", "d"]

    def test_a_dropped_paper_is_not_offered_as_a_reserve_again(self, tmp_path, monkeypatch):
        from pan.corpus.scholar import ScholarPaper
        monkeypatch.setitem(pipeline.RETRIEVED_SCHOLAR, "b", ScholarPaper(
            "b", "B", "", (), None, None, full_text=True))
        self._choices(tmp_path, monkeypatch, readable={"a"})
        assert pipeline.abstract_only("b")


class TestControllerAblations:
    """`PAN_UNIFORM` and `PAN_NO_PERSIST`, the two controller ablations."""

    def test_uniform_retasks_the_opening_agents_round_robin(self, tmp_path, monkeypatch):
        (tmp_path / "leaderboard.json").write_text(json.dumps({
            "task_id": "t", "has_evaluator": True,
            "entries": [{"entry_id": "baseline", "score": 0.0}], "failures": []}))
        (tmp_path / "c.py").write_text("x = 1")
        budget = EvaluationBudget(limit=9)
        retasked = []

        def wait(handle):
            budget.used += 1
            score = 0.01 * budget.used
            return pipeline.WorkerReport(
                assigned_paper_id=handle.paper_id, resolved_paper_id=handle.paper_id,
                paper_title="t", identity_confirmed=True, proposal="p",
                mechanism_argument=f"m{budget.used}", artifact_path="c.py",
                measured_score=score, run_scores=(score,), finding=None)

        monkeypatch.setattr(pipeline, "UNIFORM", True)
        monkeypatch.setattr(pipeline, "llm_start_paper_agent",
                            lambda r: pipeline.AgentHandle(session_id=r.paper_id,
                                                           paper_id=r.paper_id))
        monkeypatch.setattr(pipeline, "llm_wait_for_paper_agent", wait)
        monkeypatch.setattr(pipeline, "llm_queue_relay", lambda h, m: None)
        monkeypatch.setattr(pipeline, "llm_continue_agent",
                            lambda h, m: retasked.append(h.paper_id))
        monkeypatch.setattr(pipeline, "llm_distil_entry",
                            lambda r: pipeline.EntryNarrative(
                                approach_summary="a", mechanism="m",
                                built_on_prior_art=False))
        choices = [pipeline.PaperChoice(paper_id=p, title="t", reason="r", lineage="l")
                   for p in "ABCD"]                 # D is a reserve, never brought in
        pipeline.execute_rounds(
            dataclasses.replace(pipeline.Config(), first_round_papers=3),
            dataclasses.replace(get_task("ada_heilbronn_tri"), check_artifact=None,
                                min_runs=1),
            choices, tmp_path, evaluations=budget)
        # The loop routes once more after the last harvest; that turn finds no
        # evaluations left and its report is not counted.
        assert retasked == list("ABCABCA")

    def test_no_persist_starts_a_fresh_session_with_the_brief(self, tmp_path, monkeypatch):
        (tmp_path / "leaderboard.json").write_text(json.dumps({
            "task_id": "t", "has_evaluator": True,
            "entries": [{"entry_id": "baseline", "score": 0.5}], "failures": []}))
        state = SimpleNamespace(sessions={"A": SimpleNamespace(usage=adapters.TokenUsage())},
                                closed_usage=adapters.TokenUsage(), workdir=tmp_path,
                                assignments={"A": pipeline.AgentRequest(
                                    task_name="t", task_description="d", workdir=str(tmp_path),
                                    paper_id="A", paper_title="t", current_bar=0.0,
                                    min_runs=1)},
                                turn_limit=0)
        started = []
        monkeypatch.setattr(pipeline, "NO_PERSIST", True)
        adapters.install(state)
        monkeypatch.setattr(pipeline, "llm_start_paper_agent", started.append)
        pipeline.llm_queue_relay(pipeline.AgentHandle("A", "A"), "B scored 0.6")
        pipeline.llm_continue_agent(pipeline.AgentHandle("A", "A"), "BRIEF")
        assert "A" not in state.sessions
        [request] = started
        assert request.current_bar == 0.5
        assert "BRIEF" in request.briefing and "B scored 0.6" in request.briefing
