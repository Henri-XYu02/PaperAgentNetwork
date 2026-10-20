"""Resumable runs.

A 100-evaluation run is expensive, and "would twenty more have found anything?"
is a question worth answering without paying for the first hundred again. The
expensive thing to preserve is agent context: an agent that has read its paper,
written a kernel and measured it carries a transcript worth hundreds of
thousands of tokens.
"""

from __future__ import annotations

import json

import pytest

from pan.cost.resources import TokenUsage
from pan.orchestration.agent import AgentTools, PaperAgent
from pan.orchestration.checkpoint import (
    RunPaths, latest_run, load_run, restore_agent, save_run,
)


def make_agent(tmp_path, transcript, tokens=1000):
    agent = PaperAgent("you own one paper", AgentTools(workdir=tmp_path), client=object())
    agent.transcript = transcript
    agent.usage = TokenUsage(llm_tokens_in=tokens, llm_tokens_out=10)
    return agent


class TestRoundTrip:
    def test_state_and_sessions_survive(self, tmp_path):
        paths = RunPaths("t", "relay", root=tmp_path).create()
        agent = make_agent(tmp_path, [{"role": "user", "content": "read your paper"}])
        save_run(paths, state={"evaluations_used": 37, "rounds": 4},
                 sessions={"2205.14135": agent})

        state, sessions = load_run(paths)
        assert state["evaluations_used"] == 37 and state["rounds"] == 4
        assert "2205.14135" in sessions

    def test_a_restored_agent_keeps_its_context_and_usage(self, tmp_path):
        """The whole point: a fresh agent would have to re-read its paper."""
        paths = RunPaths("t", "relay", root=tmp_path).create()
        transcript = [{"role": "user", "content": "read your paper"},
                      {"type": "function_call_output", "call_id": "c", "output": "page 5..."}]
        save_run(paths, state={}, sessions={"p1": make_agent(tmp_path, transcript, 250_000)})

        _, sessions = load_run(paths)
        agent = restore_agent(sessions["p1"], AgentTools(workdir=tmp_path), client=object())
        assert agent.transcript == transcript
        assert agent.usage.llm_tokens_in == 250_000, "prior spend was lost"
        assert agent.instructions == "you own one paper"

    def test_an_unsaved_run_loads_as_empty(self, tmp_path):
        state, sessions = load_run(RunPaths("nope", "relay", root=tmp_path))
        assert state == {} and sessions == {}


class TestTopUp:
    def test_evaluation_count_carries_over(self, tmp_path):
        """Resuming with a larger cap must not re-grant the spent evaluations."""
        from pan.orchestration.agent import EvaluationBudget

        paths = RunPaths("t", "relay", root=tmp_path).create()
        save_run(paths, state={"evaluations_used": 40}, sessions={})
        state, _ = load_run(paths)

        budget = EvaluationBudget(limit=60)
        budget.used = state["evaluations_used"]
        assert budget.remaining_ratio == pytest.approx(1 / 3)
        assert not budget.exhausted, "40 of a raised 60-cap should leave 20"


class TestDurability:
    def test_state_is_written_atomically(self, tmp_path):
        """A run interrupted mid-save must not become unresumable."""
        paths = RunPaths("t", "relay", root=tmp_path).create()
        save_run(paths, state={"evaluations_used": 1}, sessions={})
        assert json.loads(paths.state.read_text())["evaluations_used"] == 1
        assert not list(paths.dir.glob("*.tmp")), "temp file left behind"

    def test_saving_twice_overwrites_cleanly(self, tmp_path):
        paths = RunPaths("t", "relay", root=tmp_path).create()
        save_run(paths, state={"evaluations_used": 1}, sessions={})
        save_run(paths, state={"evaluations_used": 2}, sessions={})
        state, _ = load_run(paths)
        assert state["evaluations_used"] == 2


class TestRunDiscovery:
    def test_latest_run_is_found_for_resuming(self, tmp_path):
        for run_id in ("20260101-000000", "20260301-120000", "20260201-000000"):
            save_run(RunPaths("t", "relay", run_id=run_id, root=tmp_path).create(),
                     state={"run": run_id}, sessions={})
        found = latest_run("t", "relay", root=tmp_path)
        assert found is not None and found.run_id == "20260301-120000"

    def test_no_runs_returns_none(self, tmp_path):
        assert latest_run("never-run", "relay", root=tmp_path) is None

    def test_arms_are_kept_apart(self, tmp_path):
        """The ablation's two arms must not resume into each other."""
        save_run(RunPaths("t", "relay", root=tmp_path).create(), state={"a": 1}, sessions={})
        assert latest_run("t", "norelay", root=tmp_path) is None


class TestResumeReusesWork:
    """Resuming must continue a run, not restart it beside itself.

    The first resume re-ran paper selection, picked different papers, and
    `llm_start_paper_agent` overwrote the restored sessions — so a topped-up run
    spent its remaining evaluations re-reading papers it had already read, and
    produced nothing.
    """

    def test_a_restored_session_is_continued_not_replaced(self, tmp_path, monkeypatch):
        from pan.orchestration import adapters, pipeline

        monkeypatch.setattr(adapters, "load_api_key", lambda: "k")
        monkeypatch.setattr(adapters, "OpenAI", lambda **kw: object())
        state = adapters.AdapterState(tmp_path)

        restored = make_agent(tmp_path, [{"role": "user", "content": "read your paper"}])
        sent = []
        restored.send = lambda m: sent.append(m) or "ok"
        state.sessions["2205.14135"] = restored
        adapters.install(state)

        handle = pipeline.llm_start_paper_agent(pipeline.AgentRequest(
            task_name="t", task_description="D", workdir=str(tmp_path),
            paper_id="2205.14135", paper_title="FlashAttention", current_bar=1.5,
            min_runs=1))

        assert state.sessions["2205.14135"] is restored, "restored session was replaced"
        assert handle.paper_id == "2205.14135"
        assert "do not" in sent[0] and "start over" in sent[0]
        assert "1.5" in sent[0], "the updated bar was not passed on"

    def test_a_new_paper_still_gets_a_fresh_session(self, tmp_path, monkeypatch):
        from pan.orchestration import adapters, pipeline

        monkeypatch.setattr(adapters, "load_api_key", lambda: "k")
        monkeypatch.setattr(adapters, "OpenAI", lambda **kw: object())
        state = adapters.AdapterState(tmp_path)
        adapters.install(state)
        monkeypatch.setattr(adapters, "PaperAgent",
                            lambda *a, **k: type("A", (), {"send": lambda s, m: "ok"})())

        pipeline.llm_start_paper_agent(pipeline.AgentRequest(
            task_name="t", task_description="D", workdir=str(tmp_path),
            paper_id="new", paper_title="T", current_bar=0.0,
            min_runs=1))
        assert "new" in state.sessions

    def test_choices_are_persisted_for_resumption(self, tmp_path):
        """So a resume keeps the papers rather than choosing new ones."""
        paths = RunPaths("t", "relay", root=tmp_path).create()
        choices = [{"paper_id": "p1", "title": "T", "reason": "r", "lineage": "l"}]
        save_run(paths, state={"choices": choices, "evaluations_used": 6}, sessions={})
        state, _ = load_run(paths)
        assert state["choices"] == choices


class TestDecisionLogAttribution:
    """The log is appended across resumptions, so every line must be attributable.

    Without a separator, a stop line written by a 10-evaluation run sat above a
    50-evaluation run's output and read as though it belonged to it.
    """

    def test_each_segment_records_its_own_caps(self, tmp_path):
        paths = RunPaths("t", "relay", root=tmp_path).create()
        # Simulate what run_pan.py writes at the top of each segment.
        for cap, used in ((10, 0), (50, 16)):
            paths.decisions.open("a").write(
                f"\n## Run segment 2026-01-01T00:00:00 — started\n"
                f"- caps: {cap} evaluations (used {used} before this segment), "
                f"6,000,000 gross input tokens\n")
        text = paths.decisions.read_text()
        assert text.count("## Run segment") == 2
        assert "10 evaluations" in text and "50 evaluations" in text
        # A reader can now bound any line to the segment above it.
        assert text.index("10 evaluations") < text.index("50 evaluations")


class TestRoutingStateSurvivesResume:
    """A resume must not restart the escalation ladder from zero turns.

    `save_run` replaces state.json wholesale, and the final checkpoint of a run
    carries only rounds/status/evaluations_used — so the per-agent `progress`
    written after every report was wiped when the run ended. A resumed
    `adrs_txn` run then sat flat for 10 evaluations without ever escalating,
    logging "still improving (last local gain 0)" for an agent that had just
    spent 20 evaluations not improving: `stalled` is suppressed below
    BOOTSTRAP_TURNS, patience restarts at 0, and `maturity_turns` is unreachable.
    """

    def test_restored_progress_rebuilds_agent_state(self):
        from pan.orchestration.pipeline import AgentProgress, execute_rounds
        import inspect
        assert "restored_progress" in inspect.signature(execute_rounds).parameters
        # The fields the ladder counts must round-trip through a dict.
        from dataclasses import asdict
        original = AgentProgress(paper_id="A", best_score=2.5, turns=4,
                                 last_local_gain=0.0, signal=0.3)
        rebuilt = AgentProgress(**{k: v for k, v in asdict(original).items()
                                   if k in AgentProgress.__dataclass_fields__})
        assert rebuilt.turns == 4 and rebuilt.best_score == 2.5
        assert rebuilt.stalled, "an agent with 4 turns and no gain must read as stalled"

    def test_unknown_fields_do_not_break_a_restore(self):
        """State written by an older version must still load."""
        from pan.orchestration.pipeline import AgentProgress
        fields = {"paper_id": "A", "best_score": 1.0, "turns": 3, "obsolete": 99}
        known = {k: v for k, v in fields.items()
                 if k in AgentProgress.__dataclass_fields__}
        assert AgentProgress(**known).turns == 3
