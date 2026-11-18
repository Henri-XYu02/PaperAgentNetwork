"""The tool loop that replaces `codex exec` (no network in these tests).

The loop reproduces what codex subagents were measured to do — confirm the
paper, read it, read the task's code, measure, then iterate write/build/measure.
What is asserted here is the machinery around that: tool dispatch, the write
sandbox, output truncation, session durability and token accounting.
"""

from __future__ import annotations

import pathlib
import sys
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from pan.orchestration.agent import MAX_TOOL_OUTPUT, AgentTools, PaperAgent


class FakeClient:
    """Scripted Responses-API client: each entry is a list of output items."""

    def __init__(self, scripted):
        self._scripted = list(scripted)
        self.calls = []
        self.responses = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        output = self._scripted.pop(0)
        text = "".join(i.content for i in output if i.type == "message")
        return SimpleNamespace(
            output=output, output_text=text,
            usage=SimpleNamespace(
                input_tokens=100, output_tokens=10,
                input_tokens_details=SimpleNamespace(cached_tokens=40),
                output_tokens_details=SimpleNamespace(reasoning_tokens=5)),
        )


def message(text):
    return SimpleNamespace(type="message", content=text,
                           model_dump=lambda **k: {"type": "message", "content": text})


def tool_call(name, arguments, call_id="c1"):
    return SimpleNamespace(
        type="function_call", name=name, arguments=json.dumps(arguments), call_id=call_id,
        model_dump=lambda **k: {"type": "function_call", "name": name, "call_id": call_id},
    )


class TestTools:
    def test_exec_reports_exit_code_and_streams(self, tmp_path):
        out = AgentTools(workdir=tmp_path).exec_command("echo hi; echo bad >&2; exit 3")
        assert "exit=3" in out and "hi" in out and "bad" in out

    def test_writes_land_in_the_workdir(self, tmp_path):
        AgentTools(workdir=tmp_path).write_file("sub/solve.cu", "int main(){}")
        assert (tmp_path / "sub" / "solve.cu").read_text() == "int main(){}"

    @pytest.mark.parametrize("path", ["../escape.txt", "/etc/passwd"])
    def test_writes_outside_the_workdir_are_refused(self, tmp_path, path):
        """An agent asked to optimise solve.cu has no business editing the
        harness that scores it."""
        result = AgentTools(workdir=tmp_path).write_file(path, "x")
        assert "refused" in result
        assert not (tmp_path.parent / "escape.txt").exists()

    def test_output_is_truncated(self, tmp_path):
        """One `cat` of a large file would otherwise end the session."""
        big = tmp_path / "big.txt"
        big.write_text("A" * (MAX_TOOL_OUTPUT * 3))
        out = AgentTools(workdir=tmp_path).exec_command("cat big.txt")
        assert len(out) < MAX_TOOL_OUTPUT * 2
        assert "elided" in out

    def test_corpus_tools_are_exposed(self, tmp_path):
        names = [t["name"] for t in AgentTools(workdir=tmp_path).schema()]
        assert "exec_command" in names and "write_file" in names
        assert "pan_get_full_text" in names and "pan_find_papers" in names

    def test_schema_is_responses_shape_not_chat_shape(self, tmp_path):
        """Reasoning models refuse chat-completions function tools, and turning
        reasoning off in a coding agent defeats the purpose."""
        for tool in AgentTools(workdir=tmp_path).schema():
            assert tool["type"] == "function"
            assert "name" in tool and "function" not in tool


class TestLoop:
    def test_runs_tools_then_returns_prose(self, tmp_path):
        client = FakeClient([
            [tool_call("write_file", {"path": "a.py", "content": "print(1)"})],
            [message("done")],
        ])
        agent = PaperAgent("sys", AgentTools(workdir=tmp_path), client=client)
        assert agent.send("go") == "done"
        assert (tmp_path / "a.py").read_text() == "print(1)"

    def test_tool_errors_are_returned_to_the_agent_not_raised(self, tmp_path):
        """A malformed call is something the model can see and correct; losing
        the session to it would throw away the whole context."""
        client = FakeClient([
            [tool_call("write_file", {"wrong_arg": 1})],
            [message("recovered")],
        ])
        agent = PaperAgent("sys", AgentTools(workdir=tmp_path), client=client)
        assert agent.send("go") == "recovered"
        assert any(i.get("type") == "function_call_output" and "tool error" in i["output"]
                   for i in agent.transcript)

    def test_unknown_tool_is_reported(self, tmp_path):
        assert "unknown tool" in AgentTools(workdir=tmp_path).call("nope", {})

    def test_session_persists_across_sends(self, tmp_path):
        """This is what makes re-tasking and discussion work."""
        client = FakeClient([[message("first")], [message("second")]])
        agent = PaperAgent("sys", AgentTools(workdir=tmp_path), client=client)
        agent.send("one")
        agent.send("two")
        sent = client.calls[-1]["input"]
        assert any(i.get("content") == "one" for i in sent), "earlier turn was dropped"
        assert client.calls[-1]["instructions"] == "sys"

    def test_step_limit_stops_a_runaway_loop(self, tmp_path):
        client = FakeClient([[tool_call("exec_command", {"cmd": "true"})]] * 10)
        agent = PaperAgent("sys", AgentTools(workdir=tmp_path), client=client, max_steps=3)
        assert "step limit" in agent.send("go")
        assert len(client.calls) == 3

    def test_usage_accumulates_per_category(self, tmp_path):
        client = FakeClient([[tool_call("exec_command", {"cmd": "true"})], [message("ok")]])
        agent = PaperAgent("sys", AgentTools(workdir=tmp_path), client=client)
        agent.send("go")
        assert agent.usage.as_dict() == {
            "llm_tokens_in": 200, "llm_tokens_cached_in": 80,
            "llm_tokens_out": 20, "llm_tokens_reasoning_out": 10,
        }


class TestContextManagement:
    """Shedding context without blinding the agent.

    Measured failure: an agent's transcript reached 498,670 chars, the threshold
    fired at 400,000, and the loop blanked **all 111** of its tool outputs. It
    then ran the evaluator 24 times without ever seeing a score, produced
    nothing, and spent 4.5M tokens. The agent that won the same run used 370k
    chars, was never elided, and spent 2.0M.
    """

    def _agent(self, tmp_path, model="gpt-5"):
        return PaperAgent("sys", AgentTools(workdir=tmp_path),
                          model=model, client=FakeClient([]))

    def test_threshold_follows_the_model_window_not_a_constant(self, tmp_path):
        """400,000 chars was ~39% of the real window — it fired with most of the
        context still free."""
        from pan.orchestration import agent as mod

        budget = self._agent(tmp_path).context_budget_chars
        window_chars = mod.DEFAULT_CONTEXT_WINDOW_TOKENS * mod.CHARS_PER_TOKEN
        assert 0.6 * window_chars < budget < 0.8 * window_chars
        assert budget > 400_000

    def test_a_transcript_under_budget_is_untouched(self, tmp_path):
        agent = self._agent(tmp_path)
        agent.transcript = [{"type": "function_call_output", "call_id": "c",
                             "output": "small"}]
        assert agent._fit_context() == 0
        assert agent.transcript[0]["output"] == "small"

    def test_recent_outputs_are_never_elided(self, tmp_path):
        """The rule that would have prevented the observed failure."""
        from pan.orchestration import agent as mod

        agent = self._agent(tmp_path)
        agent.transcript = [
            {"type": "function_call_output", "call_id": f"c{i}", "output": "X" * 90_000}
            for i in range(40)
        ]
        agent._fit_context()
        recent = agent.transcript[-mod.PROTECTED_RECENT_OUTPUTS:]
        assert all(i["output"] != mod.ELIDED for i in recent), "recent results were blanked"

    def test_something_always_survives(self, tmp_path):
        """Blanking every output leaves the agent working blind."""
        from pan.orchestration import agent as mod

        agent = self._agent(tmp_path)
        agent.transcript = [
            {"type": "function_call_output", "call_id": f"c{i}", "output": "Y" * 200_000}
            for i in range(30)
        ]
        agent._fit_context()
        kept = [i for i in agent.transcript if i["output"] != mod.ELIDED]
        assert len(kept) >= mod.PROTECTED_RECENT_OUTPUTS

    def test_the_largest_outputs_go_first(self, tmp_path):
        """One `cat` of a big file costs more than twenty small results, and the
        oldest outputs are often the paper-reading the agent still needs."""
        from pan.orchestration import agent as mod

        agent = self._agent(tmp_path)
        small = {"type": "function_call_output", "call_id": "small", "output": "tiny"}
        huge = {"type": "function_call_output", "call_id": "huge", "output": "Z" * 800_000}
        agent.transcript = [small, huge] + [
            {"type": "function_call_output", "call_id": f"p{i}", "output": "k"}
            for i in range(mod.PROTECTED_RECENT_OUTPUTS)
        ]
        agent._fit_context()
        assert huge["output"] == mod.ELIDED, "the large output was not shed"
        assert small["output"] == "tiny", "a small old output was shed instead"

    def test_call_and_output_stay_paired(self, tmp_path):
        """Removing an item instead of blanking it breaks the next request."""
        agent = self._agent(tmp_path)
        agent.transcript = [
            {"type": "function_call", "name": "exec_command", "call_id": f"c{i}"}
            if i % 2 == 0 else
            {"type": "function_call_output", "call_id": f"c{i-1}", "output": "Z" * 200_000}
            for i in range(40)
        ]
        before = len(agent.transcript)
        agent._fit_context()
        assert len(agent.transcript) == before
        calls = sum(1 for i in agent.transcript if i.get("type") == "function_call")
        outputs = sum(1 for i in agent.transcript if i.get("type") == "function_call_output")
        assert calls == outputs


class TestModelSlots:
    """Agents and manager judgement can use different models.

    Judgement calls were measured at 5-11% of the manager's budget, and the
    manager at 22-31% of a run — so a cheaper judgement model saves a couple of
    percent. It is worth taking, but the manager's real cost was waiting
    (41-71%), which this architecture removes entirely by being synchronous.
    """

    def test_judgement_defaults_to_the_agent_model(self, tmp_path, monkeypatch):
        from pan.orchestration import adapters

        monkeypatch.setattr(adapters.agent_mod, "make_client", lambda: object())
        state = adapters.AdapterState(tmp_path, model="agent-m")
        assert state.judgement_model == mod_default()

    def test_judgement_model_can_be_cheaper_than_the_agent_model(self, tmp_path, monkeypatch):
        from pan.orchestration import adapters

        monkeypatch.setattr(adapters.agent_mod, "make_client", lambda: object())
        state = adapters.AdapterState(tmp_path, model="big", judgement_model="small")
        assert (state.model, state.judgement_model) == ("big", "small")


def mod_default():
    from pan.orchestration.agent import DEFAULT_MODEL

    return DEFAULT_MODEL


class TestEvaluationBudget:
    """Candidate evaluations — the unit that makes PAN comparable to
    evolutionary program search.

    Those systems report budget as iterations, and one iteration is one
    generated candidate that gets scored. Tokens cannot be the shared unit
    (model- and prompt-dependent); evaluations can.
    """

    def test_scoring_commands_are_counted(self, tmp_path):
        from pan.orchestration.agent import EvaluationBudget

        budget = EvaluationBudget(limit=100)
        tools = AgentTools(workdir=tmp_path, evaluation_marker="evaluate.py",
                           evaluations=budget)
        tools.exec_command("python evaluate.py cand.json")
        assert budget.used == 1

    def test_other_commands_are_not_counted(self, tmp_path):
        from pan.orchestration.agent import EvaluationBudget

        budget = EvaluationBudget(limit=100)
        tools = AgentTools(workdir=tmp_path, evaluation_marker="evaluate.py",
                           evaluations=budget)
        for cmd in ("make", "cat solve.cu", "ls -la"):
            tools.exec_command(cmd)
        assert budget.used == 0, "building and reading are not candidate evaluations"

    def test_the_cap_refuses_further_scoring(self, tmp_path):
        from pan.orchestration.agent import EvaluationBudget

        budget = EvaluationBudget(limit=2)
        tools = AgentTools(workdir=tmp_path, evaluation_marker="evaluate.py",
                           evaluations=budget)
        tools.exec_command("python evaluate.py a")
        tools.exec_command("python evaluate.py b")
        out = tools.exec_command("python evaluate.py c")
        assert "refused" in out and "budget is spent" in out
        assert budget.used == 2, "a refused call must not consume budget"

    def test_the_agent_is_told_to_report_rather_than_left_stuck(self, tmp_path):
        from pan.orchestration.agent import EvaluationBudget

        tools = AgentTools(workdir=tmp_path, evaluation_marker="evaluate.py",
                           evaluations=EvaluationBudget(limit=0 or 1))
        tools.exec_command("python evaluate.py a")
        assert "Report your best measured result" in tools.exec_command("python evaluate.py b")

    def test_uncapped_by_default(self, tmp_path):
        from pan.orchestration.agent import EvaluationBudget

        budget = EvaluationBudget()
        tools = AgentTools(workdir=tmp_path, evaluation_marker="evaluate.py",
                           evaluations=budget)
        for _ in range(200):
            tools.exec_command("python evaluate.py x")
        assert not budget.exhausted and budget.remaining_ratio == 1.0

    def test_remaining_ratio_drives_the_cost_calibrated_policy(self, tmp_path):
        """Feeds `remaining_ratio` in the routing utility, so exploration turns
        into exploitation as evaluations are consumed."""
        from pan.orchestration.agent import EvaluationBudget

        budget = EvaluationBudget(limit=100)
        budget.used = 90
        assert abs(budget.remaining_ratio - 0.1) < 1e-9


class TestApplyDiff:
    """Targeted edits (AlphaEvolve / OpenEvolve SEARCH-REPLACE).

    A whole-file rewrite discards what was already working — an agent that had
    reached 2.4776 came back worse after rewriting. These systems make the edit
    targeted precisely to prevent that, and it is far cheaper in output tokens.
    """

    def _file(self, tmp_path, text="def f(x):\n    return x * 2\n"):
        (tmp_path / "solve.py").write_text(text)
        return AgentTools(workdir=tmp_path)

    def test_applies_a_single_block(self, tmp_path):
        tools = self._file(tmp_path)
        out = tools.apply_diff("solve.py",
            "<<<<<<< SEARCH\n    return x * 2\n=======\n    return x * 3\n>>>>>>> REPLACE")
        assert "applied 1 block" in out
        assert "return x * 3" in (tmp_path / "solve.py").read_text()

    def test_applies_several_blocks(self, tmp_path):
        tools = self._file(tmp_path, "a = 1\nb = 2\n")
        out = tools.apply_diff("solve.py",
            "<<<<<<< SEARCH\na = 1\n=======\na = 10\n>>>>>>> REPLACE\n"
            "<<<<<<< SEARCH\nb = 2\n=======\nb = 20\n>>>>>>> REPLACE")
        assert "applied 2 block" in out
        assert (tmp_path / "solve.py").read_text() == "a = 10\nb = 20\n"

    def test_missing_search_text_is_reported_not_guessed(self, tmp_path):
        """A near-miss applied to the wrong place is worse than a failed edit."""
        tools = self._file(tmp_path)
        out = tools.apply_diff("solve.py",
            "<<<<<<< SEARCH\n    return x * 99\n=======\n    return x * 3\n>>>>>>> REPLACE")
        assert "not found" in out and "no changes applied" in out
        assert "return x * 2" in (tmp_path / "solve.py").read_text()

    def test_ambiguous_match_is_refused(self, tmp_path):
        tools = self._file(tmp_path, "x = 1\nx = 1\n")
        out = tools.apply_diff("solve.py",
            "<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE")
        assert "appears 2 times" in out
        assert (tmp_path / "solve.py").read_text() == "x = 1\nx = 1\n"

    def test_a_partly_valid_diff_applies_nothing(self, tmp_path):
        """All or nothing: a half-applied diff leaves a file neither the agent
        nor the evaluator can reason about."""
        tools = self._file(tmp_path, "a = 1\nb = 2\n")
        out = tools.apply_diff("solve.py",
            "<<<<<<< SEARCH\na = 1\n=======\na = 10\n>>>>>>> REPLACE\n"
            "<<<<<<< SEARCH\nnope\n=======\nx\n>>>>>>> REPLACE")
        assert "no changes applied" in out
        assert (tmp_path / "solve.py").read_text() == "a = 1\nb = 2\n"

    def test_malformed_diff_gets_the_format_back(self, tmp_path):
        tools = self._file(tmp_path)
        assert "SEARCH" in tools.apply_diff("solve.py", "just change it please")

    def test_refuses_outside_the_workdir(self, tmp_path):
        tools = self._file(tmp_path)
        assert "refused" in tools.apply_diff("../escape.py", "x")

    def test_a_symlinked_workdir_reports_success(self, tmp_path):
        """`runs/` is a symlink: the edit landed, then the success message raised
        ValueError, so agents in nearly every run were told a good edit failed."""
        real = tmp_path / "real"
        real.mkdir()
        (real / "solve.py").write_text("x = 1\n")
        (tmp_path / "link").symlink_to(real)
        tools = AgentTools(workdir=tmp_path / "link")
        assert tools.apply_diff("solve.py",
            "<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE").startswith("applied")
        assert tools.write_file("new.py", "y = 1\n").startswith("wrote")

    def test_missing_file_points_at_write_file(self, tmp_path):
        tools = self._file(tmp_path)
        out = tools.apply_diff("nope.py",
            "<<<<<<< SEARCH\na\n=======\nb\n>>>>>>> REPLACE")
        assert "does not exist" in out and "write_file" in out

    def test_the_tool_is_offered_and_preferred(self, tmp_path):
        schema = {t["name"]: t for t in self._file(tmp_path).schema()}
        assert "apply_diff" in schema
        assert "TARGETED" in schema["apply_diff"]["description"]
        assert "prefer apply_diff" in schema["write_file"]["description"]


class TestScoresComeFromTheEvaluator:
    """A measured number must never pass through a model to reach the record.

    The extraction step was observed producing `measured_score=0.8876,
    run_scores=[2.1]` from an agent whose evaluator output — and whose own prose
    — both said 2.3634049453. The rule that caught it was right; the fabrication
    was in the harness, not the agent.
    """

    def _tools(self, tmp_path, prints):
        (tmp_path / "evaluate.py").write_text(f"print('__PAN_SCORE__={prints}')")
        from pan.orchestration.agent import EvaluationBudget

        return AgentTools(workdir=tmp_path, evaluation_marker="evaluate.py",
                          evaluations=EvaluationBudget(limit=99))

    def test_a_scoring_run_is_recorded(self, tmp_path):
        tools = self._tools(tmp_path, 2.3634049453)
        tools.exec_command("python evaluate.py cand.py")
        assert tools.observed_scores == [2.3634049453]

    def test_non_scoring_commands_record_nothing(self, tmp_path):
        tools = self._tools(tmp_path, 1.0)
        tools.exec_command("ls")
        tools.exec_command("make")
        assert tools.observed_scores == []

    def test_every_evaluation_is_kept_in_order(self, tmp_path):
        tools = self._tools(tmp_path, 1.0)
        for value in (0.93, 1.68, 2.36):
            (tmp_path / "evaluate.py").write_text(f"print('__PAN_SCORE__={value}')")
            tools.exec_command("python evaluate.py cand.py")
        assert tools.observed_scores == [0.93, 1.68, 2.36]

    def test_diagnostics_before_the_tag_are_ignored(self, tmp_path):
        """Only the tagged score counts, whatever the evaluator prints first."""
        (tmp_path / "evaluate.py").write_text(
            "print('checking validity'); print(7); print('__PAN_SCORE__=2.5')")
        from pan.orchestration.agent import EvaluationBudget
        tools = AgentTools(workdir=tmp_path, evaluation_marker="evaluate.py",
                           evaluations=EvaluationBudget(limit=9))
        tools.exec_command("python evaluate.py cand.py")
        assert tools.observed_scores == [2.5]

    def test_unparseable_output_records_nothing_rather_than_guessing(self, tmp_path):
        (tmp_path / "evaluate.py").write_text("print('REJECTED: invalid packing')")
        from pan.orchestration.agent import EvaluationBudget
        tools = AgentTools(workdir=tmp_path, evaluation_marker="evaluate.py",
                           evaluations=EvaluationBudget(limit=9))
        tools.exec_command("python evaluate.py cand.py")
        assert tools.observed_scores == []


class TestUnchangedCandidateRefused:
    """Re-scoring an unchanged file costs an evaluation and returns a known number.

    Observed: four identical scores in a row on circle_packing_square and three
    on circle_packing_rect — evaluations spent to learn nothing.
    """

    def _setup(self, tmp_path):
        from pan.orchestration.agent import EvaluationBudget

        (tmp_path / "evaluate.py").write_text("print('__PAN_SCORE__=2.5')")
        (tmp_path / "cand.py").write_text("v = 1")
        budget = EvaluationBudget(limit=10)
        return AgentTools(workdir=tmp_path, evaluation_marker="evaluate.py",
                          evaluations=budget), budget

    def test_the_second_identical_scoring_is_refused(self, tmp_path):
        tools, budget = self._setup(tmp_path)
        tools.exec_command("python evaluate.py cand.py")
        out = tools.exec_command("python evaluate.py cand.py")
        assert "has not changed" in out
        assert budget.used == 1, "a refused re-score still consumed an evaluation"

    def test_the_refusal_reports_the_score_already_obtained(self, tmp_path):
        tools, _ = self._setup(tmp_path)
        tools.exec_command("python evaluate.py cand.py")
        assert "2.5" in tools.exec_command("python evaluate.py cand.py")

    def test_editing_the_file_allows_scoring_again(self, tmp_path):
        tools, budget = self._setup(tmp_path)
        tools.exec_command("python evaluate.py cand.py")
        (tmp_path / "cand.py").write_text("v = 2")
        out = tools.exec_command("python evaluate.py cand.py")
        assert "refused" not in out and budget.used == 2

    def test_a_different_candidate_is_unaffected(self, tmp_path):
        tools, budget = self._setup(tmp_path)
        (tmp_path / "other.py").write_text("v = 9")
        tools.exec_command("python evaluate.py cand.py")
        tools.exec_command("python evaluate.py other.py")
        assert budget.used == 2

    def test_an_absolute_interpreter_path_is_not_the_candidate(self, tmp_path):
        """`/abs/python evaluate.py cand.py` must not latch onto the binary.

        Observed on 2026-08-30: every scoring after the first was refused with
        "python has not changed", because the absolute interpreter path
        resolved to a real (never-changing) file and was taken as the candidate.
        """
        tools, budget = self._setup(tmp_path)
        cmd = f"{sys.executable} evaluate.py cand.py"
        tools.exec_command(cmd)
        (tmp_path / "cand.py").write_text("v = 2")
        out = tools.exec_command(cmd)
        assert "refused" not in out, out
        assert budget.used == 2
        assert tools._candidate_in(cmd).name == "cand.py"

    def test_an_unchanged_candidate_is_still_refused_with_an_absolute_interpreter(
        self, tmp_path
    ):
        tools, budget = self._setup(tmp_path)
        cmd = f"{sys.executable} evaluate.py cand.py"
        tools.exec_command(cmd)
        assert "has not changed" in tools.exec_command(cmd)
        assert budget.used == 1

    def test_a_path_outside_the_workdir_is_ignored(self, tmp_path):
        tools, _ = self._setup(tmp_path)
        assert tools._candidate_in("python evaluate.py ../outside.py") is None


class TestContextCompaction:
    """Long sessions are rewritten as a handover note, not merely elided.

    Eliding keeps a session runnable; it does not keep it sharp. Measured on
    real runs: 36-60k gross input tokens per tool call, 89-96% cached, with
    transcripts of 31-102 calls — cost grows quadratically in turns, and the
    model's attention to what matters degrades with the noise.
    """

    class FakeClient:
        """Records what it was asked; answers the compaction prompt with a note."""

        def __init__(self, note="MECHANISM: sec 3.2 tiling. BEST: 2.51 via hex seed."):
            self.note, self.calls = note, []
            self.responses = self

        def create(self, **kw):
            self.calls.append(kw)
            return SimpleNamespace(output=[], output_text=self.note, usage=None)

    def _agent(self, tmp_path, client, filler=1):
        agent = PaperAgent("system", AgentTools(workdir=tmp_path), client=client)
        agent.transcript = [
            {"type": "function_call_output", "call_id": str(i), "output": "x" * 40_000}
            for i in range(filler)]
        return agent

    def test_a_short_session_is_left_alone(self, tmp_path):
        client = self.FakeClient()
        agent = self._agent(tmp_path, client, filler=1)
        assert agent.compact() is False
        assert client.calls == [], "a short session paid for a compaction call"

    def test_a_long_session_becomes_its_handover_note(self, tmp_path):
        client = self.FakeClient()
        agent = self._agent(tmp_path, client, filler=20)
        assert agent.compact() is True
        assert len(agent.transcript) == 1
        assert "hex seed" in agent.transcript[0]["content"]
        assert agent.compactions == 1

    def test_compaction_starts_before_eliding_does(self, tmp_path):
        agent = self._agent(tmp_path, self.FakeClient(), filler=1)
        assert agent.compact_budget_chars < agent.context_budget_chars

    def test_an_empty_note_keeps_the_working_context(self, tmp_path):
        """A failed compaction must not erase the agent's memory."""
        agent = self._agent(tmp_path, self.FakeClient(note="  "), filler=20)
        assert agent.compact() is False
        assert len(agent.transcript) == 20

    def test_the_note_asks_for_what_survives(self, tmp_path):
        from pan.orchestration.agent import COMPACTION_PROMPT

        for wanted in ("mechanisms", "artifact", "measured", "ruled out", "next"):
            assert wanted in COMPACTION_PROMPT


class TestCandidateIsTheOneTheHarnessAssigned:
    """The harness knows which file the agent owns; do not guess it.

    On einstein_kissing_d12 an agent ran a training script that wrote
    `losses.txt`; the guesser took that as the candidate, froze it as the
    measured artifact, and keyed the duplicate-scoring guard on it.
    """

    def _tools(self, tmp_path, **kw):
        from pan.orchestration.agent import EvaluationBudget

        (tmp_path / "evaluate.py").write_text("print('__PAN_SCORE__=2.5')")
        (tmp_path / "candidate_A.json").write_text('{"vectors": []}')
        (tmp_path / "losses.txt").write_text("baseline_loss=3180.0\n")
        return AgentTools(workdir=tmp_path, evaluation_marker="evaluate.py",
                          evaluations=EvaluationBudget(limit=5), **kw)

    def test_the_named_candidate_wins_over_other_files(self, tmp_path):
        tools = self._tools(tmp_path, candidate_name="candidate_A.json")
        found = tools._candidate_in("python evaluate.py candidate_A.json losses.txt")
        assert found.name == "candidate_A.json"

    def test_freezing_captures_the_candidate_not_a_side_file(self, tmp_path):
        tools = self._tools(tmp_path, candidate_name="candidate_A.json")
        tools.exec_command("python evaluate.py candidate_A.json losses.txt")
        frozen = pathlib.Path(tools.scored_artifacts[2.5])
        assert frozen.suffix == ".json" and "vectors" in frozen.read_text()

    def test_a_command_not_naming_the_candidate_falls_back(self, tmp_path):
        """Some tasks score something else entirely; the guess still applies."""
        tools = self._tools(tmp_path, candidate_name="candidate_A.json")
        assert tools._candidate_in("python evaluate.py losses.txt").name == "losses.txt"

    def test_tasks_without_a_named_candidate_still_work(self, tmp_path):
        tools = self._tools(tmp_path)
        assert tools._candidate_in("python evaluate.py candidate_A.json") is not None


class TestNoveltyRejection:
    """Near-duplicates are flagged, never blocked.

    ShinkaEvolve rejects a mutation within cosine 0.95 of its archive and
    credits that for most of its sample efficiency. Measured against 53
    consecutive artifact pairs from this repo's own runs — all of them real
    admitted improvements — a 0.95 line-ratio threshold would have refused 31,
    and text-embedding-3-small cosine at 0.95 would have refused 45. Their unit
    is a fresh proposal against a large archive; ours is an incremental edit by
    a persistent agent, where near-identical text is what progress looks like.
    """

    def _tools(self, tmp_path):
        from pan.orchestration.agent import EvaluationBudget

        (tmp_path / "evaluate.py").write_text("print('__PAN_SCORE__=2.5')")
        return AgentTools(workdir=tmp_path, evaluation_marker="evaluate.py",
                          evaluations=EvaluationBudget(limit=10),
                          candidate_name="cand.py")

    def _write(self, tmp_path, body):
        (tmp_path / "cand.py").write_text(body)

    def test_a_tweaked_duplicate_still_scores(self, tmp_path):
        """The regime difference: a one-line edit is often the real gain."""
        tools = self._tools(tmp_path)
        self._write(tmp_path, "\n".join(f"x{i} = {i}" for i in range(100)))
        tools.exec_command("python evaluate.py cand.py")
        self._write(tmp_path, "\n".join(f"x{i} = {i}" for i in range(100)) + "\ny = 1")
        out = tools.exec_command("python evaluate.py cand.py")
        assert "refused" not in out
        assert tools.evaluations.used == 2

    def test_the_agent_is_told_it_was_a_near_duplicate(self, tmp_path):
        tools = self._tools(tmp_path)
        self._write(tmp_path, "\n".join(f"x{i} = {i}" for i in range(100)))
        tools.exec_command("python evaluate.py cand.py")
        self._write(tmp_path, "\n".join(f"x{i} = {i}" for i in range(100)) + "\ny = 1")
        out = tools.exec_command("python evaluate.py cand.py")
        assert "identical to one you already scored" in out
        assert "structural" in out

    def test_a_structural_change_carries_no_note(self, tmp_path):
        tools = self._tools(tmp_path)
        self._write(tmp_path, "\n".join(f"x{i} = {i}" for i in range(100)))
        tools.exec_command("python evaluate.py cand.py")
        self._write(tmp_path, "\n".join(f"def f{i}(): return {i * 7}" for i in range(80)))
        out = tools.exec_command("python evaluate.py cand.py")
        assert "identical to one you already scored" not in out

    def test_identical_bytes_are_still_refused(self, tmp_path):
        """The one case that cannot be progress."""
        tools = self._tools(tmp_path)
        self._write(tmp_path, "print(1)")
        tools.exec_command("python evaluate.py cand.py")
        out = tools.exec_command("python evaluate.py cand.py")
        assert "has not changed" in out and tools.evaluations.used == 1

    def test_binary_candidates_are_not_blocked(self, tmp_path):
        """Unreadable bytes must score, not be silently refused."""
        tools = self._tools(tmp_path)
        (tmp_path / "cand.py").write_bytes(b"\x00\x81\xfe" * 200)
        tools.exec_command("python evaluate.py cand.py")
        (tmp_path / "cand.py").write_bytes(b"\x00\x81\xfe" * 201)
        assert "refused" not in tools.exec_command("python evaluate.py cand.py")


class TestChainedEvaluations:
    """One command can hold several runs, and the harness must see all of them.

    A KernelBench agent following the median protocol wrote
    `python evaluate.py m.py; python evaluate.py m.py; python evaluate.py m.py`
    and stdout carried three scores. The harness charged one evaluation and
    recorded one measurement, so `min_runs=3` was unsatisfiable and every
    report was rejected — twice over, across four runs, before this was found.
    """

    def _tools(self, tmp_path, body="print('__PAN_SCORE__=2.5')"):
        from pan.orchestration.agent import EvaluationBudget

        (tmp_path / "evaluate.py").write_text(body)
        (tmp_path / "cand.py").write_text("v = 1")
        return AgentTools(workdir=tmp_path, evaluation_marker="evaluate.py",
                          evaluations=EvaluationBudget(limit=10),
                          candidate_name="cand.py")

    def test_every_run_is_charged_to_the_budget(self, tmp_path):
        """The budget is the unit PAN is compared on; undercounting it is fatal."""
        tools = self._tools(tmp_path)
        tools.exec_command("python evaluate.py cand.py; python evaluate.py cand.py; "
                           "python evaluate.py cand.py")
        assert tools.evaluations.used == 3

    def test_every_score_is_observed(self, tmp_path):
        tools = self._tools(tmp_path, "import random; print(f'__PAN_SCORE__={1.0 + random.random()}')")
        tools.exec_command("python evaluate.py cand.py; python evaluate.py cand.py; "
                           "python evaluate.py cand.py")
        assert len(tools.observed_scores) == 3
        assert len(set(tools.observed_scores)) == 3, "the same score was reused"

    def test_the_runs_group_under_one_artifact(self, tmp_path):
        """They are repeats of one file, which is what the median needs."""
        tools = self._tools(tmp_path, "import random; print(f'__PAN_SCORE__={1.0 + random.random()}')")
        tools.exec_command("python evaluate.py cand.py; python evaluate.py cand.py; "
                           "python evaluate.py cand.py")
        assert len({digest for digest, _ in tools.scored_history}) == 1

    def test_a_single_run_still_charges_one(self, tmp_path):
        tools = self._tools(tmp_path)
        tools.exec_command("python evaluate.py cand.py")
        assert tools.evaluations.used == 1 and len(tools.observed_scores) == 1

    def test_chaining_cannot_overrun_the_budget(self, tmp_path):
        from pan.orchestration.agent import EvaluationBudget

        tools = self._tools(tmp_path)
        tools.evaluations = EvaluationBudget(limit=2)
        tools.exec_command("python evaluate.py cand.py; python evaluate.py cand.py; "
                           "python evaluate.py cand.py")
        assert tools.evaluations.used == 2


class TestTaggedScoreParsing:
    """The evaluator tags its score; parsing never guesses which number it is.

    On autolab_sorting an agent ran the task's own verifier and the evaluator in
    one command. The verifier printed a bare `60` (the raw comparator count) and
    the evaluator printed `0.5` (the reward). Collecting bare numbers took both,
    `max` chose 60.0, and the leaderboard recorded a raw metric where a reward
    belonged — the model's number in place of the evaluator's.
    """

    def _tools(self, tmp_path, evaluator):
        from pan.orchestration.agent import EvaluationBudget

        (tmp_path / "evaluate.py").write_text(evaluator)
        (tmp_path / "verify.py").write_text("print(60)")
        (tmp_path / "cand.py").write_text("v = 1")
        return AgentTools(workdir=tmp_path, evaluation_marker="evaluate.py",
                          evaluations=EvaluationBudget(limit=9),
                          candidate_name="cand.py")

    def test_a_bare_number_from_another_tool_is_ignored(self, tmp_path):
        tools = self._tools(tmp_path, "print(0.5)\nprint('__PAN_SCORE__=0.5')")
        tools.exec_command("python verify.py; python evaluate.py cand.py")
        assert tools.observed_scores == [0.5]

    def test_every_tagged_run_is_kept(self, tmp_path):
        tools = self._tools(tmp_path, "print('__PAN_SCORE__=1.5')")
        tools.exec_command("python evaluate.py cand.py; python evaluate.py cand.py")
        assert tools.observed_scores == [1.5, 1.5]

    def test_an_untagged_number_is_not_a_score(self, tmp_path):
        """Every PAN evaluator tags its score; the bare-number fallback recorded
        an access-sequence entry (202.0) on `autolab_splay`, maximum 1.0."""
        tools = self._tools(tmp_path, "print(2.25)")
        tools.exec_command("python evaluate.py cand.py")
        assert tools.observed_scores == []

    def test_reading_the_evaluator_is_not_scoring(self, tmp_path):
        """`sed -n '1,160p' evaluate.py` was charged as an evaluation, and the
        numbers `head` printed beside it were taken for a score."""
        tools = self._tools(tmp_path, "print('__PAN_SCORE__=0.5')")
        (tmp_path / "accesses.txt").write_text("202\n17\n")
        tools.exec_command("head -2 accesses.txt; sed -n '1,5p' evaluate.py; grep -c x evaluate.py")
        assert tools.observed_scores == []
        assert tools.evaluations.used == 0

    def test_an_absolute_interpreter_path_still_scores(self, tmp_path):
        import sys
        tools = self._tools(tmp_path, "print('__PAN_SCORE__=0.5')")
        tools.exec_command(f"cd {tmp_path} && timeout 60 {sys.executable} ./evaluate.py cand.py")
        assert tools.observed_scores == [0.5]
        assert tools.evaluations.used == 1

    def test_negative_and_exponent_scores_parse(self, tmp_path):
        tools = self._tools(tmp_path, "print('__PAN_SCORE__=-3.2e-05')")
        tools.exec_command("python evaluate.py cand.py")
        assert tools.observed_scores == [-3.2e-05]


class TestPipedScoringSurvives:
    """A shell pipe must not be able to lose a measurement.

    `adrs_cloudcast`'s agent scored through
    `evaluate.py cand.py | grep -E 'Config|Summary|combined'`, which filtered
    the tag out of stdout. The bare-number fallback then matched a stale figure
    and the harness recorded the *seed's* score, rejecting a candidate that
    re-scored better than the one it admitted.
    """

    def _agent(self, tmp_path):
        (tmp_path / "evaluate.py").write_text(
            "import json, sys\n"
            "from pathlib import Path\n"
            "HERE = Path(__file__).resolve().parent\n"
            "score = 0.75\n"
            "print('noise line')\n"
            "print(score)\n"
            "print(f'__PAN_SCORE__={score}')\n"
            "import os\n"
            "with (HERE / '.pan_scores.jsonl').open('a') as h:\n"
            "    h.write(json.dumps({'score': score,\n"
            "        'candidate': os.path.basename(sys.argv[1]) if len(sys.argv)>1 else ''})\n"
            "        + chr(10))\n")
        return AgentTools(workdir=tmp_path, evaluation_marker="evaluate.py")

    def test_a_filtered_tag_is_still_recorded(self, tmp_path):
        tools = self._agent(tmp_path)
        tools.exec_command("python evaluate.py x.py | grep noise")
        assert tools.observed_scores == [0.75]

    def test_scoring_another_agents_candidate_is_still_recorded(self, tmp_path):
        """Agents evaluate each other's files during crossover and relay checks.

        Filtering the sidecar on the agent's *own* candidate dropped those, left
        no observed score, and `autolab_sorting` fell through to the model's
        claimed 60.0 — the raw comparator count — on a task whose maximum is 1.0.
        """
        tools = self._agent(tmp_path)
        tools.candidate_name = "candidate_mine.py"
        tools.exec_command("python evaluate.py candidate_theirs.py")
        assert tools.observed_scores == [0.75]

    def test_one_agent_does_not_absorb_anothers_score(self, tmp_path):
        """Agents share a workdir and therefore the sidecar.

        Reading it by offset alone made the first agent to score inherit
        everything written before it: a prism entry came back with `run_scores`
        holding the seed score, measured by a different agent.
        """
        (tmp_path / ".pan_scores.jsonl").write_text(
            json.dumps({"score": 21.89, "candidate": "candidate_other.py"}) + "\n")
        tools = self._agent(tmp_path)
        tools.candidate_name = "candidate_mine.py"
        tools.exec_command("python evaluate.py candidate_mine.py | grep noise")
        assert tools.observed_scores == [0.75], "absorbed another agent's measurement"

    def test_the_sidecar_is_not_re_read_on_the_next_command(self, tmp_path):
        """Each scoring command takes only what it produced."""
        tools = self._agent(tmp_path)
        tools.exec_command("python evaluate.py x.py | grep noise")
        tools.exec_command("python evaluate.py x.py | grep noise")
        assert tools.observed_scores == [0.75, 0.75]


class TestEveryEvaluatorTagsItsScore:
    """Whatever a PAN evaluator prints as the objective, it also tags."""

    @pytest.mark.parametrize("name", ["adaevolve_eval.py", "autolab_eval.py",
                                      "autolab_metric_eval.py", "kernelbench_eval.py"])
    def test_every_score_path_goes_through_emit_score(self, name):
        """One reporting path, so no exit can print an untagged number.

        This used to be checked by counting `__PAN_SCORE__` occurrences, which
        the evaluators satisfied by pairing each bare `print(score)` with a
        tagged twin by hand. `emit_score` now writes stdout *and* the sidecar,
        so an added exit path that forgets it loses both at once — hence the
        stronger check that no bare tag print survives.
        """
        source = (pathlib.Path(__file__).resolve().parent.parent
                  / "pan" / "experiments" / name).read_text()
        assert "def emit_score" in source, f"{name} has no emit_score"
        assert source.count('print(f"__PAN_SCORE__') == 1, (
            f"{name} prints the tag outside emit_score")
        assert source.count(".pan_scores.jsonl") == 1, (
            f"{name} writes the sidecar {source.count('.pan_scores.jsonl')} times; "
            "a duplicated write double-counts every measurement")
        assert source.count("emit_score(") >= 3, f"{name} tags too few paths"


def _length_evaluator(workdir):
    """An evaluator whose score is the candidate's length, via the tagged line."""
    (workdir / "evaluate.py").write_text(
        "import sys\nprint(f'__PAN_SCORE__={len(open(sys.argv[1]).read())}')\n")


class TestFrozenArtifactsAreNeverOverwritten:
    """`.scored/` is shared, and the frozen bytes are what an entry cites.

    Files were named by a per-agent counter — `len(scored_artifacts)` — which a
    repeated score does not advance and which every agent starts at 0, so agents
    overwrote each other's frozen programs. One `adrs_txn` run held 13 files for
    well over 13 scorings.
    """

    def test_two_agents_keep_their_own_frozen_programs(self, tmp_path):
        _length_evaluator(tmp_path)
        (tmp_path / "a.py").write_text("aaa")
        (tmp_path / "b.py").write_text("bb")
        a = AgentTools(workdir=tmp_path, evaluation_marker="evaluate.py", candidate_name="a.py")
        b = AgentTools(workdir=tmp_path, evaluation_marker="evaluate.py", candidate_name="b.py")
        a.exec_command("python evaluate.py a.py")
        b.exec_command("python evaluate.py b.py")
        assert Path(a.scored_artifacts[3.0]).read_text() == "aaa"
        assert Path(b.scored_artifacts[2.0]).read_text() == "bb"

    def test_a_repeated_score_does_not_expose_an_earlier_file(self, tmp_path):
        _length_evaluator(tmp_path)
        tools = AgentTools(workdir=tmp_path, evaluation_marker="evaluate.py",
                           candidate_name="c.py")
        for body in ("aaa", "xyz", "bbbbb"):        # 3, 3 again, then 5
            (tmp_path / "c.py").write_text(body)
            tools.exec_command("python evaluate.py c.py")
        assert Path(tools.scored_artifacts[3.0]).read_text() == "xyz"
        assert Path(tools.scored_artifacts[5.0]).read_text() == "bbbbb"


class TestHarnessRescore:
    """`top_up_measurements` re-scores unchanged bytes on purpose (min_runs > 1)."""

    def test_it_bypasses_the_unchanged_guard_and_is_not_charged(self, tmp_path):
        from pan.orchestration.agent import EvaluationBudget

        _length_evaluator(tmp_path)
        (tmp_path / "c.py").write_text("aaaa")
        budget = EvaluationBudget(limit=1)
        tools = AgentTools(workdir=tmp_path, evaluation_marker="evaluate.py",
                           candidate_name="c.py", evaluations=budget)
        tools.exec_command("python evaluate.py c.py")
        assert "refused" in tools.exec_command("python evaluate.py c.py")
        tools.exec_command("python evaluate.py c.py", harness=True)
        assert tools.observed_scores == [4.0, 4.0]
        assert budget.used == 1, "a harness re-score produces no candidate"


class TestNonArxivPaperResolves:
    """An agent assigned `openalex:W2072544773` asked alphaXiv for it, was told it
    did not exist, and worked from a different paper found by search."""

    def test_get_paper_answers_from_the_retrieved_record(self, tmp_path):
        from pan.corpus import scholar

        paper = scholar.ScholarPaper(
            paper_id="openalex:W2072544773",
            title="Transactional contention management as a non-clairvoyant scheduling problem",
            abstract="We study contention managers ...", topics=(), published="2006",
            votes=None)
        tools = AgentTools(workdir=tmp_path, _scholar_papers={paper.paper_id: paper})
        out = json.loads(tools.corpus("pan_get_paper", {"paper_id": paper.paper_id}))
        assert out["title"].startswith("Transactional contention management")

    def test_an_unselected_non_arxiv_id_is_refused_not_searched(self, tmp_path):
        out = AgentTools(workdir=tmp_path).corpus("pan_get_paper", {"paper_id": "openalex:W1"})
        assert "not in this run's retrieved set" in out


class TestPerTurnEvaluationCap:
    """Uncapped, opening turns spent 53-90% of the budget before any routing."""

    def test_a_turn_stops_at_its_limit_and_the_next_turn_resets(self, tmp_path):
        from pan.orchestration import adapters

        _length_evaluator(tmp_path)
        tools = AgentTools(workdir=tmp_path, evaluation_marker="evaluate.py",
                           candidate_name="c.py", turn_limit=2)
        for body in ("a", "bb"):
            (tmp_path / "c.py").write_text(body)
            assert not tools.exec_command("python evaluate.py c.py").startswith("refused")
        (tmp_path / "c.py").write_text("ccc")
        assert "this turn's 2 evaluations are used" in tools.exec_command("python evaluate.py c.py")
        adapters.start_turn(type("A", (), {"tools": tools})())
        assert not tools.exec_command("python evaluate.py c.py").startswith("refused")


class TestRunWideDuplicateRefused:
    """Agents copied the inlined best program and re-scored it 16 times."""

    def test_another_agents_identical_bytes_are_refused(self, tmp_path):
        _length_evaluator(tmp_path)
        (tmp_path / "a.py").write_text("same program")
        (tmp_path / "b.py").write_text("same program")
        a = AgentTools(workdir=tmp_path, evaluation_marker="evaluate.py", candidate_name="a.py")
        b = AgentTools(workdir=tmp_path, evaluation_marker="evaluate.py", candidate_name="b.py")
        a.exec_command("python evaluate.py a.py")
        assert "byte-identical to a program already scored" in b.exec_command("python evaluate.py b.py")


class TestOpeningTurnGetsMoreOfTheBudget:
    """Across every PAN version the round-1 best is 99.7-100% of the run's final
    best, and all later rounds add a median +0.04 to +0.28%."""

    def test_run_pan_gives_the_opening_turn_a_full_share(self):
        import pathlib
        source = pathlib.Path("scripts/run_pan.py").read_text()
        assert "basis = args.turn_basis or args.max_evaluations" in source
        assert "adapter.turn_limit_first = -(-basis // args.papers)" in source
        assert "adapter.turn_limit = -(-basis // (2 * args.papers))" in source

    def test_a_continuing_turn_is_given_the_smaller_allowance(self, tmp_path):
        from pan.orchestration.adapters import start_turn

        tools = AgentTools(workdir=tmp_path, turn_limit=9, turn_used=7)
        agent = type("A", (), {"tools": tools})()
        start_turn(agent, 4)
        assert tools.turn_limit == 4 and tools.turn_used == 0
        start_turn(agent)
        assert tools.turn_limit == 4, "no limit given means the allowance is unchanged"


class TestTransientApiFailuresAreRetried:
    """A Cloudflare 502 while starting an agent ended v10's `adrs_llm_sql`:
    0 of 30 evaluations, 0 entries, the lane moved on."""

    def _agent(self, responses):
        from pan.orchestration.agent import PaperAgent

        class Client:
            def __init__(self):
                self.responses = self
                self.calls = 0

            def create(self, **kw):
                self.calls += 1
                out = responses[min(self.calls - 1, len(responses) - 1)]
                if isinstance(out, Exception):
                    raise out
                return out

        agent = PaperAgent("i", AgentTools(workdir=pathlib.Path(".")), client=Client())
        return agent

    def _reply(self, text="done"):
        return type("R", (), {"output": [], "output_text": text, "usage": None})()

    def test_a_502_is_retried_and_the_turn_continues(self, monkeypatch):
        import openai
        from pan.orchestration import agent as agent_module

        monkeypatch.setattr(agent_module.time, "sleep", lambda s: None)
        error = openai.InternalServerError(
            "bad gateway", response=httpx.Response(502, request=httpx.Request("POST", "http://x")),
            body=None)
        agent = self._agent([error, self._reply("recovered")])
        assert agent.send("go") == "recovered"

    def test_a_bad_request_is_not_retried(self, monkeypatch):
        import openai
        from pan.orchestration import agent as agent_module

        monkeypatch.setattr(agent_module.time, "sleep", lambda s: None)
        error = openai.BadRequestError(
            "nope", response=httpx.Response(400, request=httpx.Request("POST", "http://x")),
            body=None)
        agent = self._agent([error, self._reply()])
        with pytest.raises(openai.BadRequestError):
            agent.send("go")


    def test_a_policy_flag_is_retried(self, monkeypatch):
        import openai
        from pan.orchestration import agent as agent_module

        monkeypatch.setattr(agent_module.time, "sleep", lambda s: None)
        error = openai.BadRequestError(
            "flagged", response=httpx.Response(400, request=httpx.Request("POST", "http://x")),
            body={"code": "invalid_prompt", "message": "flagged"})
        agent = self._agent([error, self._reply("recovered")])
        assert agent.send("go") == "recovered"

class TestForeignRunDirectoriesAreRefused:
    """Run directories are siblings, so an agent could read a previous run of the
    same task and resubmit its best artifact. On `ada_heilbronn_convex` agents did
    exactly that: 21 such commands across the full-paper replicates, 14 without
    papers, and two winning entries credit a prior run's coordinates rather than
    their paper. No baseline has a shell, so this was not a like-for-like win."""

    def _tools(self, tmp_path):
        from pan.orchestration.agent import AgentTools

        run = tmp_path / "runs" / "ada_heilbronn_convex-relay" / "20260918-123656"
        (run / "workspaces" / "2603.11107").mkdir(parents=True)
        return AgentTools(workdir=run / "workspaces" / "2603.11107")

    def test_the_run_id_comes_from_the_working_directory(self, tmp_path):
        assert self._tools(tmp_path).run_id == "20260918-123656"

    def test_another_runs_directory_is_refused(self, tmp_path):
        tools = self._tools(tmp_path)
        out = tools.exec_command(
            "cat ../../20260918-045406/artifacts/run-4.py")
        assert out.startswith("refused:") and "20260918-045406" in out

    def test_this_runs_own_paths_still_work(self, tmp_path):
        tools = self._tools(tmp_path)
        assert "refused" not in tools.exec_command("echo 20260918-123656")

    def test_a_command_with_no_run_id_still_works(self, tmp_path):
        assert "refused" not in self._tools(tmp_path).exec_command("echo hello")
