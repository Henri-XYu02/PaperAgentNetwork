"""Durable run state, so a run can be topped up with more evaluations later.

A full 100-evaluation run is expensive, and the useful question is often "would
another twenty evaluations have found anything?" Answering that by rerunning from
scratch wastes everything already paid for — including the agent contexts, which
are the expensive part: an agent that has read its paper, written a kernel and
measured it three times carries a transcript worth hundreds of thousands of
tokens, and a fresh agent has to buy all of that again.

So a run is a directory under ``runs/``, and everything needed to continue is on
disk: the leaderboard, the decision log, the evaluation counter, the routing
evidence, and every agent's full conversation. Resuming rebuilds the sessions and
keeps going.

Layout::

    runs/<task>-<arm>/<run_id>/
        state.json           evaluations used, rounds, discussed pairs, progress
        leaderboard.json     the board, exactly as the run left it
        decisions.md         appended across resumptions, never truncated
        agents/<paper>.json  one agent's transcript and token usage
        artifacts/           whatever the agents produced
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from pan.cost.resources import TokenUsage

__all__ = ["RunPaths", "save_run", "load_run", "latest_run"]

RUNS_ROOT = Path(__file__).resolve().parent.parent.parent / "runs"


class RunPaths:
    """Where one run's files live."""

    def __init__(self, task_name: str, arm: str = "relay", run_id: str | None = None,
                 root: Path | None = None):
        self.root = (root or RUNS_ROOT) / f"{task_name}-{arm}"
        self.run_id = run_id or time.strftime("%Y%m%d-%H%M%S")
        self.dir = self.root / self.run_id
        self.agents = self.dir / "agents"

    def create(self) -> "RunPaths":
        self.agents.mkdir(parents=True, exist_ok=True)
        (self.dir / "artifacts").mkdir(exist_ok=True)
        return self

    @property
    def state(self) -> Path:
        return self.dir / "state.json"

    @property
    def leaderboard(self) -> Path:
        return self.dir / "leaderboard.json"

    @property
    def decisions(self) -> Path:
        return self.dir / "decisions.md"

    def exists(self) -> bool:
        return self.state.is_file()


def latest_run(task_name: str, arm: str = "relay", root: Path | None = None) -> RunPaths | None:
    """The most recent run for a task, or None. Used by ``--resume``."""
    parent = (root or RUNS_ROOT) / f"{task_name}-{arm}"
    if not parent.is_dir():
        return None
    candidates = sorted((d for d in parent.iterdir() if (d / "state.json").is_file()),
                        key=lambda d: d.name)
    if not candidates:
        return None
    return RunPaths(task_name, arm, run_id=candidates[-1].name, root=root)


def save_run(paths: RunPaths, *, state: dict[str, Any], sessions: dict[str, Any]) -> None:
    """Write everything needed to continue. Called after every measured report,
    so a run killed by its budget is still resumable."""
    paths.create()
    payload = dict(state)
    payload["saved_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    # Written via a temp file: a run interrupted mid-save must not leave a
    # state.json that cannot be parsed, or the work becomes unresumable.
    tmp = paths.state.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str))
    tmp.replace(paths.state)

    for paper_id, agent in sessions.items():
        session = {
            "paper_id": paper_id,
            "model": agent.model,
            "instructions": agent.instructions,
            "transcript": agent.transcript,
            "compactions": getattr(agent, "compactions", 0),
            "usage": agent.usage.as_dict(),
        }
        target = paths.agents / f"{paper_id.replace('/', '_')}.json"
        target.write_text(json.dumps(session, indent=1, default=str))


def load_run(paths: RunPaths) -> tuple[dict[str, Any], dict[str, dict]]:
    """Read back the state and raw session records. Empty if nothing is saved."""
    if not paths.exists():
        return {}, {}
    state = json.loads(paths.state.read_text())
    sessions = {}
    if paths.agents.is_dir():
        for path in sorted(paths.agents.glob("*.json")):
            record = json.loads(path.read_text())
            sessions[record["paper_id"]] = record
    return state, sessions


def restore_agent(record: dict, tools: Any, client: Any | None = None):
    """Rebuild a live agent from a saved session, transcript and all."""
    from pan.orchestration.agent import PaperAgent

    agent = PaperAgent(record["instructions"], tools, model=record["model"], client=client)
    agent.transcript = record["transcript"]
    agent.compactions = record.get("compactions", 0)
    agent.usage = TokenUsage(**record["usage"])
    return agent
