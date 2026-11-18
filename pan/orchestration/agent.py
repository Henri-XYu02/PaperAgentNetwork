"""A paper agent as a plain LLM tool loop — PAN's replacement for `codex exec`.

**Why.** Until now every agent in PAN was a `codex exec` subprocess. That works,
but it puts the whole inner loop outside our control: we could observe what a
subagent did only by reading its rollout file afterwards, and we could change
what it did only by rewording a prompt. This module reimplements that loop over
the OpenAI API so the agent *is* PAN code.

**The loop is not invented.** It reproduces what codex subagents were measured
to do. Extracted from the rollout of the subagent that produced a working Triton
kernel, its 23 actions were::

    orient -> pan_get_paper -> pan_get_full_text x2 -> read x7 -> measure
    -> write -> build -> write x2 -> read x3 -> build -> write x3 -> read
    -> write -> shell x2

which is: confirm the paper, read it, read the task's code, measure the
baseline, then iterate write/build/measure. So the tools an agent needs are
small — run a command, write a file, and the corpus calls — and everything else
was the model deciding what to do next. That decision is what stays with the
model here; nothing else does.

Sessions are durable: :meth:`PaperAgent.send` appends to the same conversation,
so re-tasking an agent keeps its context exactly as `send_input` did.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openai import APIConnectionError, APIStatusError, OpenAI

from pan.corpus import corpus_tools, paper_text, scholar
from pan.orchestration import sandbox
from pan.cost.resources import TokenUsage

__all__ = ["AgentTools", "PaperAgent", "load_api_key", "DEFAULT_MODEL"]

# Cheap by default. Real runs pass the model explicitly; nothing should reach
# for an expensive model just because it was the default.
DEFAULT_MODEL = os.environ.get("PAN_MODEL", "gpt-5-mini")
# For a scored run, set PAN_MODEL or pass `model=` at the call site.
KEY_FILE = Path(__file__).resolve().parent.parent.parent / "api_key" / ".api-key.txt"
# The no-paper arm (`pipeline.NO_PAPERS`) also withholds retrieval: an agent
# told it has no paper would otherwise go and find one.
NO_PAPERS = bool(os.environ.get("PAN_NO_PAPERS"))

# A command that has not produced output in this long is not going to.
COMMAND_TIMEOUT = 1800
# Run directories are siblings under `runs/<task>-relay/`, so nothing stopped an
# agent reading a previous run of the same task and resubmitting its best
# artifact. It happened: on `ada_heilbronn_convex` agents reached into other runs
# 21 times across the full-paper replicates and 14 times without papers, and two
# winning entries say the 13-point coordinates came from a prior artifact rather
# than from their paper. The baselines have no shell and cannot do this, so the
# comparison was not like for like.
RUN_ID = re.compile(r"\b(\d{8}-\d{6})\b")
# Ablation: only the task's scoring command is allowed, approximating what a
# diff-based program evolver can do.
NO_SHELL = bool(os.environ.get("PAN_NO_SHELL"))
# Ablation: the shell stays, but the agent cannot run its own candidate. PAN
# wastes 9.6% of its evaluations on zero-scoring programs where the evolvers
# waste 16-27%, and it tests candidates locally 0.56 times per charged
# evaluation -- 11% of those probes surface a crash that would otherwise have
# cost an evaluation. This charges every candidate to the scorer, as an evolver
# does. Deliberately narrower than NO_SHELL: reading stays allowed, so paper
# text is not re-fetched through the API and the arm does not starve on tokens.
NO_LOCAL_RUN = bool(os.environ.get("PAN_NO_LOCAL_RUN"))
# Local probing is 79% heredoc and only 1% `python file.py`, so matching the
# bare two-token form would miss 99% of it. Match a python invocation in any
# command position instead.
LOCAL_PYTHON = re.compile(r"(?:^|[|;&\n(]\s*)\S*python")
# Tool output is fed straight back into context, so it has to be capped or one
# `cat` of a large file ends the session.
MAX_TOOL_OUTPUT = 20_000
# A command scores only if it *runs* the evaluator. Matching the marker as a
# substring charged `sed -n '1,160p' evaluate.py` as an evaluation, and on
# `autolab_splay` the bare numbers that command printed from an access-sequence
# file were recorded as a score of 202.0 on a task whose maximum is 1.0.
_EVALUATOR_RUN = r"python[0-9.]*\s+(?:\S*/)?{marker}\b"
_DIFF_RE = re.compile(
    r"<<<<<<< SEARCH\s*\n(.*?)\n?=======\s*\n(.*?)\n?>>>>>>> REPLACE",
    re.DOTALL,
)
# Codex threads peaked at 113k of a 258k window across 56 measured sessions —
# never close enough to trigger its own compaction — but codex has that fallback
# and this does not, so a long session needs somewhere to shed weight.
# Roughly how many characters make a token for this kind of content.
CHARS_PER_TOKEN = 4
# Model context windows, in tokens. Used to size the elide threshold instead of
# a hardcoded character count: the previous 400,000-char limit was ~39% of the
# real window, so eliding began while most of the context was still free.
CONTEXT_WINDOW_TOKENS = {"gpt-5": 258_400, "gpt-5-mini": 258_400, "gpt-5-nano": 258_400}
DEFAULT_CONTEXT_WINDOW_TOKENS = 258_400
# Elide only once the transcript passes this share of the window, leaving room
# for the reply.
CONTEXT_FILL_LIMIT = 0.70
# Compaction runs before eliding does. Long transcripts do not just cost tokens
# quadratically (every call resends the whole thing: 36-60k gross per call
# observed, 89-96% cached); they degrade the model's attention to what matters.
# Rewriting the session as a handover note restores both.
COMPACT_FILL_LIMIT = 0.50
# Similarity above which a candidate is *reported* as a near-duplicate of
# something already scored. It is advisory, never a refusal — see
# `_near_duplicate` for the measurement that settled that.
NOVELTY_THRESHOLD = 0.95
# A transient API failure must not end a run: a Cloudflare 502 while starting an
# agent killed v10's `adrs_llm_sql` outright (0 of 30 evaluations, 0 entries).
API_RETRIES = 4
API_RETRY_DELAY = 20
# Recent tool outputs are never elided. An agent that cannot see what its last
# commands returned is working blind: one run stripped all 111 of an agent's
# outputs, and it went on to run the evaluator 24 times without ever seeing a
# score, producing nothing while spending 4.5M tokens.
PROTECTED_RECENT_OUTPUTS = 10
ELIDED = "[earlier tool output elided to fit the context window]"
COMPACTION_PROMPT = (
    "Your context is being compacted. Write a handover note to yourself that "
    "loses nothing you still need:\n"
    "1. Your paper's mechanisms and how you are applying them here — cite pages.\n"
    "2. Your current artifact: filename, what it does, its structure.\n"
    "3. Every approach you have measured, with its score, and what each taught "
    "you. Say which scored best.\n"
    "4. What you have ruled out and why, so you do not retry it.\n"
    "5. What you were about to try next.\n"
    "Be specific and technical. This note will be your entire memory."
)


def load_api_key() -> str:
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        return key.strip()
    return KEY_FILE.read_text().strip()


# The same OpenAI models on Amazon Bedrock: set PAN_BEDROCK_KEYS to an IAM access-key
# CSV (as the AWS console exports it) and pass Bedrock model ids, e.g.
# `us.openai.gpt-5.6-luna` — a bare `openai.*` id is refused on-demand.
BEDROCK_REGION = os.environ.get("PAN_BEDROCK_REGION", "us-east-1")


def bedrock_token(key_csv: str, region: str = BEDROCK_REGION) -> str:
    """A Bedrock bearer token signed from IAM keys. It lasts 12 hours, which
    outlives a run: `run_lane.sh` caps each at 6."""
    import base64
    import csv

    import boto3
    from botocore.auth import SigV4QueryAuth
    from botocore.awsrequest import AWSRequest

    with open(key_csv, encoding="utf-8-sig") as f:
        row = next(csv.DictReader(f))
    credentials = boto3.Session(
        aws_access_key_id=row["Access key ID"].strip(),
        aws_secret_access_key=row["Secret access key"].strip()).get_credentials()
    request = AWSRequest(method="POST", url="https://bedrock.amazonaws.com/",
                         headers={"host": "bedrock.amazonaws.com"},
                         params={"Action": "CallWithBearerToken"})
    SigV4QueryAuth(credentials, "bedrock", region, expires=43200).add_auth(request)
    signed = request.url.replace("https://", "") + "&Version=1"
    return "bedrock-api-key-" + base64.b64encode(signed.encode()).decode()


def bedrock_base_url(region: str = BEDROCK_REGION) -> str:
    return f"https://bedrock-runtime.{region}.amazonaws.com/openai/v1"


def make_client() -> OpenAI:
    keys = os.environ.get("PAN_BEDROCK_KEYS")
    if keys:
        return OpenAI(api_key=bedrock_token(keys), base_url=bedrock_base_url())
    return OpenAI(api_key=load_api_key())


def _truncate(text: str) -> str:
    if len(text) <= MAX_TOOL_OUTPUT:
        return text
    half = MAX_TOOL_OUTPUT // 2
    return f"{text[:half]}\n...[{len(text) - MAX_TOOL_OUTPUT} chars elided]...\n{text[-half:]}"


@dataclass
class EvaluationBudget:
    """Counts candidate solutions evaluated — the unit that makes PAN comparable
    to evolutionary program search.

    AdaEvolve, OpenEvolve, ShinkaEvolve and CostAda all report budget as
    *iterations*, and one iteration is one ``_generate_child`` producing one
    candidate program which is then scored (retries are labelled separately but
    consume the iteration). So ``max_iterations: 100`` in their config means 100
    candidates evaluated.

    Tokens cannot be the common unit — they differ by model, by prompt style and
    by whether a system reads papers at all. Evaluations can: they are what the
    objective function saw, they are model-agnostic, and they are what those
    papers actually report. One shared counter spans every agent in a run,
    because the comparison is against the whole system, not per agent.
    """

    limit: int = 0  # 0 = uncapped
    used: int = 0

    def spend(self) -> None:
        self.used += 1

    @property
    def exhausted(self) -> bool:
        return bool(self.limit) and self.used >= self.limit

    @property
    def remaining_ratio(self) -> float:
        if not self.limit:
            return 1.0
        return max(0.0, 1.0 - self.used / self.limit)


@dataclass
class AgentTools:
    """The tools an agent may use. Deliberately few — see the module docstring."""

    workdir: Path
    env: dict[str, str] = field(default_factory=dict)
    # This run's own id, so `exec_command` can tell its directory from a sibling
    # run's. Derived from the working directory when not given.
    run_id: str = ""

    # Set to the task's scoring command (e.g. "evaluate.py") to count candidate
    # evaluations against a shared budget.
    evaluation_marker: str = ""
    evaluations: EvaluationBudget | None = None
    # Scores this agent's evaluator runs actually printed, in order. The harness
    # sees every scoring command's stdout, so a measured number never needs to
    # pass through a model to reach the leaderboard — see `observe_score`.
    observed_scores: list = field(default_factory=list)
    # The file this agent owns, when the task names one.
    candidate_name: str = ""
    # How far into the evaluator's sidecar this agent has already read.
    _sidecar_offset: int = 0
    # Digest of each candidate file at the moment it was last scored, so an
    # unchanged file is not paid for twice. Agents were observed scoring the
    # identical artifact four times in a row — each costing an evaluation and
    # returning a number they already had.
    _scored_digests: dict = field(default_factory=dict)
    # score -> path of the exact bytes that produced it.
    scored_artifacts: dict = field(default_factory=dict)
    # Line lists of everything already scored, for the novelty check.
    _scored_texts: list = field(default_factory=list)
    # (digest, score) in the order measured. A task with `min_runs > 1` scores
    # one artifact repeatedly and reports the median of *those* runs, so the
    # scores have to stay grouped by which bytes produced them.
    scored_history: list = field(default_factory=list)
    # Papers retrieved from OpenAlex/S2 in this run, so a full-text request can
    # be routed back to the source that supplied them.
    _scholar_papers: dict = field(default_factory=dict)
    # Set by the harness for turns whose output is never collected as a report
    # (discussion, retirement). A score measured there is spent and then lost:
    # one `adrs_txn` discussion reply measured 3846.15, the run's best, and the
    # board ended at 3546.10.
    refuse_scoring: str = ""
    # Candidates one work turn may score. Uncapped, the opening round spent
    # 53-90% of the budget before the router made a single decision — one
    # `adrs_llm_sql` agent scored 11 times in its first turn, another got one
    # evaluation all run. Reset by the harness at each work turn.
    turn_limit: int = 0
    turn_used: int = 0
    # The task's scores are exact (`noise_ratio == 0`), so two programs scoring
    # the same number built the same solution. On v5 `adrs_cloudcast` one score
    # came from 13 evaluations of three agents' different files (PENDING_CHANGES
    # §0d); an agent is told when its program lands on another's result.
    exact_scores: bool = False
    # The run directory, when the agent works in its own workspace inside it.
    # Frozen programs stay run-wide (`.scored`), so the byte-identical guard still
    # spans every agent.
    shared_dir: Path | None = None

    def _dry_run_of_own_candidate(self, cmd: str) -> bool:
        """Just executing the agent's own candidate, to see whether it works."""
        if not self.candidate_name:
            return False
        parts = cmd.split()
        return (len(parts) == 2
                and not set(cmd) & set("|><;&$`")
                and Path(parts[0]).name.startswith("python")
                and Path(parts[1]).name == self.candidate_name)

    def __post_init__(self) -> None:
        if not self.run_id:
            # `runs/<task>-relay/<run id>/...`, possibly with an agent workspace
            # below it; take the component that looks like a run id.
            for part in Path(self.workdir).resolve().parts:
                if RUN_ID.fullmatch(part):
                    self.run_id = part
                    break

    @property
    def _scored_root(self) -> Path:
        return (self.shared_dir or self.workdir) / ".scored"

    def exec_command(self, cmd: str, timeout: int = COMMAND_TIMEOUT, *,
                     harness: bool = False) -> str:
        """Run a shell command for the agent.

        ``harness=True`` is the harness repeating a measurement itself
        (`adapters.top_up_measurements`, for `min_runs > 1`): the unchanged-file
        guard is skipped, because re-scoring unchanged bytes is the point, and no
        evaluation is charged, because it produces no new candidate.
        """
        foreign = {m.group(1) for m in RUN_ID.finditer(cmd)} - {self.run_id}
        if foreign:
            return (f"refused: {', '.join(sorted(foreign))} belongs to another run. "
                    "Work only in this run's directory; a result you did not measure "
                    "here is not yours to report.")
        runs = (re.findall(_EVALUATOR_RUN.format(marker=re.escape(self.evaluation_marker)), cmd)
                if self.evaluation_marker else [])
        scoring = bool(runs)
        # One command can invoke the evaluator several times. Charging it as a
        # single evaluation undercounted the budget — the unit PAN is compared
        # on — by however many runs the agent chained together.
        invocations = len(runs)
        if NO_LOCAL_RUN and not runs and not harness and LOCAL_PYTHON.search(cmd):
            return ("refused: this run does not run programs locally. Score your "
                    "candidate with the scoring command and read the result; the "
                    "evaluator reports what failed. Reading, editing and searching "
                    "files all work as usual.")
        if NO_SHELL and not runs and not self._dry_run_of_own_candidate(cmd):
            return ("refused: this run allows only the scoring command "
                    f"({self.evaluation_marker or 'the evaluator'}) and running "
                    "your own candidate file directly. Write your candidate with "
                    "the file tool, run it to check it, then score it.")
        if scoring and not harness and self.refuse_scoring:
            return f"refused: {self.refuse_scoring}"
        if scoring and not harness and self.turn_limit and self.turn_used >= self.turn_limit:
            return (f"refused: this turn's {self.turn_limit} evaluations are used. "
                    "Report your best measured result now; you will be given "
                    "another turn if your approach is worth continuing.")
        if scoring and not harness:
            unchanged = self._unchanged_candidate(cmd)
            if unchanged:
                return (
                    f"refused: {unchanged} has not changed since you last scored it "
                    f"(it returned {self._scored_digests[unchanged][1]}). Re-scoring "
                    "an unchanged file costs an evaluation and returns the number "
                    "you already have. Change the artifact first."
                )
            # After the per-file check, which can quote the agent's own score.
            seen = self._scored_by_anyone(cmd)
            if seen:
                return (f"refused: {seen} is byte-identical to a program already "
                        "scored in this run (by you or another agent), so it would "
                        "return the same number. Change the program first.")

        if scoring and not harness and self.evaluations is not None:
            if self.evaluations.exhausted:
                return (
                    f"refused: the evaluation budget is spent "
                    f"({self.evaluations.used}/{self.evaluations.limit} candidates "
                    "scored). Report your best measured result now."
                )
            for _ in range(max(1, invocations)):
                if self.evaluations.exhausted:
                    break
                self.evaluations.spend()
        if scoring and not harness:
            self.turn_used += max(1, invocations)
        prior = (self._sidecar_records()
                 if scoring and self.exact_scores and not harness else [])
        env = sandbox.clean_env(self.env)
        server = (sandbox.ScoringServer(self.workdir, Path(self.evaluation_marker).name,
                                        max(1, invocations) if scoring else 0, timeout, env)
                  if self.evaluation_marker else None)
        try:
            completed = subprocess.run(
                sandbox.wrap(cmd, self.workdir, server), capture_output=True, text=True,
                timeout=timeout, env=env,
            )
        finally:
            if server is not None:
                server.close()
        similarity = self._near_duplicate(cmd) if scoring else None
        identical = None
        if scoring:
            before = len(self.observed_scores)
            self.observe_score(completed.stdout, invocations, cmd)
            for score in self.observed_scores[before:]:
                self._remember_scored(cmd, score)
            identical = self._identical_elsewhere(prior, self.observed_scores[before:])
        parts = [f"exit={completed.returncode}"]
        if similarity is not None:
            parts.append(
                f"note: that candidate was {similarity:.0%} identical to one you "
                "already scored. Small edits do sometimes pay here, but if this "
                "score is not better, change something structural rather than "
                "tuning again.")
        if identical is not None:
            parts.append(
                f"note: this program scores exactly {identical[0]}, which another "
                f"program in this run (`{identical[1]}`) already produced. On this "
                "task an identical score means the same solution — change the "
                "approach itself, not the code around it.")
        if completed.stdout:
            parts.append(f"stdout:\n{completed.stdout}")
        if completed.stderr:
            parts.append(f"stderr:\n{completed.stderr}")
        return _truncate("\n".join(parts))

    def apply_diff(self, path: str, diff: str) -> str:
        """Apply SEARCH/REPLACE blocks to a file, as AlphaEvolve/OpenEvolve do.

        A whole-file rewrite discards the parts that were already working — we
        watched an agent reach 2.4776 and come back worse after rewriting. Making
        the edit targeted is the mechanism those systems use to stop exactly
        that, and it is much cheaper in output tokens on a long file.

        Format (blocks may repeat)::

            <<<<<<< SEARCH
            text to find, matched exactly
            =======
            replacement text
            >>>>>>> REPLACE

        A block whose SEARCH text is absent or ambiguous is reported rather than
        guessed at: a near-miss silently applied to the wrong place is worse than
        a failed edit the agent can see and correct.
        """
        target = (self.workdir / path).resolve()
        if not str(target).startswith(str(self.workdir.resolve())):
            return f"refused: {path} is outside the working directory"
        if self._is_grader(target):
            return f"refused: {path} belongs to the grader"
        if not target.is_file():
            return f"refused: {path} does not exist; use write_file to create it"

        blocks = _DIFF_RE.findall(diff)
        if not blocks:
            return ("no SEARCH/REPLACE block found. Use:\n"
                    "<<<<<<< SEARCH\n...\n=======\n...\n>>>>>>> REPLACE")

        original = target.read_text()
        updated = original
        applied, problems = 0, []
        for index, (search, replace) in enumerate(blocks, 1):
            occurrences = updated.count(search)
            if occurrences == 0:
                problems.append(f"block {index}: SEARCH text not found")
            elif occurrences > 1:
                problems.append(
                    f"block {index}: SEARCH text appears {occurrences} times; "
                    "include more surrounding context to make it unique")
            else:
                updated = updated.replace(search, replace, 1)
                applied += 1

        if problems:
            # All or nothing: a partly-applied diff leaves the file in a state
            # neither the agent nor the evaluator can reason about.
            return "no changes applied.\n" + "\n".join(problems)

        target.write_text(updated)
        delta = len(updated) - len(original)
        return (f"applied {applied} block(s) to {target.relative_to(self.workdir.resolve())} "
                f"({delta:+d} chars)")

    def _candidate_in(self, cmd: str) -> Path | None:
        """The candidate file a scoring command names, if it exists.

        The harness knows which file belongs to this agent, so prefer that over
        reading the command line: a run scoring a training script picked up a
        `losses.txt` the script had just written, froze *it* as the measured
        artifact, and keyed the duplicate-scoring guard on it.

        Guessing remains the fallback for tasks that name no candidate. Only
        files inside the workdir count — an earlier version resolved every token
        against the workdir, so the absolute interpreter path in
        `/home/.../python evaluate.py cand.py` matched the python binary, a file
        that never changes, and refused every scoring after the first.
        """
        if self.candidate_name:
            named = self.workdir / self.candidate_name
            if named.is_file() and self.candidate_name in cmd:
                return named
        found = None
        marker = Path(self.evaluation_marker).name if self.evaluation_marker else ""
        for token in cmd.replace("'", " ").replace('"', " ").split():
            token = token.strip()
            if not token or token.startswith("-") or Path(token).is_absolute():
                continue
            path = self.workdir / token
            if not path.is_file() or path.name == marker:
                continue
            try:
                path.resolve().relative_to(self.workdir.resolve())
            except ValueError:
                continue
            found = path
        return found

    def _scored_by_anyone(self, cmd: str) -> str | None:
        """Name of the candidate if these exact bytes are already frozen.

        Frozen files are named by content digest, so any agent's scoring of the
        same program is visible here. On `ada_heilbronn_tri` agents copied the
        inlined best program and re-scored it 16 times.
        """
        target = self._candidate_in(cmd)
        if target is None:
            return None
        digest = hashlib.md5(target.read_bytes()).hexdigest()
        return target.name if (self._scored_root / f"{digest}{target.suffix}").exists() else None

    def _unchanged_candidate(self, cmd: str) -> str | None:
        """Name of the candidate this command would re-score unchanged."""
        target = self._candidate_in(cmd)
        if target is None:
            return None
        digest = hashlib.md5(target.read_bytes()).hexdigest()
        previous = self._scored_digests.get(target.name)
        return target.name if previous and previous[0] == digest else None

    def _sidecar_records(self) -> list[dict]:
        """Every score the evaluator has written in this run, by any agent."""
        paths = ([self.workdir / ".pan_scores.jsonl"] if self.shared_dir is None
                 else sorted(self.shared_dir.glob("workspaces/*/.pan_scores.jsonl")))
        records = []
        for path in paths:
            if not path.is_file():
                continue
            for line in path.read_text().splitlines():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return records

    def _identical_elsewhere(self, prior: list[dict], scores: list[float]) -> tuple[float, str] | None:
        """A new score that another candidate in this run already produced, and which."""
        for score in scores:
            for record in prior:
                other = record.get("candidate") or ""
                value = record.get("score")
                if other and other != self.candidate_name and value is not None \
                        and abs(float(value) - score) < 1e-12:
                    return score, other
        return None

    def _near_duplicate(self, cmd: str) -> float | None:
        """Similarity to the closest already-scored version, when it is high.

        ShinkaEvolve *rejects* a mutation within cosine 0.95 of anything in its
        archive, and credits that for most of its sample efficiency. It does not
        transfer, and the measurement is worth keeping: over 53 consecutive
        artifact pairs from this repo's own runs — every one of which was a real
        admitted improvement — a 0.95 line-ratio threshold would have refused
        **31 of 53**, and `text-embedding-3-small` cosine at 0.95 would have
        refused **45 of 53**. Genuine gains here look like 0.6272 -> 0.6398 at
        ratio 0.994, or 2.3107 -> 2.3362 at cosine 0.980.

        The reason is a regime difference: ShinkaEvolve's unit is a fresh
        proposal sampled against a large archive, while PAN's is an incremental
        edit by one persistent agent, where near-identical text is what
        *progress* looks like. Embeddings are also strictly worse for this than
        the line ratio — over the same pairs they span 0.743-1.000 where difflib
        spans 0.047-0.998, so they saturate exactly where the decision lies.

        So this is advisory: the agent is told and nothing is blocked. Routing
        does not read it. The one refusal that stays is for
        bytes that have not changed at all, which cannot be progress.
        """
        target = self._candidate_in(cmd)
        if target is None or not self._scored_texts:
            return None
        try:
            text = target.read_text().splitlines()
        except (UnicodeDecodeError, OSError):
            return None                      # binary or unreadable: let it score
        closest = max(
            (difflib.SequenceMatcher(None, old, text).ratio()
             for old in self._scored_texts), default=0.0)
        return closest if closest >= NOVELTY_THRESHOLD else None

    def _remember_scored(self, cmd: str, score: float | None) -> None:
        target = self._candidate_in(cmd)
        if target is None:
            return
        digest = hashlib.md5(target.read_bytes()).hexdigest()
        self._scored_digests[target.name] = (digest, score)
        if score is None:
            return
        self.scored_history.append((digest, score))
        # Freeze the bytes that produced this number. Snapshotting at admission
        # instead let an agent edit its file between scoring and reporting: an
        # ada_signal entry claimed 0.6625215433529114 while its frozen artifact
        # re-scored deterministically to 0.6625197501246552.
        #
        # Named by content, never by a counter. `.scored/` is shared by every
        # agent, and a per-agent `len(scored_artifacts)` index — which a repeated
        # score does not even advance — let agents overwrite each other's frozen
        # programs: one `adrs_txn` run held 13 files for well over 13 scorings.
        frozen = self._scored_root
        frozen.mkdir(exist_ok=True)
        path = frozen / f"{digest}{target.suffix}"
        if not path.exists():
            path.write_bytes(target.read_bytes())
        self.scored_artifacts[score] = str(path)
        try:
            self._scored_texts.append(target.read_text().splitlines())
        except (UnicodeDecodeError, OSError):
            pass

    def _drain_sidecar(self, cmd: str = "") -> list[float]:
        """Scores the evaluator appended for *this agent's* candidate.

        Agents share one working directory and therefore one sidecar. Reading it
        by offset alone made the first agent to score absorb everything written
        before it: a prism entry came back with `run_scores` containing the
        seed's 21.8916, measured by a different agent. So each record carries the
        candidate it scored, and an agent takes only its own — the offset still
        advances, because each agent holds its own.
        """
        path = self.workdir / ".pan_scores.jsonl"
        if not path.is_file():
            return []
        scores: list[float] = []
        with path.open() as handle:
            handle.seek(self._sidecar_offset)
            for line in handle:
                try:
                    record = json.loads(line)
                    score = float(record["score"])
                except (ValueError, KeyError):
                    continue
                # Match the file the *command* scored, not this agent's own
                # candidate: agents legitimately evaluate each other's files
                # (crossover, checking a relayed result). Filtering on
                # `candidate_name` dropped those, left no observed score, and
                # `autolab_sorting` fell through to the model's claim of 60.0 —
                # the raw comparator count — on a task whose maximum is 1.0.
                owner = record.get("candidate", "")
                if owner and cmd and owner not in cmd:
                    continue
                scores.append(score)
            self._sidecar_offset = handle.tell()
        return scores

    def observe_score(self, stdout: str, invocations: int = 1, cmd: str = "") -> None:
        """Record the numbers a scoring command printed.

        Our evaluators print the objective as a bare line on stdout. Reading it
        here means the leaderboard's numbers come from the evaluator, not from a
        model asked to transcribe them — a step that was observed inventing
        `measured_score=0.8876, run_scores=[2.1]` from a report whose evaluator
        output, and whose own prose, both said 2.3634049453.

        One command can hold several runs. A KernelBench agent following the
        median protocol wrote

            python evaluate.py model_new.py; python evaluate.py model_new.py; \
            python evaluate.py model_new.py

        and stdout carried three scores. Taking only the last recorded one
        measurement, so `min_runs=3` was never satisfiable and every report was
        rejected — the agent was obeying a protocol the harness could not see.
        """
        text = stdout or ""
        # The sidecar first: it is the only record a shell pipe cannot reach.
        # An agent that scored through `evaluate.py cand.py | grep -E 'Summary'`
        # filtered the tag out of stdout, the bare-number fallback below then
        # matched a stale figure, and a real improvement was recorded as the
        # seed's score and rejected.
        written = self._drain_sidecar(cmd)
        if written:
            self.observed_scores.extend(written)
            return

        # PAN's evaluators tag their score, so parsing never has to guess which
        # number is the objective. Untagged bare numbers are the fallback for
        # evaluators we do not control — and are why an autolab_sorting entry
        # recorded 60.0 (the raw comparator count, printed by the task's own
        # verifier in the same chained command) instead of the 0.5 reward.
        # Every PAN evaluator tags its score, so nothing untagged is one. The
        # bare-number fallback this replaced recorded a comparator count (60.0)
        # on `autolab_sorting` and an access-sequence entry (202.0) on
        # `autolab_splay`, each on a task whose maximum is 1.0.
        tagged = re.findall(r"__PAN_SCORE__=([-\d.eE+]+)", text)
        self.observed_scores.extend(float(value) for value in tagged)

    def _is_grader(self, target: Path) -> bool:
        # These tools run outside the sandbox, so they would otherwise let an
        # agent overwrite the evaluator the harness runs, or probe its text
        # through SEARCH matches.
        names = set(sandbox.GRADER_FILES) | {Path(self.evaluation_marker).name}
        return target.parent == self.workdir.resolve() and target.name in names

    def write_file(self, path: str, content: str) -> str:
        target = (self.workdir / path).resolve()
        # Confining writes to the workdir is not paranoia: an agent asked to
        # optimise `solve.cu` has no business editing the harness that scores it.
        if not str(target).startswith(str(self.workdir.resolve())):
            return f"refused: {path} is outside the working directory"
        if self._is_grader(target):
            return f"refused: {path} belongs to the grader"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
        return f"wrote {target.relative_to(self.workdir.resolve())} ({len(content)} chars)"

    def corpus(self, name: str, arguments: dict) -> str:
        # A non-arXiv paper has no alphaXiv record. Route it to the source it
        # came from, and hand back the access tier with the text so the agent
        # can say whether it read the paper or only its abstract.
        #
        # `pan_get_paper` too, not only full text: an `adrs_txn` agent assigned
        # `openalex:W2072544773` asked alphaXiv for it, was told it did not
        # exist, concluded its paper was unresolvable, and worked from a
        # different paper found by search.
        paper_id = str(arguments.get("paper_id", ""))
        if name == "pan_get_full_text":
            try:
                return paper_text.read(paper_id, str(arguments.get("pages", "")),
                                       self._scholar_papers)
            except LookupError as exc:
                return str(exc)
        if name == "pan_get_paper" and scholar.is_scholar_id(paper_id):
            found = self._scholar_papers.get(paper_id)
            if found is None:
                return (f"{paper_id}: not in this run's retrieved set; it can only "
                        "be read if it was selected for you.")
            return _truncate(json.dumps({
                "paper_id": found.paper_id, "title": found.title,
                "abstract": found.abstract, "venue": found.venue,
                "published": found.published, "doi": found.doi,
                "arxiv_id": found.arxiv_id}, ensure_ascii=False))

        func, _ = corpus_tools.TOOLS[name]
        return _truncate(json.dumps(func(**arguments), ensure_ascii=False))

    def schema(self) -> list[dict]:
        """Tool definitions in Responses-API shape (flat, not nested under
        ``function``). Reasoning models refuse function tools on chat
        completions unless reasoning is disabled, and disabling reasoning in a
        coding agent defeats the point."""
        tools = [
            {"type": "function", "name": "exec_command",
             "description": "Run a shell command in the working directory and return its output.",
             "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}},
                            "required": ["cmd"], "additionalProperties": False}},
            {"type": "function", "name": "apply_diff",
             "description": (
                 "Make a TARGETED edit to an existing file using SEARCH/REPLACE "
                 "blocks. Prefer this over write_file when improving something "
                 "that already works: a rewrite discards the parts that were "
                 "working. Format: <<<<<<< SEARCH / original text / ======= / "
                 "replacement / >>>>>>> REPLACE. SEARCH must match exactly and "
                 "uniquely."),
             "parameters": {"type": "object",
                            "properties": {"path": {"type": "string"},
                                           "diff": {"type": "string"}},
                            "required": ["path", "diff"], "additionalProperties": False}},
            {"type": "function", "name": "write_file",
             "description": "Create a file, or replace one wholesale. For improving an existing solution prefer apply_diff.",
             "parameters": {"type": "object",
                            "properties": {"path": {"type": "string"},
                                           "content": {"type": "string"}},
                            "required": ["path", "content"], "additionalProperties": False}},
        ]
        for name, (_, spec) in ({} if NO_PAPERS else corpus_tools.TOOLS).items():
            tools.append({"type": "function", "name": name,
                          "description": spec["description"],
                          "parameters": spec["inputSchema"]})
        return tools

    def call(self, name: str, arguments: dict) -> str:
        if name == "exec_command":
            return self.exec_command(**arguments)
        if name == "write_file":
            return self.write_file(**arguments)
        if name == "apply_diff":
            return self.apply_diff(**arguments)
        if name in corpus_tools.TOOLS and not NO_PAPERS:
            return self.corpus(name, arguments)
        return f"unknown tool: {name}"


class PaperAgent:
    """One durable agent session: a conversation plus the tool loop that drives it."""

    def __init__(self, system_prompt: str, tools: AgentTools, *,
                 model: str = DEFAULT_MODEL, client: Any | None = None,
                 max_steps: int = 60):
        self.model = model
        self.tools = tools
        self.max_steps = max_steps
        self.usage = TokenUsage()
        self.instructions = system_prompt
        # Responses-API conversation state: input items accumulate across turns,
        # which is what makes a re-tasked agent keep its context.
        self.transcript: list[dict] = []
        self.compactions = 0
        self._client = client or make_client()

    @property
    def _window_chars(self) -> int:
        return CONTEXT_WINDOW_TOKENS.get(
            self.model, DEFAULT_CONTEXT_WINDOW_TOKENS) * CHARS_PER_TOKEN

    @property
    def context_budget_chars(self) -> int:
        """Where eliding starts, derived from the model's actual window."""
        return int(self._window_chars * CONTEXT_FILL_LIMIT)

    @property
    def compact_budget_chars(self) -> int:
        """Where compaction starts — earlier than eliding."""
        return int(self._window_chars * COMPACT_FILL_LIMIT)

    def compact(self) -> bool:
        """Rewrite the session as a handover note and start again from it.

        Eliding keeps a session *runnable*; it does not keep it *sharp*. What
        survives from turn 5 to turn 400 is small — the paper's mechanisms, the
        artifact, what has been tried and measured — while the transcript
        carrying it is resent on every call. Compaction asks the agent to write
        that down, then makes the note the whole context.

        Returns True if the session was compacted.
        """
        if len(json.dumps(self.transcript)) <= self.compact_budget_chars:
            return False

        response = self._client.responses.create(
            model=self.model, instructions=self.instructions,
            input=self.transcript + [{"role": "user", "content": COMPACTION_PROMPT}])
        self._charge(response)
        note = response.output_text or ""
        if not note.strip():
            return False        # keep the working context over an empty note
        self.transcript = [{"role": "user", "content":
                            "Handover note from your own earlier work on this "
                            "task. This is your context now.\n\n" + note}]
        self.compactions += 1
        return True

    def _fit_context(self) -> int:
        """Shed the largest old tool outputs when the transcript grows too large.

        Tool *outputs* are blanked rather than removed: a ``function_call`` and
        its ``function_call_output`` must stay paired or the next request is
        rejected. Three rules, each earned by a failure:

        * **Start late.** The threshold follows the model's real window
          (:data:`CONTEXT_FILL_LIMIT`), not a fixed character count that fired at
          39% of capacity.
        * **Protect the recent.** The last
          :data:`PROTECTED_RECENT_OUTPUTS` outputs are never touched. Blanking
          everything left one agent unable to see any command's result; it ran
          the evaluator 24 times without seeing a score.
        * **Biggest first, not oldest first.** One ``cat`` of a large file costs
          more than twenty small results, and the oldest outputs are often the
          paper-reading the agent still needs.
        """
        budget = self.context_budget_chars
        if len(json.dumps(self.transcript)) <= budget:
            return 0

        outputs = [i for i in self.transcript
                   if i.get("type") == "function_call_output" and i["output"] != ELIDED]
        protected = set(id(i) for i in outputs[-PROTECTED_RECENT_OUTPUTS:])
        candidates = sorted(
            (i for i in outputs if id(i) not in protected),
            key=lambda i: len(str(i["output"])),
            reverse=True,
        )

        elided = 0
        for item in candidates:
            if len(json.dumps(self.transcript)) <= budget:
                break
            item["output"] = ELIDED
            elided += 1
        return elided

    def send(self, message: str) -> str:
        """Deliver a message and run the loop until the agent answers in prose.

        This is what `send_input` did: the conversation is kept, so a re-tasked
        agent still has its paper, its code and everything it already tried.
        """
        # Compact between tasks, never mid-loop: a function_call and its output
        # must stay paired, and the note is written with a finished turn in view.
        self.compact()
        self.transcript.append({"role": "user", "content": message})
        for _ in range(self.max_steps):
            self._fit_context()
            response = self._call(
                model=self.model, instructions=self.instructions,
                input=self.transcript, tools=self.tools.schema(),
            )
            self._charge(response)
            self.transcript.extend(
                item.model_dump(exclude_none=True) for item in response.output
            )

            calls = [item for item in response.output if item.type == "function_call"]
            if not calls:
                return response.output_text or ""

            for call in calls:
                try:
                    arguments = json.loads(call.arguments or "{}")
                    result = self.tools.call(call.name, arguments)
                except Exception as exc:
                    # Hand the failure back rather than raising: a malformed tool
                    # call is something the agent can see and correct, and losing
                    # the whole session to one bad argument wastes the context.
                    result = f"tool error: {type(exc).__name__}: {exc}"
                self.transcript.append({
                    "type": "function_call_output", "call_id": call.call_id,
                    "output": result,
                })
        return "[stopped: reached the step limit without a final answer]"

    def _call(self, **params: Any) -> Any:
        """One API call, retrying the failures that are the provider's, not ours.

        Rate limits and 5xx are transient and documented as retryable; a 502 at
        agent start ended a whole task. Anything else (a bad request, an auth
        failure) is ours and is raised at once — except Bedrock's `invalid_prompt`,
        a usage-policy flag on an ordinary turn that ended a no-persist
        `ada_signal` run at 8 of 30 evaluations.
        """
        for attempt in range(API_RETRIES):
            try:
                return self._client.responses.create(**params)
            except (APIConnectionError, APIStatusError) as exc:
                status = getattr(exc, "status_code", None)
                flagged = getattr(exc, "code", None) == "invalid_prompt"
                retryable = isinstance(exc, APIConnectionError) or status == 429 or flagged or (
                    status is not None and status >= 500)
                if not retryable or attempt + 1 == API_RETRIES:
                    raise
                time.sleep(API_RETRY_DELAY * (attempt + 1))
        raise RuntimeError("unreachable")

    def _charge(self, response: Any) -> None:
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        cached = getattr(getattr(usage, "input_tokens_details", None), "cached_tokens", 0) or 0
        reasoning = getattr(
            getattr(usage, "output_tokens_details", None), "reasoning_tokens", 0) or 0
        self.usage = self.usage + TokenUsage(
            llm_tokens_in=usage.input_tokens or 0,
            llm_tokens_cached_in=cached,
            llm_tokens_out=usage.output_tokens or 0,
            llm_tokens_reasoning_out=reasoning,
        )
