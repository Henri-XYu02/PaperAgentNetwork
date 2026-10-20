# PAN architecture

How the code is organised and why.

Python owns every decision that can be made deterministically; a model is
called only at the `llm_*` boundary, and its output is checked before use.

## Module map

```
pan/
  corpus/
    alphaxiv.py        REST client: topics, search, full text, relevance, shortlist
    scholar.py         OpenAlex / Semantic Scholar fallback for non-arXiv literature
    corpus_tools.py    the five corpus tools agents call
  experiments/
    tasks.py           TaskSpec registry: 29 tasks over 6 benchmarks
    *_eval.py          scoring wrappers copied into each run as evaluate.py
    open_problems.py   open-finding tasks
  orchestration/
    pipeline.py        the controller: selection, rounds, routing, gate, discussion
    adapters.py        llm_* implementations, report collection, confirmation
    agent.py           PaperAgent tool loop and AgentTools (scoring, freezing)
    ledger.py          argument-unit ledger for open-finding runs
    utility.py         cost-calibrated ranking (after CostAda)
    checkpoint.py      run directories, save / load / resume
    validate.py        report and leaderboard audits
  cost/resources.py    TokenUsage
scripts/
  run_pan.py           entry point
  shinka_bridge.py     ShinkaEvolve baseline on PAN's harness
  codeevolve_bridge.py CodeEvolve baseline on PAN's harness
  calibrate_autolab.sh AutoLab CUDA anchor calibration
```

## Control loop

`pipeline.execute_rounds` is the system. Each iteration:

1. **Harvest** — collect a report from every pending agent, register it (gate,
   freeze, credit), relay it to the others, checkpoint.
2. **Route** — `decide_next_action` picks one action, in code.
3. **Act** — retask, discuss, spawn, swap, or stop.

Budget checks record a stop reason but harvest outstanding work before the loop
ends.

### Routing

| action | when |
|---|---|
| `retask` | an agent is still climbing on its own best |
| `discuss` | exploitation is spent (patience, streak cap), or two developed routes still diverge |
| `spawn` | pairings exhausted and the team is below its size; deploy a reserve paper |
| `swap` | as spawn, funded by retiring an agent that has produced nothing |
| `stop` | nothing above is available or affordable |

Exploitation ends on **patience** (4 reports without progress), a **streak cap**
(3 consecutive retasks of one agent) or a **noise floor** (local gain below
1e-3). Two developed routes are also crossed before either stalls, but only
above a divergence of **0.93** — a threshold on the seed-stripped scale, where
the typical pair already sits near 0.95. Ranking uses
`utility.py`, which shifts weight from global to local gain
as the budget drains. Routing state (`AgentProgress`) is checkpointed, so a
resumed run continues its ladder rather than restarting it.

### Admission

`register_report` returns *admitted* (earns an entry: beats the bar by
`max(delta_threshold, noise_ratio × |bar|)`) and *progressed* (beat the bar at
all — what patience reads). Before an admissible report is returned, the adapter
re-scores its frozen artifact once and reports the worse of the two draws.

### Diversity, discussion and crossover

Diversity signals — `divergence`, `approach_families`, `mechanism_spread` —
compare the agents' **artifact source**, not their prose. The most divergent
available pair discusses; turns are relayed verbatim by `discuss()`, which
carries the dead ends already ruled out and shows **each** agent the other's
measured source, once, on that agent's first turn. A discussion runs
`exchanges * 2 + 1` hops — odd, so the last word belongs to `first`, the agent
that then implements the hypothesis with the best program inlined. Until
2026-09-12 it ran two hops: `second` closed and `first` built a plan it had
never responded to, while `second` wrote that plan having never seen `first`'s
code. Discussion turns cannot score — an uncollected turn would spend
evaluations and lose the result.

A retask brief carries the agent's history, the other agents' source, and on a
plateau (a stalled agent, or a collapsed portfolio: spread < 0.05) the
composition instruction — add a second mechanism alongside the working one
rather than tuning it. The same instruction follows every discussion.

Relays to idle agents are **queued** and prepended to their next routed work
turn; delivering one never starts a turn of its own. For the first
`independence_rounds` rounds agents hear the bar, not each other's mechanisms.

### Spawning and retirement

Selection picks exactly `--papers` agents from the task's cached pool, then — as
a separate, optional judgement — up to three reserves (possibly none). A `swap`
retires a spent agent and brings in the reserve that best matches the current
bottleneck, so the team keeps its size; `spawn` only fills a vacancy. There is no
live refill — an unjudged corpus search once spawned an ASN.1-parser paper on a
sorting-network task. A newcomer's first turn carries `newcomer_brief`: measured
attempts with their dead ends, the best program inlined, and — after a swap —
the retired agent's handover. An agent with no result above the bar after enough turns and a
discussion is retired: it writes a handover (what it measured, what it ruled
out) that is relayed to the rest, and a `swap` funds its replacement.

## The paper agent

`agent.PaperAgent` is a tool loop over the OpenAI Responses API. Tools:
`exec_command`, `write_file`, `apply_diff` (SEARCH/REPLACE), and five corpus
tools. Non-arXiv papers resolve from the retrieved OpenAlex/S2 record.

**Context.** At 50% of the window the agent writes itself a handover note that
replaces its transcript; at 70% the largest tool outputs are elided, newest ten
protected.

**Scoring.** `AgentTools.exec_command` detects evaluator calls, charges the
shared `EvaluationBudget`, and records scores from the evaluator's sidecar or
tagged stdout. An unchanged candidate is refused. The bytes behind each score
are frozen to `.scored/<content-digest>`, so an entry cites what was measured.
Harness re-scores (`harness=True`) skip the unchanged guard and are uncharged.
A work turn may score at most `ceil(cap / (2 × agents))` candidates, so opening
turns cannot drain the budget before the router acts; bytes any agent has
already scored are refused; a report carries only the scores measured since
that agent's previous report. A task with a `max_score` stops when the bar
reaches it.

## The model boundary

| function | the model |
|---|---|
| `llm_choose_additional_topics` | widens the retrieval topic set |
| `llm_select_papers` | chooses from the retrieved candidate list |
| `llm_start_paper_agent` | opens an agent session on one paper |
| `llm_continue_agent` | gives an agent its next work turn (with queued relays) |
| `llm_wait_for_paper_agent` | turns the agent's reply into a structured report |
| `llm_queue_relay` | holds another agent's result for the next work turn |
| `llm_ask_agent` | one discussion or retirement turn; scoring refused |
| `llm_distil_entry` | writes the prose for an admitted entry |
| `llm_wait_for_open_unit` | returns an argument unit (open-finding) |
| `llm_audit_unit` | has one agent audit another's unit (T0 -> T1) |
| `llm_decompose_gaps` | proposes the open gaps (never grants a tier) |
| `llm_assemble_units` | proposes an assembly (never grants a tier) |

Scores, paper ids, titles, artifact paths and `identity_confirmed` are
harness-derived and override the model's report; credit goes to the agent's
assigned paper.

## Retrieval

Topics -> candidate pool -> relevance gates -> diverse shortlist. Relevance
combines topic overlap (normalised by the smaller set, since maths papers carry
far fewer topics) with term overlap against title and abstract. The OpenAlex/S2
fallback queries the task's headings or declared search terms. Pools and the saved
choice of papers are cached per task in `paper/pools/`.

## Tasks and evaluation

Each `TaskSpec` has a setup function that materialises a clean working directory
from the pristine benchmark, and every scoring run rebuilds from that harness in
a temp directory. AutoLab's CPU-timed tasks (bvh, sha256, levenshtein) score
against anchors rescaled to this host's measured baseline
(`HOST_BASELINE_SECONDS`); count-scored tasks are exact.

## Runs

```
runs/<task>-relay/<run-id>/
  state.json        evaluations, reports, progress, choices, usage
  leaderboard.json  entries + failures
  decisions.md      every routing decision, one header per run segment
  agents/<paper>.json   transcript and usage per agent
  artifacts/run-N.*     artifact cited by each entry
  .scored/              bytes frozen at scoring time, by digest
```

`--resume` restores transcripts, leaderboard, evaluation count, paper choices
and routing progress. `--max-evaluations` is cumulative; `--budget` is a token
cap per segment. Runs are written under `runs/`; benchmark files live under
`data/` (or `$PAN_DATA`).

## Baselines

`shinka_bridge.py` and `codeevolve_bridge.py` run ShinkaEvolve and CodeEvolve on
the same task harness, evaluator, model and evaluation cap, with a shim that
enforces the cap across islands. Each replicate has its own directory.

## Known gaps

- **Recombination is unmeasured.** The artifact-passing, composition, relay and
  resume changes landed together and no run has isolated them; composition has
  reached an agent once and was never measured.
- **Papers are initialisation.** Agents stop consulting them early; the plateau
  brief now sends them back, unmeasured.
- **No archive.** PAN keeps 1-5 entries per run where CodeEvolve keeps ~30
  parents — the likeliest cause of PAN's run-to-run variance.
- **No ablation arm.** There is no relay/no-relay or paper/no-paper switch.
- **Synchronous loop.** Agents take turns one at a time.
- **Shared GPUs.** CUDA tasks are only valid on a GPU no other job is using.
