# PaperAgentNetwork (PAN)

PAN is a multi-agent system for program-optimisation tasks. Each agent owns one research paper: it
reads the paper, builds a candidate program from that paper's method, and reports a score measured by the
task's own evaluator. An agent reads its paper through an index of the methods it describes, with page
numbers, and opens the pages it needs. A deterministic controller decides what happens next: keep an agent
going, bring in a paper held in reserve, or retire one. The budget is counted in scored candidate programs,
the same unit program-evolution baselines such as ShinkaEvolve, OpenEvolve and AdaEvolve use.

- [ARCHITECTURE.md](ARCHITECTURE.md): how the controller, agents and evaluators fit together.
- [TASKS.md](TASKS.md): every task and where it comes from.

Contents: [1. Setup](#1-setup) · [2. Quickstart](#2-quickstart) · [3. Running tasks](#3-running-tasks) ·
[4. Reproducing the paper](#4-reproducing-the-paper) · [5. Papers](#5-papers) ·
[6. Adding a task](#6-adding-a-task) · [7. Baselines](#7-baselines) · [8. Reference](#8-reference)

---

## 1. Setup

### Requirements

- Linux with `gcc`, `g++` and `make` (AutoLab tasks compile C/C++ candidates).
- [bubblewrap](https://github.com/containers/bubblewrap) (`bwrap`), which runs the agents' shell
  commands: `sudo apt install bubblewrap` on Debian/Ubuntu. It needs unprivileged user namespaces, which
  most distributions enable by default.
- Python 3.11.
- An OpenAI API key with access to the models you run. The paper's runs use `gpt-5.6-luna` for the agents
  and `gpt-5-mini` for small judgement calls.
- Network access to `api.openai.com`, `api.alphaxiv.org`, `api.openalex.org` and
  `api.semanticscholar.org`, which paper retrieval uses.
- A CUDA GPU only for GPU-timed tasks (KernelBench, and AutoLab's CUDA tasks). None of the paper's
  tasks needs one.
- Disk: about 6 GB for the Python environment (mostly PyTorch), 0.5 GB for benchmark files and paper
  caches, and a few GB per batch of runs.

### Python environment

```bash
git clone https://github.com/Henri-XYu02/PaperAgentNetwork.git PaperAgentNetwork && cd PaperAgentNetwork
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Without a system Python 3.11, use conda instead:
`conda create -y -p .venv python=3.11 pip && .venv/bin/pip install -r requirements.txt`.
The versions are pinned to the ones the paper's runs used. Run everything from the repository root with
that interpreter; nothing needs
installing as a package. The interpreter PAN runs under is the one agents and evaluators are told to score
with, so there is no path to configure.

### API keys

Either export the key, or put it in `api_key/`, which git ignores:

| source | used for | required |
|---|---|---|
| `OPENAI_API_KEY`, or `api_key/.api-key.txt` | OpenAI. The environment variable takes precedence. | yes |
| `api_key/.semantic-scholar-key.txt` | Semantic Scholar search; without it requests are rate-limited harder. | no |

```bash
mkdir -p api_key && printf '%s' "sk-..." > api_key/.api-key.txt
```

### Contact address

```bash
export PAN_MAILTO=you@example.org        # add to your shell profile
```

OpenAlex gives faster service to requests that carry a contact address, and Unpaywall, one of the sources
of open-access PDFs, answers only those. Without it, fewer papers can be read in full.

### Where files go

Everything PAN writes is git-ignored:

| location | contents |
|---|---|
| `data/` (or `$PAN_DATA`) | benchmark files and scratch space |
| `paper/` | what runs learn about papers: each task's pool and chosen papers, paper text, method indexes, PDFs. Created by the first run. |
| `runs/` | one directory per run: decisions, leaderboard, agent transcripts, artifacts |
| `logs/` | stdout of runs and lanes |

`data/`, `runs/` and `logs/` can grow large. To keep them on a bigger volume, symlink them in before
running anything (the test suite creates `data/scratch`, and a directory already there stops the
symlink):

```bash
mkdir -p /big/volume/pan_data /big/volume/pan_runs /big/volume/pan_logs
ln -s /big/volume/pan_data data && ln -s /big/volume/pan_runs runs && ln -s /big/volume/pan_logs logs
```

Setting `PAN_DATA=/some/path` instead of the `data` symlink also works. `data/scratch` becomes `TMPDIR`
during a run (compilers and caches write there), unless `PAN_SCRATCH` points elsewhere.

### Benchmark files

A task is available only when its benchmark files are present under `data/benchmarks/`:

```
data/benchmarks/
  adaevolve_bench/<folder>/   evaluator.py, initial_program.py         (ada_* tasks)
  adrs_bench/<folder>/        evaluator/, initial_program.py, config   (adrs_* tasks)
  autolab_calib/<folder>/     task harness, instruction.md, task.toml  (autolab_* tasks)
  cifar10/                    data for autolab_resnet_bit_flip
  scicode/ewald/              problem, tests and targets               (scicode_ewald)
  travelplanner/              queries, constraint checker, database     (travelplanner)
  mlebench/<competition>/     public data, held-out answers, grader     (mlebench_* tasks)
```

These are prepared copies, not plain upstream checkouts: AutoLab harnesses have their container paths
patched and their reference solutions removed, and the SkyDiscover benchmarks are pinned to the version
the paper used. Download `pan_benchmarks.tar.gz` from this repository's release page, unpack it from the
repository root, and fetch the data the archive cannot carry:

```bash
mkdir -p data
tar -xzf pan_benchmarks.tar.gz -C data benchmarks     # benchmark files, with their licences
tar -xzf pan_benchmarks.tar.gz paper                  # each task's chosen papers and method indexes
scripts/fetch_benchmark_data.sh                       # ADRS datasets and CIFAR-10, about 500 MB
.venv/bin/python scripts/prepare_tasks.py             # SciCode, TravelPlanner, MLE-Bench, about 1.5 GB
```

The second step makes runs use the paper's choice of papers, without paying to choose and index them
again. The third downloads the ADRS datasets from Hugging Face and CIFAR-10 from its official source,
which have no licence that allows redistributing them, and checks each ADRS file against the copy the
paper's runs used. The benchmark files come from [SkyDiscover](https://github.com/skydiscover-ai/skydiscover)
and [AutoLab](https://github.com/autolabhq/autolab), both Apache-2.0; [licenses/BENCHMARKS.md](licenses/BENCHMARKS.md)
lists every source, licence and change. [KernelBench](https://github.com/ScalingIntelligence/KernelBench)
tasks need it cloned into `third_party/KernelBench`. For AutoLab's CUDA tasks,
`scripts/calibrate_autolab.sh` measures this machine's baseline against AutoLab's published anchors.

`scripts/prepare_tasks.py` builds the SciCode, TravelPlanner and MLE-Bench tasks from their official
sources at pinned versions, using each benchmark's own grading code. MLE-Bench's data comes from Kaggle under each competition's
rules, so it downloads with your own account: save an API token from kaggle.com (Settings, API) as
`~/.kaggle/access_token`, and accept the rules of `random-acts-of-pizza`,
`spooky-author-identification`, `nomad2018-predict-transparent-conductors` and
`denoising-dirty-documents` at `https://www.kaggle.com/c/<competition>/rules`. A task whose data is
missing is simply not registered.

**Papers you have to supply.** Paper text is fetched again the first time an agent reads a paper, but five
chosen papers have no open-access copy and were added as PDFs by hand (one each for `adrs_cloudcast` and
`adrs_txn`, three for `autolab_adaptive_compression`). Without them those agents are replaced by reserve
papers. Run

```bash
.venv/bin/python scripts/select_papers.py --all
```

It lists each chosen paper that cannot be read in full, with the file name its PDF needs under
`paper/pdf/`. Obtain those PDFs through your library, save them under those names, and run it again until
it prints `All chosen papers can be read in full.`

**One task needs a second interpreter.** `adrs_llm_sql`'s seed program fails on pandas 3, so it scores
with an environment pinned to `pandas<3` and `networkx<3.4`:

```bash
python3.11 -m venv data/envs/adrs && data/envs/adrs/bin/pip install "pandas<3" "networkx<3.4" numpy
```

That is the default location; `PAN_ADRS_PYTHON` can point elsewhere. Without it the task scores with the
main interpreter, and its seed fails.

### Check the setup

```bash
.venv/bin/python -m pytest -q -m "not gpu and not enroot and not network"   # about 75 s, no API calls
.venv/bin/python -c "from pan.experiments.tasks import TASKS; print(sorted(TASKS))"
```

The second command lists the tasks whose benchmark files were found; a task missing from the list has
missing files. The tests need the benchmark files: without them about 150 fail with `unknown task`.

---

## 2. Quickstart

A short run on a task that needs no GPU and no extra interpreter:

```bash
PAN_SHARED_WORKSPACE=1 .venv/bin/python scripts/run_pan.py --task ada_circle_square \
    --max-evaluations 5 --budget 3000000 --papers 1 \
    --model gpt-5.6-luna --judgement-model gpt-5-mini
```

It takes a few minutes and under half a million input tokens. The last lines print the best scores; the full record is in
`runs/ada_circle_square-relay/<timestamp>/decisions.md`. A full-size run (30 evaluations, three agents)
takes 15 minutes to a few hours depending on the task and typically uses 2–5 million input tokens, most
of them cached.

---

## 3. Running tasks

```bash
PAN_SHARED_WORKSPACE=1 .venv/bin/python scripts/run_pan.py --task <task> \
    --max-evaluations 30 --budget 12000000 --papers 3 \
    --model gpt-5.6-luna --judgement-model gpt-5-mini
```

| flag | meaning | paper's runs |
|---|---|---|
| `--max-evaluations` | candidate programs scored in the whole run | 30 |
| `--budget` | cap on gross input tokens | 12,000,000 |
| `--papers` | agents working at once; more papers are held in reserve | 3 |
| `--model`, `--judgement-model` | agent model, and the model for small judgement calls | `gpt-5.6-luna`, `gpt-5-mini` |
| `--keep-abstract-only` | let agents take chosen papers readable only as an abstract (dropped by default) | |
| `--resume` | continue the task's latest run | |

`PAN_SHARED_WORKSPACE=1` gives all agents one working directory, as in the paper's runs; without it each
agent gets its own.

The first run of a task retrieves its paper pool and has a model choose its papers (section 5). Both are
saved under `paper/pools/`, and every later run and replicate of that task reuses them.

What a run leaves in `runs/<task>-relay/<timestamp>/`:

| file | contents |
|---|---|
| `decisions.md` | every report and routing decision, in order. Read this first. |
| `leaderboard.json` | admitted entries and rejected reports, with scores |
| `artifacts/run-N.py` (etc.) | the exact program behind each leaderboard entry |
| `agents/<paper>.json` | each agent's full transcript |
| `state.json` | what `--resume` needs |

The score to report is the best leaderboard entry.

### Checking a score before quoting it

A score that jumps unexpectedly high deserves an audit before it is quoted:

1. Read the program behind it (`artifacts/`) for evaluator exploitation: reading files it was not given,
   reproducing the test data, truncating output, or relying on a timeout.
2. `scripts/check_lookahead.py --task <task> --program <file>` re-scores it with the task's data files
   moved away; a program that reads them loses its score.
3. `scripts/audit_result.py --task <task> --program <file> --recorded <score>` re-runs it three times and
   reports the median. The recorded score stands only if it is close to the median.

### Running several tasks

`scripts/run_lane.sh` runs tasks one after another. Start several lanes in the background to run tasks in
parallel, and `scripts/watchdog.sh` to stop stalled runs:

```bash
export PAN_PYTHON=$PWD/.venv/bin/python PAN_SHARED_WORKSPACE=1 LOGDIR=logs/myrun
mkdir -p "$LOGDIR" && echo "$(date '+%F %T') start" > "$LOGDIR/queue.log"
scripts/watchdog.sh &
scripts/run_lane.sh A ada_circle_square:30 ada_circle_rect:30 > "$LOGDIR/laneA.log" 2>&1 &
scripts/run_lane.sh B adrs_prism:30 adrs_eplb:30  > "$LOGDIR/laneB.log" 2>&1 &
wait %2 %3 && echo "$(date '+%F %T') ALL DONE" >> "$LOGDIR/queue.log"
```

- **Never put one task in two lanes that run at the same time.** Run directories are named by the second
  a run starts, so two runs of one task starting together would share a directory. For replicates,
  repeat the task later in the same lane.
- **Put CPU-timed tasks (such as `autolab_levenshtein`) in a lane of their own**: their score is a
  timing, and load from other runs distorts it.
- `run_lane.sh` reads `PAPERS`, `MODEL`, `JUDGE` and `BUDGET` from the environment; its defaults are the
  paper's settings.

---

## 4. Reproducing the paper

All runs use the settings in section 3, with the lane environment above exported. Scores are the best
leaderboard entry of each run, averaged over replicates.

**Main comparison**: 21 tasks, three replicates each: six mathematics and signal-processing tasks, five
systems tasks, four engineering tasks, TravelPlanner, SciCode's Ewald problem, and four MLE-Bench
prediction tasks (TASKS.md lists them).

```bash
TASKS="ada_circle_square ada_circle_rect ada_heilbronn_tri ada_heilbronn_convex ada_minmaxdist ada_signal
       adrs_prism adrs_eplb adrs_llm_sql adrs_txn adrs_cloudcast
       autolab_adaptive_compression autolab_resnet_bit_flip
       travelplanner scicode_ewald mlebench_pizza mlebench_spooky mlebench_nomad mlebench_denoising"
for t in $TASKS; do scripts/run_lane.sh "$t" $t:30 $t:30 $t:30 > "$LOGDIR/lane_$t.log" 2>&1 & done
wait
scripts/run_lane.sh timed autolab_levenshtein:30 autolab_levenshtein:30 autolab_levenshtein:30 \
    autolab_bvh:30 autolab_bvh:30 autolab_bvh:30 > "$LOGDIR/lane_timed.log" 2>&1
```

The CPU-timed tasks run last, in a lane of their own, with nothing else on the machine.

**Leave-one-out ablation and strong baseline**: 8 tasks, three runs per configuration, every
configuration (Full included) in one setting. `scripts/run_ablations.sh` runs them:

| configuration | settings |
|---|---|
| full | `PAPERS=3` |
| single (one agent) | `PAPERS=1 PAN_NO_REFILL=1`: one agent for the whole run, no second agent joins |
| nopapers | `PAPERS=3 PAN_NO_PAPERS=1` |
| neither | `PAPERS=1 PAN_NO_PAPERS=1 PAN_NO_REFILL=1` |
| uniform | `PAN_UNIFORM=1`: round-robin turns, no retirement or reserve admission |
| oepapers | OpenEvolve with the three selected papers' method indexes in its system prompt |

```bash
MODEL=gpt-5.6-luna scripts/run_ablations.sh 12 full single nopapers neither uniform oepapers
```

The model also makes the controller's judgement calls. Set `PAN_BEDROCK_KEYS` to an IAM access-key
CSV to call it through Amazon Bedrock.

**Baselines with 45 evaluations**: AdaEvolve and OpenEvolve on the same 8 tasks, three replicates each:

```bash
TASKS="ada_signal autolab_adaptive_compression autolab_resnet_bit_flip ada_heilbronn_tri
       adrs_llm_sql ada_circle_square adrs_txn ada_heilbronn_convex"
for r in 451 452 453; do for t in $TASKS; do for a in adaevolve openevolve; do
  .venv/bin/python scripts/skydiscover_bridge.py --algo $a --task $t --max-evaluations 45 --replicate $r \
      --model openai/gpt-5.6-luna
done; done; done
```

**Other ablation switches**, each an environment variable set to `1`: `PAN_NO_RELAY` (agents never
see each other's reports or reference programs), `PAN_NO_PERSIST` (a fresh agent session every turn),
`PAN_NO_LOCAL_RUN` (programs run only through the evaluator) and `PAN_NO_SHELL` (only the scoring
command is allowed). `PAN_PAPERS_FROM=<task>` gives a run another task's saved papers.

---

## 5. Papers

Each task has a **pool** of candidate papers and a saved **choice** from it:

| file | contents |
|---|---|
| `paper/pools/<task>.json` | candidates retrieved from alphaXiv, OpenAlex and Semantic Scholar |
| `paper/pools/<task>.selection.json` | the chosen papers: the first `--papers` are the agents, the rest are reserves brought in when an agent is retired. An optional `"edit"` field records a change made by hand. |
| `paper/cache/text/<id>.json` | a paper's text by page |
| `paper/cache/tree/<id>.json` | the method index agents read first: each method, how it works, its parameters and pages |
| `paper/pdf/*.pdf` | PDFs downloaded or added by hand |

`selections/` holds the saved pools and selections of the paper's 15 mathematics, systems and engineering tasks (paper ids and titles; abstracts
belong to each paper's authors or publisher and are left out). Copy them to `paper/pools/` to run a task
with the paper's choice of papers instead of selecting again.

At the start of a run, a chosen paper that can be read only as an abstract (a saved choice on a machine
without its PDF, or a fetch that failed) is dropped and the reserves move up; `--keep-abstract-only` turns
this off. An agent given only an abstract would build from the model's memory of the paper, not from the
paper.

The choice is made once per task, from papers whose full text can be read, and saved, so replicates hold
the same papers and the selector is paid for once. To choose papers and build their indexes before a run
(recommended for a new task, so you can check them):

```bash
.venv/bin/python scripts/select_papers.py my_task --trees     # choose if not yet chosen, build indexes
.venv/bin/python scripts/select_papers.py --all               # every task's choice; flags unreadable papers
.venv/bin/python scripts/select_papers.py my_task --reselect  # discard the choice and choose again
.venv/bin/python scripts/build_paper_trees.py --task my_task  # build method indexes for a whole pool
```

The choice and the indexes are plain JSON. Replace an off-topic paper, or a duplicate of an agent's paper
under another id, by editing `<task>.selection.json`.

**Papers that cannot be read in full.** Paper text comes from alphaXiv, arXiv, Unpaywall, Semantic Scholar
repository copies and Europe PMC, in that order. A paper with none of these is known only by its abstract
and is not chosen. To add one, save its PDF under `paper/pdf/` named by its DOI with `/` as `_`
(`10.1137_s0036142903425082.pdf`), or by its paper id for a paper without a DOI. `select_papers.py` prints
the name for a chosen paper; for the rest of a pool:

```bash
.venv/bin/python scripts/fetch_papers.py my_task    # retry abstract-only papers, list the rest with file names
```

**Thin pools.** If a task's pool has few relevant papers, add queries for it to `SEARCH_TERMS` in
`pan/experiments/tasks.py`, then run `scripts/widen_pool.py my_task`. It adds what the new queries find and
drops nothing; the old pool is archived under `paper/pools_archive/`.

---

## 6. Adding a task

A task is a `TaskSpec` in `pan/experiments/tasks.py`. What PAN relies on:

1. **`setup(workdir)`** copies the task's harness into a fresh run directory: an `evaluate.py`, the seed
   program, and anything agents may use.
2. **`evaluate.py <candidate>`** scores one file. It must print `__PAN_SCORE__=<number>` and append
   `{"score": <number>, "candidate": "<file name>"}` to `.pan_scores.jsonl` beside itself. Only tagged
   scores count, and a candidate that fails any check scores the task's floor (usually 0).
3. **`description`** is everything the agents are told about the task: the problem, how to score, and
   task-specific rules. General rules live in the controller.
4. **`seed_artifact`** is the file each agent copies to make its own candidate.
5. **Search terms** (optional, an entry in `SEARCH_TERMS`) are the phrases used to find its literature.
   Without them, the description's headings are used.

The quickest route reuses an existing family.

### An evaluator-plus-seed task (AdaEvolve style)

For a problem where a program produces a solution and a Python evaluator checks it:

1. Create `data/benchmarks/adaevolve_bench/<folder>/` with:
   - `initial_program.py`: a seed, with the part agents should replace between
     `# EVOLVE-BLOCK-START` and `# EVOLVE-BLOCK-END`.
   - `evaluator.py`: run as `python evaluator.py <program>`. It prints a JSON object whose metrics (top
     level, or under `"metrics"`) include your objective, or it defines `evaluate(path) -> dict`. Invalid
     solutions must score 0.
2. Add a line to the `ada_*` list near the end of `pan/experiments/tasks.py`:

   ```python
   ("ada_my_problem", "<folder>", "<metric key>", "<entry function>",
    "One or two sentences stating the problem exactly, including every constraint.",
    "Published results to compare against, or an empty string."),
   ```

3. Check it is registered, and that the seed scores:

   ```bash
   PY=$PWD/.venv/bin/python
   $PY -c "from pan.experiments.tasks import get_task; print(get_task('ada_my_problem').description)"
   mkdir -p /tmp/t && $PY -c "from pathlib import Path; from pan.experiments.tasks import get_task; get_task('ada_my_problem').setup(Path('/tmp/t'))"
   (cd /tmp/t && $PY evaluate.py initial_program.py)
   ```

`adaevolve_eval.py` scores each candidate in an isolated copy with a timeout (`eval_timeout`, default
900 s).

### Other families

- **ADRS-style** (`_adrs_task`): for evaluators that read data files. The evaluator and its data stay
  outside the agents' directory. Use this when the data would reveal the answer: an agent once embedded
  answers computed from the evaluation traces.
- **AutoLab-style** (`_autolab_metric_task`): for a harness scored by a command, with a reward parsed from
  its output by a regex.
- **Custom**: write `setup` and `evaluate.py` yourself, following the contracts above.

### Before trusting a new task

- **Run the seed and a deliberately bad candidate through `evaluate.py`.** A task where a broken program
  scores above 0 will be exploited.
- **Keep anything the agents should not use out of the working directory**: future data, hidden test
  seeds, reference solutions.
- **State every constraint the evaluator checks in `description`.** Agents and baselines work from it.
- **If the evaluator is noisy, set `noise_ratio`, and `min_runs` above 1**, so small gains are not
  routed on.
- **Choose and check its papers before the first run** (section 5).

---

## 7. Baselines

The bridges in `scripts/` run the baselines on PAN's tasks with the same evaluators and caps. Each system
runs from its own checkout and environment:

| bridge | system | point it at |
|---|---|---|
| `shinka_bridge.py` | [ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve) | installed in the main environment |
| `codeevolve_bridge.py` | CodeEvolve (Python >= 3.13.5) | `PAN_CODEEVOLVE_PYTHON`, its interpreter |
| `skydiscover_bridge.py` | AdaEvolve and OpenEvolve via [SkyDiscover](https://github.com/skydiscover-ai/skydiscover) | `PAN_SKYDISCOVER_RUN`, its `skydiscover-run` |

Outputs go to `data/baselines/`. Each bridge's docstring gives its command line and what it patches.

---

## 8. Reference

### Repository layout

```
pan/
  orchestration/   controller (pipeline.py), agents and their tools (agent.py), the agents' command
                   sandbox (sandbox.py), model calls (adapters.py), checkpoints
  experiments/     task registry (tasks.py) and the evaluate.py wrappers copied into runs
  corpus/          paper retrieval (alphaXiv, OpenAlex, Semantic Scholar), paper text and method indexes
  cost/            token accounting
scripts/
  run_pan.py       run one task
  run_lane.sh      run tasks one after another
  watchdog.sh      stop stalled runs in an unattended batch
  check_lookahead.py, audit_result.py   audits before a score is quoted (logged to data/audits/)
  select_papers.py, fetch_papers.py, widen_pool.py, build_paper_trees.py   papers for a task
  pack_benchmarks.sh, fetch_benchmark_data.sh, prepare_tasks.py, calibrate_autolab.sh   benchmark files
  *_bridge.py      baselines
tests/             pytest suite (`-m "not gpu and not enroot and not network"` for the fast part)
licenses/          licences and sources of the benchmark files
```

### Environment variables

| variable | default | purpose |
|---|---|---|
| `OPENAI_API_KEY` | `api_key/.api-key.txt` | OpenAI key |
| `PAN_MAILTO` | unset | your contact address for OpenAlex and Unpaywall |
| `PAN_DATA` | `data/` in the checkout | benchmark files and scratch |
| `PAN_SCRATCH` | `$PAN_DATA/scratch` | temp files during a run |
| `PAN_SHARED_WORKSPACE` | unset | `1`: agents share one working directory (the paper's runs) |
| `PAN_ADRS_PYTHON` | `$PAN_DATA/envs/adrs/bin/python` | pinned interpreter for `adrs_llm_sql` |
| `PAN_NO_PAPERS`, `PAN_NO_RELAY`, `PAN_NO_PERSIST`, `PAN_UNIFORM`, `PAN_NO_REFILL`, `PAN_NO_LOCAL_RUN`, `PAN_NO_SHELL` | unset | ablations (section 4) |
| `PAN_BEDROCK_KEYS` | unset | IAM access-key CSV: call the model through Amazon Bedrock |
| `PAN_PYTHON`, `LOGDIR`, `PAPERS`, `MODEL`, `JUDGE`, `BUDGET` | see `scripts/run_lane.sh` | lane settings |
| `PAN_CODEEVOLVE_PYTHON`, `PAN_SKYDISCOVER_RUN` | `python3.13`, `skydiscover-run` | baselines (section 7) |
