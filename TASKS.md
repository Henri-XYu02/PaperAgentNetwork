# PAN tasks

Task ids in `code font` are PAN's registry names (`pan/experiments/tasks.py`). Every task is scored by its
benchmark's own evaluator, rebuilt from the pristine harness on every run. A task is listed by
`from pan.experiments.tasks import TASKS` only when its benchmark files are present (README §1).

**Protocol used in the paper.** Agents `gpt-5.6-luna`, judgement `gpt-5-mini`, three papers per run, and
30 scored candidates per run on every task. PAN has three runs per task. The baselines are ShinkaEvolve,
CodeEvolve, AdaEvolve and OpenEvolve, with two runs each; they run through the bridges in `scripts/` on
the same evaluators and cap (README §7).

---

## Tasks in the paper's comparison

The paper evaluates the 20 tasks below. The last three families are prepared by
`scripts/prepare_tasks.py` (README §1).

### AdaEvolve mathematics and signal processing: 6 tasks

**Source.** The math suite of AdaEvolve (*AdaEvolve: Adaptive LLM Driven Zeroth-Order Optimization*,
[arXiv:2602.20133](https://arxiv.org/abs/2602.20133)), distributed with SkyDiscover
([github.com/skydiscover-ai/skydiscover](https://github.com/skydiscover-ai/skydiscover)) and also used by
CostAda ([arXiv:2607.26828](https://arxiv.org/abs/2607.26828)). Several problems come from AlphaEvolve
(Novikov et al., [arXiv:2506.13131](https://arxiv.org/abs/2506.13131)). Deterministic evaluators.

| PAN id | problem (SkyDiscover folder) |
|---|---|
| `ada_circle_square` | Circle packing: 26 circles in a unit square, max sum of radii (`circle_packing`) |
| `ada_circle_rect` | Circle packing: 21 circles in a rectangle of perimeter 4 (`circle_packing_rect`) |
| `ada_heilbronn_convex` | Heilbronn problem, 13 points in a convex region (`heilbronn_convex`) |
| `ada_heilbronn_tri` | Heilbronn problem, 11 points in a triangle (`heilbronn_triangle`) |
| `ada_minmaxdist` | Min–max distance ratio, 16 points in the plane (`minimizing_max_min_dist`) |
| `ada_signal` | Signal denoising, composite quality score (`signal_processing`) |

### ADRS systems research: 5 tasks

**Source.** AI-Driven Research for Systems (Cheng et al., *Barbarians at the Gate: How AI is Upending
Systems Research*, [arXiv:2510.06189](https://arxiv.org/abs/2510.06189)), harnesses from SkyDiscover.
Scores are the benchmark's `combined_score`; higher is better.

| PAN id | task (SkyDiscover folder) |
|---|---|
| `adrs_prism` | Prism: LLM model placement across GPUs (`prism`) |
| `adrs_eplb` | Expert-parallelism load balancer for MoE inference (`eplb`) |
| `adrs_llm_sql` | LLM-SQL: column reordering for prefix-cache hits (`llm_sql`) |
| `adrs_txn` | Transaction scheduling, min makespan (`txn_scheduling`) |
| `adrs_cloudcast` | Cloudcast: multi-cloud broadcast at min egress cost (`cloudcast`) |

### AutoLab engineering: 3 tasks

**Source.** AutoLab (*AutoLab: Can Frontier Models Solve Long-Horizon Auto Research and Engineering
Tasks?*, [arXiv:2606.05080](https://arxiv.org/abs/2606.05080),
[github.com/autolabhq/autolab](https://github.com/autolabhq/autolab)). Rewards follow each task's own
scoring. CPU-timed anchors are rescaled to the host (`HOST_BASELINE_SECONDS`).

| PAN id | task (AutoLab folder) | scored by |
|---|---|---|
| `autolab_levenshtein` | Levenshtein distance (`levenshtein_distance`) | CPU time |
| `autolab_adaptive_compression` | Next-byte predictor for compression (`adaptive_compression`) | bits per byte on hidden sequences |
| `autolab_resnet_bit_flip` | Bit-flip attack on a small ResNet (`resnet_bit_flip`) | bits flipped |

### Planning and scientific code: 2 tasks

| PAN id | source | scored by |
|---|---|---|
| `travelplanner` | TravelPlanner (Xie et al., [arXiv:2402.01622](https://arxiv.org/abs/2402.01622), [github.com/OSU-NLP-Group/TravelPlanner](https://github.com/OSU-NLP-Group/TravelPlanner)): the 180-query validation set in sole-planning mode. The candidate is a planner program. | final pass rate, with TravelPlanner's own constraint checks |
| `scicode_ewald` | SciCode (Tian et al., [arXiv:2407.13168](https://arxiv.org/abs/2407.13168), [github.com/scicode-bench/SciCode](https://github.com/scicode-bench/SciCode)): problem 10, Ewald summation, 11 steps | fraction of steps whose tests all pass |

### Prediction from data: 4 tasks

**Source.** MLE-Bench (Chan et al., [arXiv:2410.07095](https://arxiv.org/abs/2410.07095),
[github.com/openai/mle-bench](https://github.com/openai/mle-bench)). Each competition is split by
MLE-Bench's own prepare code into public data and held-out answers, and graded by its own `grade`
function. The candidate is a `solution.py` that trains on the public data and writes a submission.

| PAN id | competition | scored by |
|---|---|---|
| `mlebench_pizza` | Random Acts of Pizza (`random-acts-of-pizza`) | ROC AUC, higher is better |
| `mlebench_spooky` | Spooky Author Identification (`spooky-author-identification`) | multi-class log loss, lower is better |
| `mlebench_nomad` | Nomad2018 Predicting Transparent Conductors (`nomad2018-predict-transparent-conductors`) | mean column-wise RMSLE, lower is better |
| `mlebench_denoising` | Denoising Dirty Documents (`denoising-dirty-documents`) | RMSE, lower is better |

---

## Other registered tasks

These tasks are registered and runnable but are not part of the paper's comparison.

| PAN id | source | note |
|---|---|---|
| `autolab_sorting`, `autolab_splay`, `autolab_fredkin` | AutoLab `discover_sorting`, `adversarial_splay`, `fredkin_sort_network` | count-scored |
| `autolab_sha256`, `autolab_bvh` | AutoLab `sha256_throughput`, `bvh_raytracer` | CPU-timed; run in a lane of their own |
| `autolab_huffman`, `autolab_msm`, `autolab_ntt`, `autolab_icp` | AutoLab CUDA tasks | need a GPU and `scripts/calibrate_autolab.sh` |
| `kb_gemm_reduce`, `kb_reduction_chain`, `kb_attention`, `kb_fusion` | KernelBench ([arXiv:2502.10517](https://arxiv.org/abs/2502.10517)) | need a GPU and `third_party/KernelBench` |
| `erdos_307` | Erdős Problem #307 ([erdosproblems.com](https://www.erdosproblems.com)) | open problem |

The EinsteinArena tasks (`einstein_*`) need benchmark files that the release archive does not ship.
