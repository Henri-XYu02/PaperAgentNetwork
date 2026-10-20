# Benchmark sources and licences

`pan_benchmarks.tar.gz` (see the README) carries benchmark files from two
Apache-2.0 projects. Their licences are `LICENSE-skydiscover` and
`LICENSE-autolab` in this folder, and are also included in the archive.

| archive path | source | licence |
|---|---|---|
| `benchmarks/adaevolve_bench/` | [SkyDiscover](https://github.com/skydiscover-ai/skydiscover), `benchmarks/math/` | Apache-2.0 |
| `benchmarks/adrs_bench/` | [SkyDiscover](https://github.com/skydiscover-ai/skydiscover), `benchmarks/ADRS/` | Apache-2.0 |
| `benchmarks/autolab_calib/` | [AutoLab](https://github.com/autolabhq/autolab), `tasks/` | Apache-2.0 |

## Changes from the sources

**SkyDiscover.** Files are unmodified. They come from SkyDiscover's history
before later upstream changes, so some differ from its current version; each
matches a file in that history.

**AutoLab.** Files are copied from each task's folder,
reference solutions are left out, and:

- `resnet_bit_flip/main.py` and `resnet_bit_flip/train_model.py`: container
  paths (`/app`, `/logs/verifier`) patched so the harness runs from a working
  directory, and CIFAR-10 read from `$CIFAR10_DIR`. Both files say so in their
  first lines.
- Added by PAN, not from AutoLab: `resnet_bit_flip/check_imports.py` (enforces
  the task's import rule), `resnet_bit_flip/model.pth` (the frozen model,
  trained with AutoLab's own `train_model.py`), and
  `adaptive_compression/make_hidden.py` and `adaptive_compression/hidden_seeds.txt`
  (generate the hidden evaluation sequences).

## Not in the archive

`scripts/fetch_benchmark_data.sh` downloads these from their sources, checking
each ADRS file against the copy the paper's runs used:

| data | source | licence |
|---|---|---|
| LLM–SQL tables, Cloudcast profiles and configurations | [f20180301/adrs-data](https://huggingface.co/datasets/f20180301/adrs-data) on Hugging Face | none stated |
| EPLB expert-load trace | [abmfy/eplb-openevolve](https://huggingface.co/datasets/abmfy/eplb-openevolve) on Hugging Face | MIT |
| CIFAR-10 | [the CIFAR-10 page](https://www.cs.toronto.edu/~kriz/cifar.html), via torchvision | none stated |

`scripts/prepare_tasks.py` downloads the SciCode, TravelPlanner and MLE-Bench
tasks from their sources at pinned versions. Grading code is used unmodified;
each upstream licence is saved beside it under `data/benchmarks/`.

| data | source | licence |
|---|---|---|
| SciCode problem 10 and its comparator | [SciCode1/SciCode](https://huggingface.co/datasets/SciCode1/SciCode) on Hugging Face; [scicode-bench/SciCode](https://github.com/scicode-bench/SciCode) | Apache-2.0 |
| SciCode test targets (`test_data.h5`) | the Google Drive folder linked from SciCode's README | Apache-2.0 (project) |
| TravelPlanner validation queries | [osunlp/TravelPlanner](https://huggingface.co/datasets/osunlp/TravelPlanner) on Hugging Face | CC-BY-4.0 |
| TravelPlanner constraint checks and database | [OSU-NLP-Group/TravelPlanner](https://github.com/OSU-NLP-Group/TravelPlanner), and the database linked from its README | MIT |
| MLE-Bench prepare and grade code | [openai/mle-bench](https://github.com/openai/mle-bench) | MIT |
| MLE-Bench competition data | Kaggle, downloaded with your own account | each competition's rules |

Two upstream imports are not available here and are replaced by empty modules
in the prepared grader: `gradio` (imported by TravelPlanner's `utils/func.py`
but unused by its constraint checks) and `py7zr` (used by MLE-Bench only for
`.7z` archives; these competitions ship zips).
