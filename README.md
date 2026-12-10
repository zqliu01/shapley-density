# Shapley Density: A Population Approach to Data Valuation

This repository contains the code for the paper *Shapley Density: A Population Approach to Data Valuation* by
Ziqi Liu, Kiljae Lee, Yuan Zhang and Weijing Tang. The estimator SHAPE (Algorithms 1 and 2, with standard errors)
is implemented in the Python package `shapley_density` in `shape/`, which can be installed and used on its own;
see `shape/README.md` for its interface and an example. The folder `experiments/` reproduces the simulation study
(Section 5) and the MAESTRO application (Section 6).

## Installation

```
conda env create -f environment.yml
conda activate shape
pip install -e shape
make test
```

The simulation study runs on CPUs. The MAESTRO application needs a GPU with 24 GB of memory.

## Repository layout

```
shape/                   the package shapley_density and its tests
experiments/simulation/  the two games of the simulation study and their run scripts
experiments/baselines/   the Monte Carlo estimators of the finite-sample Shapley value
experiments/maestro/     data preparation, pretraining, Algorithm 2 runs and analysis
results/                 tables behind the figures and tables, and the outputs of the MAESTRO runs
output/                  the figures and tables of the paper
tests/                   tests of the experiments
```

## Reproducing the results

| Paper | File |
|---|---|
| Figure 1 | `output/figures/sim_density.pdf` |
| Figure 2 | `output/figures/sim_error_runtime.pdf` |
| Table 1 | `output/tables/sim_inference.tex` |
| Figure 3 | `output/figures/maestro_values.pdf` |
| Table 2 (appendix) | `output/tables/maestro_similarity.tex` |

`make displays` rebuilds all figures and tables from the summary tables in `results/` in a few seconds. The numbers
quoted in the text are in `results/simulation/numbers.json` and `results/maestro/numbers.json`.

**Simulation study.** The design constants are in `experiments/simulation/config.py`.

```
make simulation WORKERS=16 HEAVY_WORKERS=2
make simulation-summary displays
```

The study takes about 140 core-hours, most of it for the reference values of the finite-sample Shapley value.
Regression MSR needs up to 24 GB of memory per task at n = 3200, and `HEAVY_WORKERS` sets how many such tasks run
at once.

**MAESTRO application.** Download `maestro-v2.0.0-midi.zip` from the
[MAESTRO page](https://magenta.tensorflow.org/datasets/maestro), then run

```
make maestro-data MAESTRO_ZIP=maestro-v2.0.0-midi.zip
make maestro-pretrain maestro-flow
make maestro-runs FORCE=1
make maestro-summary displays
```

The three GPU steps take about eight hours on one NVIDIA RTX 4090. The outputs of the runs reported in the paper
are in `results/maestro/runs`, so `make maestro-summary` can rebuild the tables after `make maestro-data` without a
GPU. `make maestro-runs` skips a run whose output exists and was computed from the same sample, pretrained body
and settings, which resumes an interrupted series; `FORCE=1` makes the runs again and replaces the outputs in the
repository once all of them are complete.

## License

The code is released under the MIT License. `THIRD_PARTY_NOTICES.md` contains the notices for the Music
Transformer, which is adapted from [dattri](https://github.com/TRAIS-Lab/dattri) and
[MusicTransformer-Pytorch](https://github.com/gwinndr/MusicTransformer-Pytorch). The MIDI tokenizer is imported
from the package `dattri`, two of the Monte Carlo estimators are called from
[shapiq](https://github.com/mmschlk/shapiq), and OFA follows the algorithm and code of
[Li and Yu (2024)](https://github.com/watml/one-for-all). The MAESTRO dataset is distributed under the
CC BY-NC-SA 4.0 license and is not included in this repository.
