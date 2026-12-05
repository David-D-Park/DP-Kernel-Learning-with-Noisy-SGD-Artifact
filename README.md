# Differentially private kernel learning with noisy stochastic gradient descent — artifact

![Artifact replay CI](https://github.com/David-D-Park/DP-Kernel-Learning-with-Noisy-SGD-Artifact/actions/workflows/reproduce.yml/badge.svg)

**Abstract.** This paper studies differentially private kernel empirical risk minimization. It introduces clipped random-feature noisy-SGD algorithms for squared and smooth Lipschitz losses, proves best-known excess-risk guarantees in the considered setting, and characterizes batch sizes, step sizes, and iteration counts that attain those rates. The analysis shows that noisy SGD can match noisy gradient descent's rates at lower computational cost. Synthetic and real-data experiments evaluate the algorithms in practice.

**Artifact goal.** This release provides the code, saved grids and fitted arrays, provenance, and replay scripts behind the paper's synthetic and real-data results. A CPU-only path verifies and recomputes the packaged numerical results, private-tuning tables, and plots. A separate runbook shows how the experiment pipeline is assembled and how to launch an individual refit when its required data and feature stores are available. The offline replay is not a fresh training run.

## Code organization

| Path | Purpose |
|---|---|
| [`synthetic/exp20/`](synthetic/exp20/), [`synthetic/exp40/`](synthetic/exp40/), [`synthetic/exp41/`](synthetic/exp41/) | Synthetic settings, generated observations, source code, manifests, fitted arrays, and grouped-curve records for each work ID. |
| [`real/inputs/`](real/inputs/) | Real-data experiment copies, saved grids and validation/test arrays. |
| [`real/evidence/`](real/evidence/), [`real/records.json`](real/records.json), [`real/provenance/`](real/provenance/) | Command/exit-code evidence, maps from table cells to paired arrays and grids, and saved private-selection indices. |
| [`real/reported/`](real/reported/) | Portable runwise private-tuning CSVs for ε=1 and ε=10. |
| [`training/`](training/) | Folder/data setup, shared and frozen parameter/training utilities, and historical launch/provenance scripts. The original queue drivers are not portable launch scripts. |
| [`figures/as_printed/`](figures/as_printed/) | The 13 image panels extracted from the revised manuscript, retained as reference images. |
| [`figures/replayed/`](figures/replayed/) | New validation-selected plots. These are separate from the as-printed manuscript panels because they are not all pixel- or input-identical. |
| [`scaling/`](scaling/), [`runtime/`](runtime/) | Figure 10 scaling source/trials and paper-range plot; Figure 9-style CPU timing inputs. |
| [`reproduce.py`](reproduce.py), [`reproduce.sh`](reproduce.sh), [`tests/`](tests/) | Offline integrity/replay entry points and small environment checks. |

## Quick start: verify and replay the packaged results

The replay needs Python 3.12, Bash, and the pinned packages in `requirements-replay.txt`. It does not need raw datasets, a GPU, or network access after package installation. Run from the repository root; generated files go outside the checkout.

```bash
git clone https://github.com/David-D-Park/DP-Kernel-Learning-with-Noisy-SGD-Artifact.git
cd DP-Kernel-Learning-with-Noisy-SGD-Artifact
python3.12 -m venv /tmp/dp-kernel-artifact-venv
source /tmp/dp-kernel-artifact-venv/bin/activate
python -m pip install --disable-pip-version-check -r requirements-replay.txt
./reproduce.sh /tmp/dp-kernel-artifact-output
```

Expected final line: `PASS: reviewer replay and figure generation complete`. The output directory contains replayed ε=1/ε=10 CSVs and fresh-rendered grouped, runtime, and scaling plots. The script refuses to write inside this repository or into a nonempty output directory. For exact semantics and individual commands, see the appendix below.

## Example pipeline: synthetic experiment 20

The pipeline is folder/settings generation → data → feature maps → parameter/noise grid → learning. `training/paper_commands.py` reads the experiment's saved command record, prints a checked stage, and never launches work unless its printed shell is explicitly piped to Bash. The example uses the packaged observations (`--saved`) so the upstream synthetic input is the archived realization; generating new observations is stochastic and is not byte-identical for experiment 20.

```bash
set -euo pipefail
ARTIFACT_ROOT="$(pwd -P)"
PYTHON_BIN="${PYTHON:-python3.12}"
PIPE="$ARTIFACT_ROOT/training/paper_commands.py"
WORK="$(mktemp -d /tmp/synthetic-exp20.XXXXXX)"
cd "$WORK"

# Each stage prints validated commands for this work ID, then Bash runs them.
step() { "$PYTHON_BIN" "$PIPE" synthetic_exp20 "$@" | bash -e; }
step init
step data --saved
step maps
step parameters

# Show available algorithm/loss jobs; inspect the printed learn command first.
"$PYTHON_BIN" "$PIPE" synthetic_exp20 jobs
"$PYTHON_BIN" "$PIPE" synthetic_exp20 learn Noisy_SGD-MSE
step learn Noisy_SGD-MSE
```

This is a full fit for one method on the archived synthetic observations, not the fast artifact smoke. It requires the training environment and can be compute intensive. The source manifests and saved grids are authoritative; do not substitute a remembered or newer grid. `training/README.md` documents the corresponding real-data setup and external inputs.

# Artifact Appendix

Paper title: **Differentially private kernel learning with noisy stochastic gradient descent**

Requested Badge(s):
  - [x] **Available**
  - [x] **Functional**
  - [x] **Reproduced**

These boxes indicate the badges requested by the authors, not badges already awarded. The artifact committee makes the award decision.

## Description

This artifact accompanies the paper by David Park, Bonwoo Lee, and Cheolwoo Park. It contains the runnable analysis/replay code, synthetic sources and observations, saved real and synthetic validation/test arrays, parameter grids, command evidence, private-selection records, and figures. The root directory is the entry point: start with the CPU replay for a quick check; use `training/README.md` and `training/paper_commands.py` to inspect or stage a fit. The paper studies clipped random-feature DP-SGD for kernel ERM, with theoretical risk guarantees and empirical evaluation.

The root [`LICENSE`](LICENSE) is MIT for project-authored material covered by its notice. It does not grant rights to third-party software or datasets. See Security/Privacy Issues and Ethical Concerns for source-specific data terms.

### Security/Privacy Issues and Ethical Concerns

Replay and smoke-test commands require no credentials, cloud accounts, privileged operations, or access to private data. Raw real-data files are not bundled; full real-data preprocessing/refitting uses benchmark data that the user obtains from its source. Derived feature/result arrays and provenance are included. Paths in distributed records are handled as described in `real/provenance/`; review metadata for identifying machine/user paths before any double-blind release. Follow each external dataset's terms. UCI lists [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank%2Bmarketing) and [SUSY](https://archive.ics.uci.edu/dataset/279/susy) under CC BY 4.0. The [Gas Sensor Drift record](https://archive.ics.uci.edu/dataset/224/gas%2Bsensor%2Barray%2Bdrift%2Bdataset) says the data are for research use and excludes commercial purposes; verify the terms with UCI before redistributing related materials. The [DELVE Pumadyn page](https://www.cs.toronto.edu/~delve/data/pumadyn/desc.html) describes simulated data but does not state an explicit license. MIT for authored code is not a license for these external datasets.

## Basic Requirements

### Hardware Requirements

- **Packaged replay and smoke:** ordinary CPU laptop/desktop; no GPU or special hardware. The tracked artifact is approximately 381 MB; allow at least 1 GB for generated replay outputs and temporary files.
- **Full fitting:** CUDA-capable GPU recommended and substantial scratch storage may be required for feature maps and results. The experiment logs record devices but do not provide one verified, complete specification of GPU model/VRAM, CPU model/core count, and host RAM for every run. Add the exact author-machine specifications before making hardware-sensitive performance claims. A CPU-only tiny training smoke is provided separately.

### Software Requirements

- **Replay environment tested by CI:** Ubuntu GitHub-hosted `ubuntu-latest`, Python 3.12, and `requirements-replay.txt` (`numpy==2.3.1`, `matplotlib==3.10.8`, `opendp==0.16.0`). The workflow has a 20-minute timeout and uploads generated replay outputs as a CI artifact.
- **Version control:** use Git with SHA-256 object-format support; this public repository uses SHA-256 Git objects. The CI workflow initializes that object format explicitly before fetching.
- **Full fitting:** the recorded training package versions are listed in `training/recorded_environment.txt` (including PyTorch 2.4.1, NumPy 2.3.1, OpenDP 0.16.0, Zarr 3.4.1, and Matplotlib 3.10.8). The file is a package inventory, not a portable environment lock. The original experiments used Linux/CUDA; the exact OS and CUDA driver/runtime combination are not pinned here.
- No VM image or Dockerfile is included or needed for CPU replay. Full training setup is environment- and accelerator-dependent; no claim is made that a VM/container can reproduce every GPU result unchanged.
- Raw benchmark files are external for full real-data refitting; no pretrained ML model is required.

### Estimated Time and Storage Consumption

- **Download/checkout:** approximately 381 MB of tracked artifact files (history may increase checkout size); allow at least 1 GB for replay outputs.
- **CPU replay:** 36.5 seconds on the author's current macOS host with Python 3.12, excluding checkout and package installation; this includes checksum/numeric checks, the OpenDP smoke, both CSVs, and all plots. The CI job allows up to 20 minutes on Ubuntu, so allow up to 20 minutes on a different machine. Human time is approximately 5–10 minutes for setup and inspection, plus package installation.
- **Tiny training smoke:** it uses small CPU fixtures and needs no GPU, but its wall time was not measured in the lightweight replay environment because PyTorch is installed separately from `requirements-replay.txt`.
- **Full refitting:** time and scratch use vary by work ID, GPU, dataset, method, and feature-store availability. The artifact does not contain complete full Zarr feature stores or a verified per-work-ID runtime/storage inventory, so no fabricated aggregate estimate is given. These refits are optional to the packaged replay and require a separate compute allocation.

## Environment

### Accessibility

The public artifact is hosted in [`David-D-Park/DP-Kernel-Learning-with-Noisy-SGD-Artifact`](https://github.com/David-D-Park/DP-Kernel-Learning-with-Noisy-SGD-Artifact). Clone the repository's `main` branch from GitHub. At submission, provide the exact evaluated commit in the artifact-evaluation system; do not hard-code a moving commit URL here.

### Set Up the Environment

For replay, clone and install the pinned lightweight requirements:

```bash
git clone https://github.com/David-D-Park/DP-Kernel-Learning-with-Noisy-SGD-Artifact.git
cd DP-Kernel-Learning-with-Noisy-SGD-Artifact
python3.12 -m venv /tmp/dp-kernel-artifact-venv
source /tmp/dp-kernel-artifact-venv/bin/activate
python -m pip install --disable-pip-version-check -r requirements-replay.txt
```

Then run the reviewer entry point in Quick start. For full fitting, use a compatible environment with the versions in `training/recorded_environment.txt`; on the authors' cluster, the recorded environment is Conda `test`. Use a new, empty scratch directory for each work ID. A portable training environment file is not currently included. Real data must be downloaded separately and linked as individual raw files as described in `training/README.md`; full Zarr feature stores are also external. Synthetic archived inputs are included.

### Testing the Environment

The one-command test verifies the package checksums and numeric results, invokes a small fresh OpenDP mechanism, and creates the CSVs and figures in the requested output directory:

```bash
./reproduce.sh /tmp/dp-kernel-artifact-output
```

Expected: `PASS: offline artifact smoke`, a successful OpenDP smoke, and final line `PASS: reviewer replay and figure generation complete`. The more specific tests are:

Editorial changes to this README do not invalidate the smoke test: Git versions it, while `SHA256SUMS` checks the frozen artifact files and excludes `README.md`.

```bash
python reproduce.py smoke
python tests/smoke_opendp.py
python tests/smoke_fit.py  # requires CPU-compatible PyTorch from the training environment
```

Expected messages include `PASS: offline artifact smoke`, `PASS: 32 fresh OpenDP calls ...`, and `PASS: fixed-size sampler b=1,4,16 and tiny CPU fits of both scaling algorithms.` `smoke_fit.py` checks the actual saved evaluator/sampler functions and small fits; it does not run the full grid. A successful CI workflow is a software/replay check, not a PETS badge award or proof of theorem correctness.

## Artifact Evaluation

### Main Results and Claims

#### Main Result 1: Excess-risk guarantees for clipped random-feature DP-SGD

The paper establishes excess-risk guarantees for squared and smooth Lipschitz losses and characterizes choices of batch size, step size, and iteration count that attain the stated rates. The artifact makes the corresponding implementations and Figure 10 scaling experiment inspectable; numerical experiments support the empirical scaling discussion but do not machine-verify the proofs.

#### Main Result 2: Empirical utility on synthetic and real data

Figures 2–8 compare the proposed noisy-SGD methods with private and nonprivate baselines across the paper's synthetic and real datasets. The independent variables are method, loss, privacy budget, and—in parameter-sweep figures—the selected hyperparameter; prediction error/MSE is the dependent measure. The artifact replays curves from paired validation/test arrays and the experiment-specific saved grids. `figures/as_printed/` preserves paper-image references; `figures/replayed/` identifies newly rendered analyses and must not be mistaken for the old figure pixels or an identical historical input grid.

#### Main Result 3: Private hyperparameter selection (Table 4)

For each saved fit, runwise randomized noisy-max selects a hyperparameter from validation scores and reports the test score at the same run and selected index. Table 4 is summarized by dataset/method and ε. The archived winner indices reproduce the recorded ε=1 and ε=10 tables exactly up to numeric formatting; a new randomized selection is stochastic and need not reproduce the same entries.

#### Main Result 4: Computational and theoretical scaling (Figures 9–10)

Figure 9 compares recorded CPU group runtimes and prediction error across batch-size settings, after validation selection of η and clipping threshold. Figure 10 varies training sample size and reports test MSE with 95% Monte Carlo half-widths over 30 trials per method and size. Its six-size paper view is n=256–8192. The packaged figure uses the archived baseline trials and the recorded/refit noisy-SGD trials; only the two SGD curves were additionally refit using fixed-size minibatches sampled without replacement.

### Experiments

#### Experiment 1: Environment smoke and package integrity

- **Time:** 5–10 human minutes for setup and inspection, plus approximately 37 seconds of CPU time for the full replay on the author's tested host. Package installation is additional.

From the repository root, run `./reproduce.sh /tmp/dp-kernel-artifact-output` as shown above. It checks `SHA256SUMS`, paired arrays against their saved grids, finiteness and summary values, both private-tuning tables, validation-only selections, synthetic curves, scaling intervals, and the runtime grid. It then runs a tiny fresh OpenDP check and writes replay tables and figures. Expected: all checks pass and the script prints its final success line. This tests artifact functionality, not full model retraining.

#### Experiment 2: Table 4 private-tuning results at ε=1 and ε=10

- **Time:** minutes for deterministic table replay; fresh OpenDP selection can take substantially longer because it performs 16.8 million calls at the default 10,000 draws per trained run.
Run the exact saved-selection replay:

```bash
python reproduce.py tables --out /tmp/table-replay
```

Compare `epsilon1_replayed.csv` and `epsilon10_replayed.csv` to `real/reported/epsilon1_runwise_final.csv` and `real/reported/epsilon10_runwise_final.csv`. The inputs are mapped in `real/records.json`; every table cell references its paired validation/test files and matching grid. The winner indices and provenance certificate are under `real/provenance/`. This deterministic replay uses the 10,000 saved OpenDP winner indices per each of 10 fitted runs per cell; it does not train models or draw fresh indices. To generate an independent stochastic table instead, run `python reproduce.py fresh-rnm --out /tmp/fresh-rnm --draws 10000`. Compare its estimates/intervals statistically, not byte-for-byte. `--draws 2` is only a pipeline test, not a paper estimate.

Selection details: each run's raw validation score vector is flattened in its stored grid order and passed to OpenDP 0.16.0 `make_noisy_max(..., negate=True)`. The returned index is applied to the matched test vector from that same fitted run. The frozen scale is `2 * loss_range / (validation_size * epsilon * selection_fraction)`. The selection fraction is 0.3 except Nyström (0.2; Nyström feature fraction 0.1). Regression uses the squared response range; classification uses range 1. Pumadyn displays NMSE using the recorded pooled-response variance; classification displays percent error. The ten fitted runs are equally weighted. For ten runs and 10,000 draws per run, the reported Monte Carlo half-width is `1.96 * sqrt(sum_r(sample_variance_r) / 10000) / 10`, conditional on these ten runs rather than a population confidence interval. Test scores do not choose the index. The portable CSV reports runwise RNM and validation-argmin comparators; it does not claim that every prior manuscript-table calculation is reproduced.

#### Experiment 3: Grouped synthetic and real-data comparisons (Figures 2–8)

- **Time:** CPU plot generation is included in Experiment 1; no fitting is done by this command.
```bash
python reproduce.py plots --out /tmp/grouped-comparisons
```

The outputs include `curve_points.json`, validation-selected grouped plots under `main_methods/` and `all_methods/`, and separate runtime and scaling subdirectories. The curve map records the source validation/test NPY pair, grid, and selected coordinates for each series. The synthetic curves include experiments 20, 40, and 41 (14 required method pairs per experiment); the real-data curves use the recorded experiment-specific grids. Selection minimizes the validation surface averaged over the ten runs, then reports the ten matched test values at that one coordinate; the plotted band is `1.96 × population SD / sqrt(10)`. Test values never select the coordinate. These are descriptive comparisons and are not the private Table 4 procedure. Do not combine arrays with incompatible or historical grids.

#### Experiment 4: Figure 9-style runtime grid

- **Time:** seconds to minutes on CPU; it reads archived timings and renders a chart.
```bash
python reproduce.py runtime --out /tmp/runtime-replay
```

This reads `runtime/Noisy_SGD_runtime_T_grid_exp38_MSE_cpu.csv.gz`, holds M=500 and T=136, and for each batch size selects η and G by validation error from 54 configurations. The timings are group measurements, not isolated single-model latency. It writes a selected-row CSV and PNG under `/tmp/runtime-replay/`.

#### Experiment 5: Figure 10 scaling plot

- **Time:** seconds to minutes for checking/rendering the packaged intervals; fitting 30 trials for each of two algorithms at all 11 study sample sizes requires a CUDA allocation and can take substantially longer. The paper panel displays six sizes. Measure on the chosen hardware before scheduling.
To verify the 55 packaged method/size intervals and render the six-size paper-range plot, `python reproduce.py plots --out /tmp/grouped-comparisons` already performs the check and includes `scaling/paper/figure10_256_8192.pdf` and `.png`. To refit the two noisy-SGD methods with the recorded 30 repetitions, run:

```bash
mkdir -p /tmp/figure10-rerun
python scaling/source/figure10_grid_study.py calibrate-wor --out /tmp/figure10-rerun
python scaling/source/figure10_grid_study.py sgd-wor --out /tmp/figure10-rerun --reps 30
```

The driver fixes the sample-size/trial grids, seed rule, and without-replacement sampler. Baseline method trials are archived inputs and are not re-fit by these commands. The paper-range renderer uses n=2^8 through 2^13; exploratory full-range slope plots are not the paper panel. The output includes the trial arrays/summary files described by the driver; compare numeric intervals with `scaling/paper/intervals.csv`.

#### Experiment 6: Refit an individual model from its recorded pipeline

- **Time:** varies by work ID, algorithm, grid, and hardware; full grids require research-scale compute. No supported single wall-clock estimate is available for all work IDs.
- **Storage:** depends on feature-map size and method; complete original Zarr stores are external and can be large. No complete per-work-ID storage inventory is shipped.

The full sequence is `init` → `data` → `maps` → `parameters` → `learn`; the synthetic experiment 20 Bash example above shows the exact pattern. For a real-data work ID, obtain the raw benchmark first and use the individual-file layout in `training/README.md`. The exact command record can be inspected without launching work:

```bash
python training/paper_commands.py exp24 init
python training/paper_commands.py exp24 data
python training/paper_commands.py exp24 maps
python training/paper_commands.py exp24 parameters
python training/paper_commands.py exp24 jobs
python training/paper_commands.py exp24 learn Noisy_SGD-MSE
```

The last command is only a preview; to run it, use the checked staging commands in a new, empty work directory and pipe the printed `learn` stage to Bash. Each work ID's saved INI/NPZ grids and manifest/evidence override any general prose. The three Pumadyn works are exp24/25/27; classification works are exp28 Gas, exp30 SUSY, and exp34 Bank. Synthetic works are exp20/40/41. When the original feature store is mounted, `training/stage_fit.py` can prepare a scratch fit; it does not download data or certify every Zarr chunk. This experiment supports the paper's training pipeline but is not needed for the offline replay of the shipped figures/tables.

## Limitations

- The quick path verifies and replays stored outputs; it does not refit every algorithm or regenerate every training seed. The packaged private-table replay reuses saved OpenDP winner indices. Fresh RNM is stochastic.
- Raw real-data files and complete Zarr feature stores are not included. Full refitting therefore needs external data/features and additional environment setup; a portable training lock and one-command full-grid launcher are not currently provided.
- Fresh synthetic experiment-20 generation was not byte-identical to the archived realization in the release audit. Use the packaged observations for the exact source input. Fresh feature maps or changes in RNG/library/device may also alter fitted bytes.
- The extracted `as_printed` panels are references; plots regenerated from the current arrays/grids are separately labeled. In particular, successful replay does not prove numerical or pixel identity with every historical manuscript table/plot. Compare the output to the exact paper PDF submitted.
- Some original ridge commands saved RFF/RP arrays before a later Nyström out-of-memory failure; separate Nyström recovery records are preserved for Gas and SUSY. The evidence does not silently relabel those original commands as successful.
- The package smoke checks do not prove differential-privacy theorems or replace a mathematical privacy audit.

## Notes on Reusability

The pipeline is modular: dataset preparation, kernel feature maps (RFF, random projections, and Nyström), parameter/noise construction, fitting, validation selection, and plotting are separate steps. A new dataset can follow the real-data preprocessing interface, or a new synthetic generator can emit the documented `generated_data.npy` format. Adapt the matching experiment settings and grid and keep each dataset/method/grid in its own work directory. `training/paper_commands.py` previews recorded commands; `reproduce.py` is the portable analysis entry point. Preserve a new manifest, paired validation/test arrays, saved grids, environment versions, and source hashes when extending the artifact.
