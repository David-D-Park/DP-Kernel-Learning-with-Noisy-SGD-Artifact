# Differentially private kernel learning with noisy stochastic gradient descent — artifact

**Start here. This is the single end-to-end preparation and reproduction runbook and the draft PETS artifact appendix.** The numbered commands below cover experiment-folder creation, synthetic or real-data preparation, feature maps, parameter/noise grids, learning, table generation, and plots. The code map points to each implementation. This directory can be exported on its own. It contains fitted score arrays (not just figures), grids, private selections for the two real-data tables, synthetic data/score arrays, scaling trials, source and launch records. Offline replay does not read a sibling checkout or cluster mount. It needs no network, GPU, retraining, or fresh private selection.

## 1. Replay the submitted numbers and find the plots

[Figures 1–10 as printed](figures/as_printed/) are the 13 original plotted panels from the revised manuscript, without page text or captions. Filenames follow the paper: for example, [Figure 2a](figures/as_printed/figure_02a.png), [Figure 9](figures/as_printed/figure_09.png), and [Figure 10](figures/as_printed/figure_10.png). [Plots regenerated from the packaged scores](figures/replayed/) are separate: a curve computed from a different fitted grid is not the source of a paper panel. The [PDF panel map and extractor](figures/export_paper_panels.py) records the manuscript SHA-256, page and image object for each panel. With that PDF, Pillow and pypdf installed, run `python figures/export_paper_panels.py /path/to/revised_manuscript.pdf ../paper-panels` into a **new** directory. No PDF is needed for the numerical replay.

From this directory, with Python 3.11 or 3.12:

```sh
python -m venv ../artifact-venv
. ../artifact-venv/bin/activate
python -m pip install -r requirements-replay.txt
python reproduce.py smoke                      # hashes + numerical checks below
python reproduce.py tables --out ../tables      # both epsilons, current estimator only
python reproduce.py plots --out ../figures      # synthetic/real grouped plots, runtime, scaling
python tests/smoke_opendp.py                    # tiny fresh OpenDP call
```

For a live CPU training smoke, use an environment with PyTorch, NumPy and Matplotlib, then run `python tests/smoke_fit.py`. The test exercises the actual minibatch and scoring functions and fits both scaling algorithms. The original cluster environment is recorded in [training/recorded_environment.txt](training/recorded_environment.txt). Don't use `python -O` for tests. NumPy 2.3.1 is pinned because older releases can promote float32 reductions differently. No output directory should be inside this artifact.

| Result | Inputs and code to inspect | What is reproduced |
|---|---|---|
| Private tuning, ε=10 and ε=1 | [Reported CSVs](real/reported/), [per-cell file map](real/records.json), [frozen OpenDP driver](training/original_drivers/runwise_rnm.py), [portable replay](reproduce.py) | Six real datasets × 14 methods × two budgets. The **mean** and **mc95_halfwidth** columns are the reported runwise result. |
| Synthetic, exp20/40/41 | [Per-curve file map](synthetic/curves.json), [exp20](synthetic/exp20/), [exp40](synthetic/exp40/), [exp41](synthetic/exp41/) | 42 paired arrays, five privacy budgets per pair. Each point is recalculated from its own method, loss, validation array, test array and grid. The packaged data include the original synthetic realizations. |
| Scaling (Figure 10) | [Paper figure](scaling/paper/figure10_256_8192.pdf), [intervals](scaling/paper/intervals.csv), [paper renderer](scaling/plot_figure10_paper.py), [training](scaling/source/figure10_grid_study.py) | Five methods, 30 trials per size. The paper view is 256–8,192; all 55 method/size intervals on the full grid are independently checked. Only the two SGD curves were refit with without-replacement minibatches. |
| Computational scaling (Figure 9 settings) | [Raw CPU timing grid and benchmark](runtime/), `runtime()` in [reproduce.py](reproduce.py) | For fixed M=500 and T=136, select η and G per batch by validation error. The chart labels the recorded runtime as **group** runtime; 54 configurations were timed together. This is not isolated single-model timing or a claim of pixel identity with the paper. |
| Figure variants | [Regenerated panels](figures/replayed/), [synthetic grouped reference](figures/synthetic/), [restored original-grid images](figures/restored_original_grid/) | Restored 2a, 2b, 6, 7 and 8 are supplied as reference images. Do not present them as regenerated from the new 84-pair fit. The replayed panels have their own explicit input map and use all saved epochs. |

## 2. One runbook: folder → data → feature maps → parameters → learning

Use Bash, a **new scratch directory for each work ID**, and the training environment (on the original cluster: `conda activate test` on a compute node; [recorded versions](training/recorded_environment.txt)). The lightweight replay requirements above are not a GPU training environment. The [command printer](training/paper_commands.py) prints one checked stage at a time; it never launches a job itself. It reads the matching work ID's archived settings and command records, preserves their experimental flags, and substitutes the active Python interpreter and local source paths. Inspect or save a command by running the printer without piping its output to Bash.

| Stage | Code to read | What it does / output in scratch |
|---|---|---|
| `init` | [experiments_generation.py](training/support/experiments_generation.py) | Creates `Experiment_N/experiment_settings.ini` with the dataset, split sizes, kernel, and privacy budgets. For synthetic data it also initializes the target centers and coefficients in `experiment_setting.npz`. |
| `data` | [synthetic generator, exp20 example](synthetic/exp20/source/synthetic_data_generation.py); [real preprocessing](training/support/data_preprocessing.py) | Synthetic: draws observations for ten repetitions and populates `generated_data/`. Real: reads the original raw files and writes the prepared matrix `<dataset>/data_to_use.npy`. |
| `maps` | [real feature maps](training/support/feature_map_generation.py); [synthetic example](synthetic/exp20/source/feature_map_generation.py) | Generates the Fourier, random-projection and Nyström map definitions under `Experiment_N/feature_maps/`; the commands show the seed and four Nyström thresholds. |
| `parameters` | [real parameter generator](training/frozen/parameter_generation.py), [noise calculation](training/frozen/privacy_noise.py); [synthetic example](synthetic/exp20/source/parameter_generation.py) | Builds the RFF/RP/Nyström Zarr feature matrices and writes the grid, sensitivity and noise arrays alongside `parameter_generation/parameter_info.ini`. Reads the grid arguments for **this** work ID, not a guessed common grid. |
| `learn` | [real work copies](real/inputs/); [synthetic trainer, exp20 example](synthetic/exp20/source/DP_kernel_learning_pytorch.py) | Runs the specified algorithm and loss on that experiment’s saved grid. Writes validation and test score arrays under `Experiment_N/Results/`. The exact executed flags are visible before launch. |

The files intentionally have different roles: `experiments_generation.py` creates settings and the per-experiment folder; `synthetic_data_generation.py` or `data_preprocessing.py` creates the response/predictor matrix; `feature_map_generation.py` writes raw RFF/RP/Nyström maps; `parameter_generation.py` consumes those maps, packs the requested M grids, and writes `parameters.npz`, `noise_level.npz`, `sensitivity.npz` and `parameter_info.ini`; the recorded `DP_kernel_learning_pytorch.py` copy performs fitting. The [figure sources and plot inventories](figures/README.md) distinguish the as-printed manuscript panels from newly replayed curves.

**Synthetic example, starting in this submission directory.** For a fresh simulation use `step data`. For a refit on the paper’s exact observations use `step data --saved` **instead**. Fresh exp20 generation is not byte-identical to the archived realization. Even with the same observations, fresh randomized feature maps or a different GPU/software stack may give different fit bytes.

```bash
set -euo pipefail
ART=$(pwd -P)
PIPE="$ART/training/paper_commands.py"
W=synthetic_exp20                 # also synthetic_exp40 or synthetic_exp41
WORK=$(mktemp -d); cd "$WORK"     # choose a large scratch volume for a full fit
step() { python "$PIPE" "$W" "$@" | bash -e; }
step init
step data --saved                 # or: step data
step maps
step parameters
python "$PIPE" "$W" jobs           # list the available algorithm-loss keys
python "$PIPE" "$W" learn Noisy_SGD-MSE   # preview the exact trainer invocation
step learn Noisy_SGD-MSE
```

To fit every recorded method for a **synthetic** work ID, replace the last line with `jobs=$(python "$PIPE" "$W" jobs); for job in $jobs; do step learn "$job"; done`. Do not run the same fit twice in one directory. The full jobs are research-scale; the smoke and saved-score replay above are the quick checks.

**Real-data example**, in the same Bash session. Original raw datasets are external. Link **individual raw files**, not the entire dataset directory: preprocessing writes next to those files. Point `RAW` at your data root before running.

```bash
RAW=/absolute/path/to/original-datasets
W=exp24                           # choose a work ID from the table below
WORK=$(mktemp -d); cd "$WORK"
step init
case "$W" in
  exp24|nystrom_exp24) DATA=pumadyn-32fh; files=(Dataset.data.gz);;
  exp25|nystrom_exp25) DATA=pumadyn-32fm; files=(Dataset.data.gz);;
  exp27|nystrom_exp27) DATA=pumadyn-32nm; files=(Dataset.data.gz);;
  classification_exp28) DATA=GasSensorArrayDrift; files=(batch{1..10}.dat);;
  classification_exp30) DATA=SUSY; files=(SUSY.csv.gz);;
  classification_exp34) DATA=Bank; files=(Bank.txt);;
esac
mkdir "$DATA"
for f in "${files[@]}"; do test -f "$RAW/$DATA/$f"; ln -s "$RAW/$DATA/$f" "$DATA/$f"; done
step data
step maps
step parameters
python "$PIPE" "$W" jobs
step learn Noisy_SGD-MSE           # exp24 example; use a listed key for other work IDs
```

| Work IDs | Which inputs to use |
|---|---|
| `synthetic_exp20`, `synthetic_exp40`, `synthetic_exp41` | Each has its own [settings, source and command manifest](synthetic/). |
| `exp24`, `exp25`, `exp27`; `nystrom_exp24`, `nystrom_exp25`, `nystrom_exp27` | Pumadyn FH, FM, NM respectively. The Nyström work copies are distinct runs with the **same numeric experiment IDs**; never combine their scratch directories. |
| `classification_exp28`, `classification_exp30`, `classification_exp34` | Gas, SUSY, Bank respectively. For Gas/SUSY ridge, `Closed_Form-MSE-original` reconstructs the original shard command: it saved RFF/RP then failed on Nyström. `Closed_Form-MSE-recovery` runs the separate Nyström-only recovery. Do not assume the original command returned success or let its failure skip recovery. |

**If the original feature store is mounted:** skip fresh data/map generation by using [stage_fit.py](training/stage_fit.py). For example, from `$ART`, run `python training/stage_fit.py exp27 Noisy_SGD-MSE --store /absolute/path/to/original/store --dest /scratch/new-exp27`, then run the emitted command from that destination. The helper checks recorded metadata and the prepared real data; it does not certify every Zarr chunk. Full original stores are not in this release. The saved paired score arrays and private winner indices **are** in it.

**Figure 10 uses a separate training driver.** From `$ART/scaling/source`, run `python figure10_grid_study.py calibrate-wor --out /scratch/scaling/results`, then `python figure10_grid_study.py sgd-wor --out /scratch/scaling/results --reps 30`. Those are the two SGD refits, not new baseline fits. To plot the packaged paper results without refitting, use the [paper renderer](scaling/plot_figure10_paper.py) and the replay command in §1.

## 3. What was selected and averaged?

**Real private tables.** A real-data pair is one validation NPY and one test NPY for the same experiment, algorithm, feature map and loss. Each contains ten training/noise repetitions on a fixed split. For each run and total ε, flatten **all** its hyperparameter axes in C order. Pass that run's raw validation score vector (not an average or a preselected minimum) to OpenDP 0.16.0 `make_noisy_max(..., negate=True)`. Each returned index reads the test score at the same run, ε and hyperparameter coordinate. There are 10,000 independent private selections **per trained run**: 100,000 lookups per cell, 16,800,000 total. The stored winner indices make the realized estimates exactly replayable to numerical precision. Fresh randomness should not reproduce the same CSV bit-for-bit.

The frozen scale is `2 * loss_range / (validation_size * epsilon * selection_fraction)`; the range is 1 for classification and the squared response range for bounded regression. Real-data selection fractions are 0.3 except Nyström (0.2, with 0.1 for features). Raw MSE is passed to the selector. Pumadyn displays **NMSE** using the recorded variance of the pooled prepared response; classification displays percent error and percentage-point intervals. The ten run means have equal weight. The principal half-width is `1.96 * sqrt(sum(within_run_sample_variances)/10000) / 10`: Monte Carlo uncertainty **conditional on the ten fitted runs**, not a population confidence interval. The original CSVs also retain a labeled *average-before-selection* comparison column. The portable CSV omits that historical column. The deterministic validation argmin is a separate comparator, not an RNM prefilter.

To sample a statistically equivalent fresh table use `python reproduce.py fresh-rnm --out ../fresh --draws 10000`. This can be expensive; `--draws 2` instead makes a pipeline check, **not** a paper estimate. These draws simulate repeated application of one private selection; they are not a single private release of all draws.

**Nonprivate comparison figures.** For these descriptive curves, minimize the validation surface averaged over ten repetitions, then report the ten matched test values at that one setting (band: 1.96 × population SD / √10, as in the figure code). This differs intentionally from the private tables. Test errors never choose the setting. Replayed classification panels have no edge-epoch exclusion. Synthetic archives preserve their original evaluator and split labels; they were not retroactively refit under the real-data split correction.

## 4. Provenance and limits

See [training instructions](training/README.md) for the frozen executables, per-job commands, feature stores and limitations. [real/evidence](real/evidence/) contains the recorded states, shard and recovery records. Of 84 real pairs, 80 have successful command evidence; four completed RFF/RP ridge pairs were saved before a later Nyström out-of-memory failure in the same command. The two missing Nyström fits were recovered separately on Gas and SUSY. The release preserves those distinctions; it does not turn a failed original command into a success.

[SHA256SUMS](SHA256SUMS) covers every shipped file in this directory except itself. Original records in [real/provenance](real/provenance/) retain cluster paths for audit; [real/records.json](real/records.json) maps them to local files, and `evidence` is relative to `real/evidence/`. Original provenance includes identifying cluster paths: review that metadata separately if submitting double-blind. An exact replay of empirical quantities is **not** a proof of a privacy theorem or a claim that a previous manuscript table is reproduced.

## Artifact Appendix

This is the editable PETS artifact appendix, embedded in the README as allowed by the [PETS artifact instructions](https://petsymposium.org/artifacts.php). The proposed goal is to request all three badges. The boxes intentionally remain unchecked: the author checklist at the end records the remaining release gates, and a badge is awarded by the artifact committee, not by checking a box here.

Paper title: **Differentially private kernel learning with noisy stochastic gradient descent**

Authors: David Park, Bonwoo Lee, and Cheolwoo Park

Requested Badge(s):
  - [.] **Available**
  - [.] **Functional**
  - [.] **Reproduced**

### Description

This artifact accompanies the paper named above. It contains the code and archived inputs/results for the paper's synthetic and real-data experiments, private hyperparameter-tuning tables, comparison figures, and scaling experiments. This README is the one entry point: §1 replays packaged numerical results and plots; §2 provides the folder → data → feature maps → parameters → learning commands. The code and result map above points from each paper result to its files.

**License scope.** The root [`LICENSE`](LICENSE) is MIT for project-authored code and documentation covered by its copyright notice. It does not grant rights to third-party datasets, third-party code, or data-derived materials; those remain subject to their own terms and attribution requirements.

### Security/Privacy Issues and Ethical Concerns

The replay and smoke-test commands need no credentials, cloud accounts, network access, or privileged operations. Full real-data training reads benchmark files supplied by the user; raw real-data files are not included. The release does include derived feature/result arrays and provenance records. The included paths and logs have had the author's absolute home/workspace prefix replaced with a placeholder; this does not alter the numerical arrays or their recorded data/grid hashes. Users must follow the original terms of each external dataset. UCI lists [Bank Marketing (dataset 222)](https://archive.ics.uci.edu/dataset/222/bank%2Bmarketing) and [SUSY (dataset 279)](https://archive.ics.uci.edu/dataset/279/susy) under CC BY 4.0; cite their UCI records when using them. UCI's [Gas Sensor Drift (dataset 224)](https://archive.ics.uci.edu/dataset/224/gas%2Bsensor%2Barray%2Bdrift%2Bdataset) record lists CC BY 4.0 but its description also states research-only/noncommercial use, so this artifact does not bundle the raw data and users should verify the terms with the source before redistributing related data. DELVE's [Pumadyn page](https://www.cs.toronto.edu/~delve/data/pumadyn/desc.html) describes simulated data but does not state a license; raw Pumadyn files are not bundled. The MIT license above is not a substitute for those dataset terms.

### Basic Requirements

#### Hardware Requirements

- **Offline replay and smoke tests:** a standard CPU machine; no GPU is needed. The release directory is approximately 381 MB before generated outputs.
- **Full learning runs:** use the resources recorded for the corresponding work ID and the original training environment. Full experiments were run on CUDA devices, but this release does not yet record exact GPU model/VRAM, CPU model/core count, or host memory. Add these specifications from the authors' run records before requesting the Reproduced badge. Reviewers can first run the included tiny CPU smoke tests and offline replay.

#### Software Requirements

- Offline replay: Python 3.11 or 3.12 and the pinned packages in `requirements-replay.txt`.
- Full training: the recorded `test` Conda environment in `training/recorded_environment.txt`, including PyTorch 2.4.1, NumPy 2.3.1, OpenDP 0.16.0, Zarr 3.4.1, and Matplotlib 3.10.8. The original experiments used a Linux CUDA cluster; the exact Linux distribution and CUDA driver/runtime combination still need to be added from the run environment before submission.
- No VM image or Dockerfile is currently included. A VM is a complete virtual computer image; this single-node Python workflow does not inherently need one. PETS asks for a reproducible build environment, which may be a Dockerfile or installation script. A pinned Conda setup script is the smallest appropriate addition here; use a VM only if reviewers must reproduce a multi-node system or fixed OS image.

#### Estimated Time and Storage Consumption

- Download/unpack: approximately 381 MB; allow at least 1 GB for offline outputs.
- The checksum/numerical smoke and tiny CPU fit smoke each take under one minute on the authoring machine. The table/plot commands are in §1; measure their wall time on the final review environment and add it here before submission.
- Full training is research-scale and can require CUDA, substantial storage, and hours or longer depending on work ID. Exact per-experiment runtime and peak-disk estimates are not yet documented; add them before selecting Functional or Reproduced.

### Environment

#### Accessibility

The artifact is published at the root of the dedicated public repository [`David-D-Park/DP-Kernel-Learning-with-Noisy-SGD-Artifact`](https://github.com/David-D-Park/DP-Kernel-Learning-with-Noisy-SGD-Artifact). The original research repository remains separate. Reviewers can clone this artifact repository without sign-in; use its pinned commit URL in HotCRP after the authors confirm the release contents and rights.

#### Set Up the Environment

For the offline path, follow the Python virtual-environment commands in §1. They install pinned packages and do not download datasets. For full fitting, use the recorded training environment and the stage commands in §2. Synthetic experiments use included observations or regenerate data as documented. Real-data preprocessing needs original benchmark files at a user-provided path; those files are external and subject to their own terms. No VM is needed for offline replay. Before claiming full Functional readiness, add and test one environment setup script for training dependencies and document how reviewers can obtain each required public dataset.

#### Testing the Environment

From the repository root, run:

```bash
python reproduce.py smoke
python tests/smoke_opendp.py
python tests/smoke_fit.py
```

Expected: the first command reports `PASS: offline artifact smoke`; the second reports a successful tiny OpenDP run; the third reports successful holdout-scoring checks, fixed-size minibatch checks for batch sizes 1, 4, and 16, and tiny CPU fits for both scaling algorithms. The first and third commands have passed in the authoring environment. Run the OpenDP smoke from a clean environment before submission.

### Artifact Evaluation

#### Main Results and Claims

1. **Private tuning tables:** the packaged runwise scores plus OpenDP driver generate the ε=10 and ε=1 means and Monte Carlo intervals. Run `python reproduce.py tables --out ../tables`.
2. **Synthetic and real-data comparisons:** paired validation/test arrays generate the comparison curves. Run `python reproduce.py plots --out ../figures`; the figure input maps identify each curve's source.
3. **Scaling behavior:** the packaged Figure 10 data and renderer generate the displayed 256–8,192 sample-size view. The SGD portions were refit with without-replacement minibatches; the full grid and intervals are documented in `scaling/`.
4. **Algorithmic and theoretical contributions:** the code exercises clipped random-feature noisy-SGD procedures and supports the empirical claims. Mathematical proofs and theorem verification are in the manuscript and are not machine-checked by this artifact.

#### Experiments

- **Quick functionality check (CPU, under one minute):** run the three commands under “Testing the Environment.” This checks checksums, saved-result calculations, OpenDP API use, holdout scoring, minibatch sampling, and small fits. It is not full paper-scale retraining.
- **Private tables (offline):** run `python reproduce.py tables --out ../tables`. It performs private selection on packaged trained validation/test arrays and writes CSV outputs. The exact input-file map is `real/records.json`.
- **Comparison and scaling plots (offline replay):** run `python reproduce.py plots --out ../figures`. This consumes packaged arrays/records; it does not refit the main comparison methods.
- **Full synthetic learning:** use the synthetic exp20 command sequence in §2, changing the work ID to `synthetic_exp40` or `synthetic_exp41`. `step data --saved` uses the packaged observations; `step data` makes a new realization.
- **Full real-data learning:** use the real-data sequence in §2 with the correct raw files and work ID. Full raw datasets and full Zarr feature stores are not bundled; this path requires the researcher to obtain those inputs and may need the original cluster or comparable CUDA resources.
- **Figure 10 SGD refit:** from `scaling/source/`, run the `calibrate-wor` and `sgd-wor --reps 30` commands in §2. This is a compute-intensive refit, distinct from plotting packaged Figure 10 data.

Before applying for Functional or Reproduced, add realistic duration/storage estimates for each long experiment and confirm reviewers can access the external datasets. For Reproduced, map each main quantitative claim to its command, inputs, and expected value, then independently compare results; PETS gives within-5% quantitative agreement or a justified qualitative match as a rule of thumb.

### Limitations

The offline path replays results from packaged data and score arrays; it does not retrain every real-data result. Original real raw datasets and full Zarr feature stores are external. Fresh synthetic data, randomized feature maps, OpenDP randomness, different libraries, or different hardware may change fit bytes and Monte Carlo tables. The exact Figure 10 SGD results require the separate refit commands. The artifact does not machine-check mathematical proofs. A portable full-training environment installer, exact full-run hardware specifications, and per-experiment full-run time/storage estimates remain author actions.

### Notes on Reusability

The staged pipeline separates experiment settings/folder creation, data generation or preprocessing, feature-map construction, parameter/noise generation, learning, and result analysis. Researchers can substitute datasets or map families by editing the recorded work configuration and using a fresh scratch directory per work ID. Keep historical snapshots, current fitted arrays, and new reruns in separate directories so grids and provenance are not mixed.

### Author Checklist Before Selecting Badges

- **Available:** confirm the project-code license is authorized by its rights holders, third-party terms are documented, every artifact component is publicly accessible from the submitted link, and any required anonymization is complete.
- **Functional:** provide a clean environment installer (Conda script or Dockerfile), verify the documented quick test from a fresh install, and ensure each pipeline stage is exercisable on included or publicly obtainable data.
- **Reproduced:** map each main quantitative claim to exact commands, input files, and expected results; have an independent clean run verify those claims and record deviations and full-run resource costs.

#### License in Plain English

A license is the legal permission notice that says whether others may copy, modify, redistribute, or commercially use covered code. This repository has a root MIT license; it applies only to project-authored code/documentation within its stated scope. It does not override third-party code or dataset terms. Confirm that the project-code rights holders authorize MIT distribution, and keep the external dataset citations and restrictions above. PETS requires a license for Available but permits restrictive licenses too. See [Choose a License](https://choosealicense.com/) and PETS's [artifact FAQ](https://petsymposium.org/artifacts.php).

#### VM in Plain English

A virtual machine (VM) is a packaged virtual computer with its own operating system and configured software. It is optional here, not a badge by itself. PETS says Docker suffices for most artifacts and VMs are more useful for multi-node systems. This project can use a pinned environment setup script or Dockerfile instead of a VM. The current package has pinned replay dependencies but not yet a portable full-training installer.
