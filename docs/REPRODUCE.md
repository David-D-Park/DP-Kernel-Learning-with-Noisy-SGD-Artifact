# Reproduction guide and exact command map

This guide separates deterministic replay of packaged outputs from training/refitting. Replay is the supported quick check; full training has external inputs and a non-portable recorded environment.

## 1. Clone, install, and run the quick replay

Requirements: Bash and Python 3.12. The lightweight replay pins NumPy 2.3.1, matplotlib 3.10.8 and OpenDP 0.16.0 in `requirements-replay.txt`. No GPU, cloud credential, raw real dataset, or network is needed after installation.

```bash
git clone https://github.com/David-D-Park/DP-Kernel-Learning-with-Noisy-SGD-Artifact.git
cd DP-Kernel-Learning-with-Noisy-SGD-Artifact
python3.12 -m venv /tmp/dp-kernel-artifact-venv
source /tmp/dp-kernel-artifact-venv/bin/activate
python -m pip install --disable-pip-version-check -r requirements-replay.txt
./reproduce.sh /tmp/dp-kernel-artifact-output
```

Expected: checksum/pair/grid checks pass, table lookups total 16,800,000, the 32-call fresh OpenDP smoke passes, plots are written outside the repository, and the script ends with its success message. A fresh installation takes additional time. The captured local replay completed in approximately 37 seconds after setup on macOS 26.6.2 / Apple M1 Max / 64 GB / arm64; other hosts will differ.

## 2. Separate, directly runnable checks

```bash
python reproduce.py smoke
python tests/smoke_opendp.py
python reproduce.py tables --out /tmp/table-replay
python reproduce.py synthetic
python reproduce.py scaling
python reproduce.py runtime --out /tmp/runtime-replay
python reproduce.py plots --out /tmp/plots-replay
python -m compileall -q .
python -m pip check
```

Expected: `smoke` verifies integrity, tables, synthetic curves, scaling values, runtime and a small opposite-validation-ranking fixture. `smoke_opendp.py` draws fresh indices from OpenDP and is stochastic. `tables` deterministically replays the 10,000 saved winner indices for each of 10 fitted runs for each cell; it does not fit models or generate new winners. `plots` writes grouped comparisons, Figure 10 and runtime outputs to the requested directory. Image bytes may differ by host/fonts; compare plotted numbers and curves. `compileall` and `pip check` are environment checks, not algorithm tests.

The separate fit smoke is:

```bash
python tests/smoke_fit.py
```

It requires a CPU-compatible PyTorch installation from the training environment. It checks raw-score classification argmax, bounded regression scoring, b=1/4/16 fixed-size sampling, and tiny CPU fits for the two scaling algorithms. The supplied replay-only venv does not include PyTorch, so this check was blocked there. Do not infer a full-trainer pass from the OpenDP/replay smoke.

## 3. Paper result commands and limitations

| Output | Command | Inputs and interpretation |
|---|---|---|
| Table 4/5 ε=1,10 CSV replay | `python reproduce.py tables --out /tmp/table-replay` | `real/records.json`, each paired val/test array, saved grid, and `real/provenance/winners-168-100000.npz`. This replays saved OpenDP winner IDs (10,000 per fitted run × 10 runs); no refit/fresh RNM. |
| New stochastic private selection | `python reproduce.py fresh-rnm --out /tmp/fresh-rnm --draws 10000` | Same score surfaces, fresh OpenDP randomness; 16.8 million calls at default. Results need statistical comparison, not byte comparison. |
| Synthetic grouped curves | `python reproduce.py synthetic` or `python reproduce.py plots --out /tmp/plots-replay` | Current packaged experiment 20/40/41 arrays; 14 method pairs per experiment. The current arrays use extended grids, not the author-selected manuscript grid. |
| Grouped synthetic/Pumadyn/classification plots | `python reproduce.py plots --out /tmp/plots-replay` | Runs validation-based group selection, not the private Table 4/5 mechanism. Outputs six grouped PDF/JPG panels plus `curve_points.json`. |
| Figure 9-style runtime | `python reproduce.py runtime --out /tmp/runtime-replay` | Selects η/G by validation from stored CPU timing records; not a new benchmark. |
| Figure 10 values and plot | `python reproduce.py scaling`; for rendering use `python reproduce.py plots --out /tmp/plots-replay` | Verifies all 55 intervals across 11 sample sizes; renders the six-size view at 256–8192. Author-selected repetition count is 30. The released sources mix archived baseline trials with recorded/refit trials; only Alg. 1/2 were additionally refit using without-replacement fixed-size minibatches. |

### Figure 10 training source and exact settings

The training source is under `scaling/source/`. It has 11 sizes `2^5,…,2^15`; the manuscript-style renderer uses the six sizes `2^8,…,2^13`. The exact study axes in `figure10_grid_study.py` are:

```text
cM = [.25, .5, .75, 1, 1.5, 2, 3]
cb = [.25, .5, .75, 1, 1.5, 2, 3]
cT = [.5, 1, 2, 3, 4, 6, 8, 12, 16]
eta = [.001, .003, .006, .01, .02, .03, .05, .1, .2]
G = [.5, 1, 1.5, 2, 3, 4]
lambda = unique(25 log-spaced values in [.01, 100] plus [.03, .1, .3, 1, 3, 10, 30])
```

The source stores calibration per method and uses fixed-size sampling without replacement for Alg. 1/2. To regenerate those two curves from scratch, in a CUDA-enabled training environment and a new isolated output directory:

```bash
cd scaling/source
python figure10_grid_study.py calibrate-wor --out /scratch/figure10
python figure10_grid_study.py sgd-wor --out /scratch/figure10 --reps 30
```

`--reps 30` means repetition IDs 0–29 (the parser's upper bound is exclusive). This does not refit the archived non-SGD baselines. The author’s selected 30-repetition target is distinct from inconsistent repetition wording in the supplied manuscript candidate; update/confirm the camera-ready paper’s caption/body. Figure 10 refit is not required for deterministic replay of the shipped plot.

## 4. Synthetic manuscript-grid reproduction

The author selected the manuscript-described grid, not the expanded axes currently stored with synthetic fitted arrays. The target grid is recorded in `CLAIM_MATRIX.md`. Existing `python reproduce.py synthetic` and `plots` commands reproduce the packaged extended-grid curves only; they are not a result on the target grid.

Per experiment, inspect `synthetic/exp20|exp40|exp41/manifest.json` and `training/README.md`. The source pipeline is folder/settings → synthetic observations → feature maps → parameters/noise → learning. The original source commands include:

```bash
# Example generator invocation; run from the matching experiment source folder.
python synthetic_data_generation.py --exp 20 --num 10

# Example RFF construction; other feature-map types are separate runs.
python feature_map_generation.py --exp_num 20 --feature_map_type "Random Fourier Features" \
  --random_seed 153 --loading_data_type numpy --threshold_list 0.01,0.05,0.1,0.5

# Inspect/prepare the saved learning stages (use the exact per-method manifest).
python training/paper_commands.py synthetic_exp20 jobs
python training/stage_fit.py synthetic_exp20 parameters
python training/paper_commands.py synthetic_exp20 learn Noisy_SGD-MSE
```

The last commands print/prepare the recorded stage; they do not substitute a different grid automatically. Before a full manuscript-grid refit, verify each parameter generator consumes the selected axes and emits matching result shapes, then run each experiment/method in isolated scratch space. Exp. 20 fresh data generation was not byte-identical to the archived realization; use packaged `generated_data` when exact input identity is required. Full refits need the recorded training stack and can be expensive. This audit has not launched them.

## 5. Full real-data training

Real fits use work-specific copies under `real/inputs/`; full raw benchmark files and full feature Zarr stores are external. `training/README.md` explains expected layouts and stage helpers. The recorded Conda environment is named `test`, but `training/recorded_environment.txt` is an environment inventory, not a portable locked environment. Do not run the historical queue drivers as portable commands. Obtain the data under their terms, use new isolated destinations, and compare source/grid/checkpoint hashes before interpreting a refit as equivalent.
