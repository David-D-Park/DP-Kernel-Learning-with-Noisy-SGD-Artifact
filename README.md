# DP Kernel Learning with Noisy SGD — Reproducibility Artifact

![Automated replay check](https://github.com/David-D-Park/DP-Kernel-Learning-with-Noisy-SGD-Artifact/actions/workflows/reproduce.yml/badge.svg)

This repository packages the paper’s result arrays, experiment code, and replay tools. Start with the **offline replay** below. It verifies the package and regenerates the private-tuning CSVs and plots on CPU; no GPU, raw-data download, or network access is required after dependencies are installed.

> **Scope:** offline replay is not a full retraining of every experiment. It recomputes reported quantities from the archived fitted arrays and recorded private-selection draws. Full refitting is documented separately and requires external real-data inputs and substantial compute. Do not describe replay alone as a fresh end-to-end training run.

## Reproduce the packaged results

Requirements: Python 3.12 and Bash. From the repository root, create a clean environment and run the single entry point:

```bash
python3.12 -m venv /tmp/dp-kernel-artifact-venv
source /tmp/dp-kernel-artifact-venv/bin/activate
python -m pip install -r requirements-replay.txt
./reproduce.sh /tmp/dp-kernel-artifact-results
```

The script stops on the first error and refuses to write inside the artifact or overwrite a nonempty output directory. It runs checksum/numerical verification, a fresh small OpenDP test, then writes:

| Output | Reproduces | Inputs / reference |
|---|---|---|
| `tables/epsilon1_replayed.csv`, `tables/epsilon10_replayed.csv` | Private-tuning means and Monte Carlo intervals | [Paired validation/test arrays, grids, and winner-index records](real/records.json); expected CSVs are in [real/reported](real/reported/). |
| `plots/main_methods/`, `plots/all_methods/` | Grouped synthetic and real-data comparisons | [Curve input map](figures/replayed/curve_points.json), packaged arrays, and saved grids. |
| `plots/scaling/paper/` | Figure 10 paper-range view (n = 256–8192) | [Recorded intervals](scaling/paper/intervals.csv) and [renderer](scaling/plot_figure10_paper.py). |
| `plots/runtime/` | Figure 9-style runtime/performance summary | Packaged CPU timing grid in `runtime/`. |

The script prints `PASS` for each completed check. Output is written outside the repository so the frozen inputs stay unchanged. To run checks individually, see [`tests/README.md`](tests/README.md). The archived paper panels are in [`figures/as_printed/`](figures/as_printed/); regenerated panels are separate so they cannot be mistaken for the original images. For the full figure-to-input map, see [`figures/README.md`](figures/README.md).

The GitHub Actions badge above reports whether this offline replay passed on a clean Ubuntu/Python environment. It is a project CI status—not the PETS Reproduced badge.

### What “reproduced” means here

- `reproduce.py smoke` verifies all listed SHA-256 hashes, array/grid compatibility and finiteness, the two reported CSVs, validation-only selections, synthetic summaries, Figure 10 intervals, and the runtime grid. The table CSVs replay the **recorded OpenDP winner indices** (10,000 selections for each of 10 fitted runs); they are not new random selections.
- `tests/smoke_opendp.py` makes fresh calls to OpenDP 0.16.0. For a new, stochastic 10,000-draw-per-run table, run `python reproduce.py fresh-rnm --out /path/to/new-output --draws 10000`. A fresh CSV need not match the recorded one exactly; compare its Monte Carlo estimates and intervals.
- `reproduce.py plots --out /path/to/plots` regenerates descriptive figures from the packaged score arrays. It does not fit all methods again.
- Figure 10's archived plot includes 30 trials per method/sample size. Only the two noisy-SGD curves were additionally refit with without-replacement minibatches; the other method trials are archived inputs. To rerun those SGD trials on a GPU, run from the repository root:

  ```bash
  mkdir -p /tmp/figure10-rerun
  cd scaling/source
  python figure10_grid_study.py calibrate-wor --out /tmp/figure10-rerun
  python figure10_grid_study.py sgd-wor --out /tmp/figure10-rerun --reps 30
  ```

  See [`figure10_grid_study.py`](scaling/source/figure10_grid_study.py) for the saved grid, seed rules, and sampling implementation.

**Paper consistency gate:** before requesting a Reproduced badge, compare the generated CSVs and plots against the exact manuscript PDF being submitted. This package verifies its own archived outputs; it does not assert that every earlier manuscript/table version is numerically identical. Record and resolve any discrepancy rather than treating a successful checksum test as proof of manuscript agreement. PETS awards badges after artifact evaluation. See the [PETS artifact criteria](https://petsymposium.org/artifacts.php).

## Full refitting (optional; not the quick replay)

The staged pipeline is `experiments_generation.py` → data preparation/generation → feature-map generation → parameter/noise generation → learning. Exact work-ID settings and recorded commands are preserved in [`training/README.md`](training/README.md), [`training/paper_commands.py`](training/paper_commands.py), [`training/stage_fit.py`](training/stage_fit.py), and each experiment’s `manifest.json` or evidence record. Use a **new scratch directory per work ID**. The command printer shows commands; it does not submit jobs.

- Synthetic observations and source are packaged. `step data --saved` uses the archived observations; `step data` draws a new realization and is not expected to be byte-identical.
- Full real-data refits require the benchmark files and, for `stage_fit.py`, the original feature stores. Raw datasets and full Zarr feature stores are not included. Data links and known license caveats are listed below.
- Training used the recorded environment in [`training/recorded_environment.txt`](training/recorded_environment.txt). Full runs may require CUDA and experiment-scale disk/time; this artifact does not provide a one-command full retraining of all grids.
- Do not run the legacy `parameter_analyze.py` for the packaged mixed-grid results. Use `reproduce.py` and its input maps; the legacy analyzer assumes common axes and can reject valid experiment-specific grids.

## Package and data terms

The tracked artifact is approximately **381 MB**; a full Git checkout including history is approximately **622 MB**. [`SHA256SUMS`](SHA256SUMS) covers every shipped file except itself; the first replay command checks it. The root [`LICENSE`](LICENSE) is MIT for project-authored material covered by its notice only. It does not grant rights to third-party software or datasets.

Raw benchmark files are not bundled. Obtain them from their source and follow the source terms: [Bank](https://archive.ics.uci.edu/dataset/222/bank%2Bmarketing), [SUSY](https://archive.ics.uci.edu/dataset/279/susy), [Gas Sensor Drift](https://archive.ics.uci.edu/dataset/224/gas%2Bsensor%2Barray%2Bdrift%2Bdataset), and [Pumadyn](https://www.cs.toronto.edu/~delve/data/pumadyn/desc.html). The Gas record includes licensing language that should be checked with UCI before redistribution; the Pumadyn page does not state an explicit license. Derived arrays and provenance are included, so review them under the applicable data terms before redistribution or double-blind submission.

## PETS artifact metadata

- Paper: *Differentially Private Kernel Learning with Noisy Stochastic Gradient Descent*
- Authors: David Park, Bonwoo Lee, and Cheolwoo Park
- Requested badges: [x] Available · [x] Functional · [x] Reproduced
- Repository: [`David-D-Park/DP-Kernel-Learning-with-Noisy-SGD-Artifact`](https://github.com/David-D-Park/DP-Kernel-Learning-with-Noisy-SGD-Artifact)

The checkboxes indicate requested badges, not awards. The committee makes the final badge decision.
