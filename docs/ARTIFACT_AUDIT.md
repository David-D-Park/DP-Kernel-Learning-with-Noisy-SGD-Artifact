# Artifact audit (working review; 2026-12-04)

## Scope and snapshot

This is a local review of `David-D-Park/DP-Kernel-Learning-with-Noisy-SGD-Artifact`, not a badge decision. The public `main` snapshot audited from a clean clone was `5ed9820b2764b3daec4c7a91ff8400f436077a7ffc46e151c41cfa056a39d457` (2026-12-04). The local review branch is `codex/pets-artifact-readiness-audit`, based on local `6dbcb88f4877678527905148518fe3615a81de546ee4e7b9d49e9e84e6f8869d`; preserve its pre-existing README, checksum, and provenance edits. No full model refit was launched and no commit or push was made.

The audit follows the current [PoPETs artifact badge criteria](https://petsymposium.org/artifacts.php) and [required artifact appendix template](https://petsymposium.org/files/ARTIFACT-APPENDIX.md). Artifact reviewers decide badges; this document records evidence and gaps.

## Bottom line

- **Available:** promising, subject to confirming the public link, license coverage, and relevance for every distributed component. The repository is public and has an MIT license for project-authored code; that license does not relicense third-party datasets. The raw real datasets are not bundled, but derived arrays and table inputs are. Check the external terms and artifact appendix before requesting the badge.
- **Functional:** the portable offline replay is small and exercises saved results. The public snapshot failed its one-command entry point because the README digest in `SHA256SUMS` was stale; this working tree now repairs that digest and its one-command replay passes. A lightweight environment also cannot run the separate fit smoke test because PyTorch is not installed. A training lock/container and portable access to full feature stores/raw data are absent. Merge the reviewed fix and verify the public CI before proposing Functional.
- **Reproduced:** not yet defensible for every paper claim. Table replay, stored synthetic curves, Figure 9 timing records, and the Figure 10 plot can be checked from packaged files, but Figure 2–8 individual sweeps are not all regenerated as paper panels; the current synthetic fitted arrays use extended grids; Figure 10's selected 30-repetition description conflicts with the supplied manuscript candidate's repetition text; and Table 4/5 prose/caption do not match the packaged validation-selection/runwise-interval procedure. Resolve these before claiming the whole paper was reproduced.

The author has selected **30 repetitions for Figure 10** and the **manuscript-described synthetic hyperparameter grid**. These decisions are recorded, not silently substituted into existing data: current synthetic fits remain on their extended grids. No manuscript-grid refit has been run.

## Reproducibility evidence

Logs are in [`audit/evidence/public-5ed9820/`](audit/evidence/public-5ed9820/). The clean public clone used Python 3.12.16, NumPy 2.3.1, matplotlib 3.10.8 and OpenDP 0.16.0 in a fresh venv; `pip check` found no broken requirements. The host was macOS 26.6.2, Apple M1 Max, arm64, 64 GB RAM. This is a replay host specification, not the authors' training hardware.

| Check on the clean public snapshot | Result | Evidence / interpretation |
|---|---|---|
| `./reproduce.sh <output>` and `python reproduce.py smoke` | **Fail** | `full-entrypoint.log`, `smoke.log`: checksum mismatch for `README.md`; expected SHA did not match the public README bytes. This is a packaging blocker, not a numerical failure. |
| `python reproduce.py tables --out <output>` | **Pass** | `tables.log`: 168 cells, 16,800,000 run-matched saved-winner test lookups. Checksums were bypassed only for this diagnostic direct call. |
| `python tests/smoke_opendp.py` | **Pass** | `opendp-smoke.log`: 32 fresh OpenDP calls on two validation vectors; matched-run test lookup checked. |
| `python reproduce.py plots --out <output>` | **Pass** | `plots.log`: 210 synthetic validation-selected points, 55 scaling method/size intervals, 7 runtime rows; six grouped-comparison PDFs/JPGs plus Figure 10 PDF/PNG and runtime PNG emitted. Eight raster figures decode successfully. |
| `python -m compileall -q .` | **Pass** | `compileall.log`: all 66 tracked Python sources compile in Python 3.12.16. |
| `python -m pip check` | **Pass** | `dependency-check.log`: no broken top-level replay requirements. Local cache path redacted from the transcript. |
| Working-tree `./reproduce.sh <output>` after README digest correction | **Pass** | `working-tree-replay.log`: 880 checksums; 16.8M saved table lookups; 210 synthetic points; 55 Figure 10 intervals; 7 runtime rows; fresh OpenDP smoke; final success line. |
| Visual/image QA of replay outputs | **Pass** | Eight PNG/JPG outputs decoded; inspected Figure 10 and synthetic grouped comparison for legibility/clipping. |
| `python tests/smoke_fit.py` in replay-only venv | **Blocked** | `fit-smoke-missing-torch.log`: `ModuleNotFoundError: torch`. Do not install a large training stack or launch fits as part of the lightweight test. |
| Full paper-grid synthetic refit / full real-data refit | **Not run** | Requires training environment, substantial compute, and/or external raw datasets and feature stores. |

The public `main` check above is a clean-clone result; the working-tree pass is a separate local check. The public remote still needs the reviewed fix before the current CI result can be replaced. A passing replay does not certify the full training pipeline or exact manuscript identity.

## Main risks to the badges

1. **Stale release integrity metadata.** The public README changed without regenerating its SHA entry, so the scripted entry point halts before any claim checks.
2. **Training reproducibility is not turnkey.** The lightweight replay environment is pinned; the training environment is only an inventory of a CUDA/Conda environment, not a portable lock or image. Raw real data and full Zarr stores are external.
3. **Claim-to-command coverage is incomplete.** Grouped replay plots are not the same as regenerating every parameter-sweep panel. `CLAIM_MATRIX.md` lists the panel-level scope and unknowns.
4. **Synthetic grids differ.** Shipped synthetic fit arrays use expanded epoch, step-size and ridge axes. The author-approved target is the manuscript grid listed in `DECISIONS_REQUIRED.md`; new fits are required before claiming that grid.
5. **Figure 10 wording/data provenance needs reconciling.** The author selected 30 repetitions. The source checks and plot use 30 records per method/size, with archived and newly generated sources mixed for some baselines; the candidate manuscript text has inconsistent repetition wording. Update the manuscript or state the discrepancy.
6. **Table 4/5 calculation description is unresolved.** Packaged implementation selects each run's index on validation and reads the matching test score; its CI is runwise Monte Carlo. The supplied manuscript candidate describes a minimum test error and pooled interval. Do not claim exact historical procedure until author/editorial wording is reconciled.
7. **Dataset terms.** MIT applies to authored code only. UCI Banknote Authentication is not Bank Marketing; confirm each external dataset's terms and attribution. The Gas Sensor Drift listing says research use and excludes commercial use; consult the dataset source before redistributing data-derived materials. The Pumadyn page reviewed does not state a clear license.

## Recommended submission posture

First request **Available** only after the appendix is complete and dataset/license caveats are accurate. Request **Functional** only after the public one-command replay passes on a clean checkout and the appendix truthfully labels the training smoke/refit requirements. Request **Reproduced** only for the claims actually covered by passing commands; either add paper-grid synthetic results and panel-level reproductions, or scope the claim and limitations explicitly. Do not state that any badge is guaranteed.

## Preserved author decisions

- Figure 10 repetition count: **30** per method and sample size, as selected by the author. The six displayed sizes are `256, 512, 1024, 2048, 4096, 8192`; the study CSV holds 11 sizes from `2^5` through `2^15`.
- Synthetic fitting target: the manuscript grid, not the later extended grid. The 20/40/41 saved arrays have not been changed by this decision and remain labeled extended-grid results until refitting.
