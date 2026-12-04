# Paper claim-to-artifact matrix

Statuses distinguish “reference image exists” from “replay command regenerates the paper result.” Figure/table numbering should be checked against the final accepted PDF before submission.

| Claim / item | Packaged support and command | What a reviewer gets | Status / caveat |
|---|---|---|---|
| Figure 1 | `figures/as_printed/figure_01.png` | Extracted reference panel | Reference only; no independent renderer identified. |
| Figure 2a–b, projection-dimension sweeps | `figures/as_printed/figure_02a.png`, `figure_02b.png`; grouped replay via `python reproduce.py plots --out OUT` | Grouped validation-selected curves from saved experiment arrays/grids | Partial: grouped comparison is not a per-panel refit or exact sweep reconstruction. |
| Figure 2c, clipping sweep | `figures/as_printed/figure_02c.png`; grouped replay command above | Saved-array grouped comparison | Partial: no dedicated sweep command/result audit identified. |
| Figure 3a–b, epoch/clipping sweeps | `figures/as_printed/figure_03a.png`, `figure_03b.png`; grouped replay command above | Saved-array grouped comparison | Partial: no dedicated sweep command/result audit identified. |
| Figures 4–8, utility comparisons | `figures/as_printed/figure_04.png` … `figure_08.png`; `python reproduce.py plots --out OUT` | Main-method/all-method grouped comparisons for synthetic, Pumadyn and classification groups | Partial: regenerated grouped plots are not verified byte/axis-level re-creations of each manuscript panel. See `figures/README.md`. |
| Figure 9, runtime and error scaling with batch | `runtime/Noisy_SGD_runtime_T_grid_exp38_MSE_cpu.csv.gz`; `python reproduce.py runtime --out OUT` or `plots` | Seven batch-size rows selected by validation from 54 η/G settings; regenerated PNG and CSV | Replay of stored timing records passes; not a fresh timing benchmark, and records are grouped CPU measurements. |
| Figure 10, sample-size scaling | `scaling/paper/intervals.csv`, `scaling/plot_inputs.tar.gz`; `python reproduce.py scaling` verifies values, `python reproduce.py plots --out OUT` renders the paper-size view | 55 method/size interval rows over 11 sizes; paper view is six sizes 256–8192 | 30 repetitions are author-selected and verified by the renderer. Some baseline trials are archived and only Alg. 1/2 were additionally refit with fixed-size without-replacement sampling. Candidate manuscript caption/body repetition count differs; reconcile paper text. This is not a single uniform fresh refit. |
| Synthetic manuscript grid (Table 1 parameters; Figs 2–8 where synthetic) | Per-experiment settings/arrays in `synthetic/exp20`, `exp40`, `exp41`; `python reproduce.py synthetic` or `plots` | Current saved grids and 210 validation-selected curve points | **Does not support the manuscript-described grid yet.** Shipped fit arrays use expanded grids (12 epoch values, 10 step sizes, 65 ridge values). Author selected the manuscript grid as the target; new fits are pending. |
| Table 2 | No unambiguous table-to-command mapping established during this audit | None asserted | Not audited; inspect final manuscript and map it before claiming reproduction. |
| Table 4/5, private tuning at ε=1,10 | `python reproduce.py tables --out OUT`; `python tests/smoke_opendp.py`; arrays and grid map in `real/records.json` | 168 rows/cells from 84 val/test pairs; 10 training runs × 10,000 saved winner indices per run/cell; matched test lookups | Packaged values replay against package CSV/provenance. Text mismatch: code selects on validation and then reads matched test; candidate paper says “minimum test error.” Code reports runwise MC half-width; candidate caption describes pooled 100,000-selection interval. Match to artifact CSV is not proof of historical manuscript procedure. |
| Theorem/rate claims | Manuscript proofs; Figure 10 code/trials support numerical illustration | Code verifies empirical pipeline only | Mathematical proof is not machine-checked; do not imply replay proves theorem. |

## Synthetic grid comparison

Author-selected target from the manuscript description:

- `E=T/n`: `{0.1, 0.3, 1, 3, 10, 20}`
- projection dimension `M`: `{5, 10, 25, 50, 75, 100, 500, 1000, 1500, 2000}`
- step size `η`: `{0.0003, 0.001, 0.003, 0.01, 0.03}`
- clipping `G`: `{0.05, 0.1, 0.25}`
- Nyström feature parameter `m`: `{0.01, 0.05, 0.1, 0.5}`
- ridge `λ`: 33 logarithmically spaced values in `[10^-2, 10^1]`.

The packaged synthetic files instead describe an expanded grid: 12 epoch values, 10 step sizes, and 65 ridge values. Do not relabel those arrays or the current plots as manuscript-grid results. See `DECISIONS_REQUIRED.md` before launching any refit.
