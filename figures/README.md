# Which images should I use?

- [as_printed/](as_printed/) contains the 13 plots embedded in the revised manuscript, numbered by figure and panel. Use these to identify exactly what was submitted. For commands, inputs and the distinction between extracted and recomputed plots, see the [submission guide](../README.md).
- `replayed/main_methods/` and `replayed/all_methods/`: panels rendered from the packaged synthetic pairs and the current 84 real-data pairs. `replayed/curve_points.json` lists every underlying NPY pair, grid and selected coordinate. See the synthetic/real distinction in the main README. These are **not** private-tuning curves.
- `replayed/runtime/`: a fresh rendering at the paper's M=500, T=136, with the seven exact selected rows. The pilot times are shared across 54 simultaneously evaluated η/G configurations. Do not quote them as isolated run times.
- `../scaling/paper/figure10_256_8192.pdf`: the preserved paper-style, six-size Figure 10 with without-replacement SGD and unchanged baseline trials. `replayed/scaling/paper/` contains the new rendering of the same numeric intervals.
- `synthetic/`: the previously exported grouped synthetic panel, before this packaging.
- `restored_original_grid/`: the five figures previously restored for the paper. They are supplied unchanged; the current arrays and validation-only analysis are **not** evidence of an exact reconstruction of these older pixels or their original input selection.

For plot auditing, `python reproduce.py plots --out ../new-figures` writes a new tree and does not overwrite a reference figure. Different plotting libraries, fonts or PDF timestamps can change image bytes without changing the plotted values.
