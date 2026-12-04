# Author decisions and remaining approvals

## Already decided by the author

1. **Figure 10 repetitions: 30.** Use 30 repetition IDs (0–29) for each method and sample size in the declared Figure 10 study. The current plot code checks this count. The supplied manuscript candidate has inconsistent repetition wording; update or confirm its body and caption before submission.
2. **Synthetic results: manuscript-described grid.** Target the grid in `CLAIM_MATRIX.md`, not the extended axes attached to the current synthetic fit files. Existing arrays remain extended-grid outputs until new compatible fits and evidence are generated.

These are settings decisions, not approval to spend cluster/GPU time. The full manuscript-grid synthetic refit and any repeated fitting expected to exceed ten minutes have **not** been started. Please explicitly approve a run plan after reviewing the affected experiments/methods, compute estimate and hardware; do not label current arrays as the manuscript grid in the meantime.

## Editorial/scientific reconciliation still needed

### Table 4/5 selection and uncertainty text

The package code selects an index using validation scores for each of ten trained runs, then reads the test score at that same run/index. The archived RNM indices make the packaged CSV deterministic. The candidate manuscript text instead says “minimum test error”; the candidate caption describes a pooled interval, whereas the packaged CSV uses a runwise Monte Carlo half-width. Decide whether to correct manuscript wording to describe this artifact procedure, or supply a separately verified historical calculation. Do not alter the data/algorithm to force the CSV to match the manuscript.

### Figure 10 description

The author selected 30 repetitions and the six-size display `256,512,1024,2048,4096,8192`. The source interval table has 11 sizes. Some baseline observations are archived; only the two SGD methods were additionally refit with fixed-size sampling without replacement. Reconcile caption and body wording with this source provenance.

### Badge scope and third-party data

The repository has MIT licensing for project-authored code, but third-party datasets have independent terms. Confirm the data-derived artifacts and public provenance satisfy each source's terms and attribution. In particular, the artifact's “Bank” is UCI Banknote Authentication, not Bank Marketing; the Gas Sensor Drift listing has a research-use/noncommercial caveat; the reviewed DELVE Pumadyn page did not state an explicit license. Consult the data sources/rights holders if needed. Do not imply MIT grants rights to external data.

## Not author decisions; reviewer action items

- The current public `main` one-command entry point failed on stale `README.md` SHA metadata; the working-tree repair passes locally. After review/approval and merge, verify the public GitHub Actions run.
- `tests/smoke_fit.py` is blocked in the light venv by missing PyTorch; run it only in a compatible approved environment.
- Table 2 has not been mapped to a command in this audit. Compare with the final accepted manuscript and record an explicit row before claiming all-paper reproduction.
- Individual Figs. 2–8 sweep panels are not all recreated by the grouped curve replay. Either add validated per-panel commands or explicitly scope the claim.
- Full synthetic target-grid training needs an implementation check and a separately approved compute run. No such run has occurred in this audit.

## No changes made

No fit code, random seeds, result arrays, synthetic grids or paper values were modified by this audit. The README/checksum change repairs/clarifies packaging and documentation; the pre-existing real-data provenance sanitization was preserved.
