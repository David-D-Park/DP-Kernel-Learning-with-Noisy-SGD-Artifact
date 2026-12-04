# Validity checks

- `python reproduce.py smoke`: verifies the release hashes; recomputes the values and Monte Carlo half-widths in both reported tables from 16,800,000 saved winner indices; verifies validation-only comparators, dataset-specific privacy scales, candidate axes, synthetic selections, and Figure 10 means/intervals; checks the fixed M/T CPU timing grid and a toy case with opposite validation rankings.
- `python tests/smoke_opendp.py`: runs the real OpenDP measurement on two small validation vectors and checks the matched-run test lookup. It does not use precomputed winners.
- `python tests/smoke_fit.py`: runs raw classification argmax and bounded regression scoring through the actual frozen evaluator, checks fixed-size minibatches for b=1,4,16, and trains Alg. 1 and Alg. 2 on a tiny CPU example.

The regression/classification checks exercise the experiment's own function bodies without importing its CLI (which starts a full experiment at import time). These tests do not rerun the full GPU grid or establish that an older manuscript used identical inputs.

`smoke_fit.py` additionally requires a CPU-compatible PyTorch install from the recorded training environment; it is intentionally separate from `requirements-replay.txt` and the lightweight offline replay.
