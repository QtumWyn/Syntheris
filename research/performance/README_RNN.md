# Syntheris Recurrent Observatory · 0.3

The existing CPU/GPU and kernel dashboards are unchanged except for the navigation link. Recurrent training and byte-level quality use a separate schema rather than masquerading as earlier minibatch measurements.

- `rnn_history`: immutable 030–032 and 035 raw certification records.
- `gradient_history`: original 034 clipping record.
- `model_history`: original smoke/full Experiment 037 records; 036/038 terminal observations are explicitly labeled as reported (no invented raw samples).
- `dashboard/recurrent.html`: fixed-parameter curves, test quality, clipping dynamics, throughput, full 035 grid and generation samples.
- Three CSV files provide exportable epoch, trial and observation rows.

Regenerate (Python 3.11+ standard library only):

```bash
python3 research/performance/recurrent_observatory.py
xdg-open research/performance/dashboard/recurrent.html
```

The script audits raw sample counts, median/minimum/P95/block medians, configuration identities, speedups, coverage, selected checkpoint metrics and loss-derived metrics. It does not run new benchmarks, certify CUDA, reconstruct a dirty Git tree, or load the checkpoint. Earlier historical records remain intact, and no automatic new cross-architecture regression gate is installed.

For the existing Julia-generated dashboards:

```bash
julia research/performance/observatory.jl dashboard
julia research/visualizations/generate_network.jl
```

The 0.3 neural web uses the actual six tensor shapes from the release design. Actual trained parameter values are not bundled; use the local checkpoint exporter described in the Neural Observatory README.
