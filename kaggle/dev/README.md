# Development and verification kernels

Scripts used to build and measure v2 on Kaggle T4. Not needed to use the tool: for that, open
[`../latentsync_t4_v2.ipynb`](../latentsync_t4_v2.ipynb).

| Script | What it ran |
|---|---|
| `v2_core_t4.py` | Day-2 gate: 75 s stress clip, interrupted + resumed generation, memory per chunk |
| `v2_day3_t4.py` | Day-3 gate: source-rate delivery (M+) with synthetic head motion, keep vs native A/B |
| `bench_obs_t4.py` | Before (v1) vs after (v2) on a private self-recorded clip (private Kaggle dataset) |
| `gen_diag_t4.py` | Noise/seed diagnostic: v2 generation vs upstream `LipsyncPipeline.__call__` on the same frames |

The stress kernels clone the public repo; the benchmark and diagnostic kernels read the code and the clip from a
private dataset, so nothing private is published. Outputs that show a face stay in the kernel's output, which
can only be deleted on the Kaggle website.
