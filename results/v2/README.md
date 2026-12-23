# results/v2: raw records behind the v2 tables

Anonymised Kaggle outputs of [`kaggle/dev/bench_obs_t4.py`](../../kaggle/dev/bench_obs_t4.py) (`full/`, `matched/`) and
of the public notebook's demo (`demo/`). Only numeric fields
are kept: no paths, no dataset names, no images or videos, no head-pose or face geometry statistics. The clip
itself shows my face and stays private.

| Path | Test | What it holds |
|---|---|---|
| `full/run.json` | FULL CLIP (67.7 s, 2029 frames) | code commits, GPU, settings, guard rule; v1 monitor record (rc, guard stop); v2 per-stage monitor records, per-chunk worker peaks, output check |
| `full/v1_mem.csv` | FULL CLIP | v1's 2 s samples: time, process-tree RSS (GiB), free host RAM (GiB), GPU (MiB), up to the guard stop |
| `matched/run.json` | MATCHED TEST (20 s, 36-56 s) | v1, v2 `keep`, v2 `native` records and the `tools/bench_compare.py` metrics per candidate |
| `matched/v1_mem.csv` | MATCHED TEST | v1's 2 s samples for the 20 s run |
| `demo/` | PUBLIC DEMO (demo3, 18.5 s, 556 frames) | `run.json` (commits, GPU, wall time), `compose.json`, `generate.json`; see [demo/README.md](demo/README.md) |

Rebuild the README numbers from these files and check them (also runs in `pytest tests`):

```bash
python tools/check_results_v2.py
```

Not in these records:

- The mouth-opening correlation (0.74 / 0.91): neither the script nor its output is published.
- v2's time-stamped memory samples (`memlog.csv`) were not kept from the bench run; v2 memory here is the
  per-stage monitor peaks and the per-chunk worker peaks.

`tools/export_results_v2.py` regenerates `full/` and `matched/` from the private bench directory (allowlist of fields).
