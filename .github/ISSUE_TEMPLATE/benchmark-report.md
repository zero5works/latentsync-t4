---
name: Benchmark report
about: Share a v2 run (Kaggle notebook or python -m lst4 run) on another GPU or clip
title: "[benchmark] <GPU> · <clip length> · <completed / stopped>"
labels: benchmark
---

**latentsync-t4 version** (tag or commit, e.g. `v2.1.0`; in the notebook this is `REPO_REF`):

**GPU and VRAM** (e.g. Tesla T4 16 GB, RTX 3060 12 GB) **and host RAM** (e.g. Kaggle ~31 GB, local 32 GB):

**Where it ran** (Kaggle notebook / Colab / local, OS):

**Input** (LatentSync's demo clip, or your own: length, resolution, fps; own voice or a new voice):

**Settings** (`--fps-mode`, `--seed`, `--steps`, `--guidance`, `--chunk`; defaults if unchanged):

**Changes to the notebook or `lst4`** (none, or what you changed):

**Result** (from `compose.json` and `generate.json` in the work directory; the notebook copies them next to the
video as `<name>_compose.json` and `<name>_generate.json`):

| field | file | value |
|---|---|---|
| `outFrames` / `expectedFrames` | `compose.json` | |
| `outRate` | `compose.json` | |
| `framesMatch` | `compose.json` | |
| `avEndSkewMs` (audio end minus video end, not lip sync) | `compose.json` | |
| `patched` / `passthrough` | `compose.json` | |
| `handFrames` / `geometryFrames` / `noFaceFrames` | `compose.json` | |
| number of chunks (`len(chunks)`), `complete` | `generate.json` | |
| `memory.workerRssPeakGiB` (per worker, not the whole machine) | `generate.json` | |
| `memory.rssSlopeGiBPerChunk` | `generate.json` | |
| `memory.nvidiaSmiPeakMiB` | `generate.json` | |
| `memory.warning` (if any) | `generate.json` | |
| wall time (total, and generation if you have it) | | |

**If it stopped:** the stage (`prepare` / `generate` / `compose`), `generate.json` → `stopped`, and the last 30 lines
of the worker log (`jobs/cNNNN/log.txt`).

**Full `compose.json` and `generate.json`**

<!-- Paste them below, or attach the files. Remove local paths and any personal info first. -->

```json

```

v1 comparisons (fp32 vs fp16 + VAE slicing, `run_ls16.py` and its `result.json`) are still welcome: say so in the
title and paste `result.json` instead.

Please share only footage you own or have consent for. Don't upload face video to the issue; numbers are enough.
