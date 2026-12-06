---
name: Benchmark report
about: Share a result.json from a run on another GPU or clip
title: "[benchmark] <GPU> · <dtype> · <status>"
labels: benchmark
---

**GPU and VRAM** (e.g. Tesla T4 16 GB, RTX 3060 12 GB):

**Where it ran** (Kaggle notebook / Colab / local, OS):

**Input** (upstream demo1, or your own clip: length, resolution, fps):

**Settings** (steps, guidance, DeepCache on/off, seed):

**Changes to the notebook or `run_ls16.py`** (none, or what you changed):

**Result** (copy these fields per run from `result.json`):

| field | A (`--dtype auto`) | B (`--dtype fp16 --vae-slicing`) |
|---|---|---|
| `status` | | |
| `dtype` | | |
| `peakReservedGiB` | | |
| `peakAllocatedGiB` | | |
| `framesPerSec` | | |
| `rssPeakGiB` | | |

**Full `result.json`**

<!-- Paste it below, or attach the file. Remove local paths and any personal info first. -->

```json

```

Please share only footage you own or have consent for. Don't upload face video to the issue; numbers are enough.
