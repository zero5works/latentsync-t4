# PUBLIC DEMO: raw record of the demo3 run

LatentSync's `demo3` clip with its separate voice track: 556 frames at 30 fps, two chunks, no hand over the mouth.
One run on a Kaggle T4, 23 December 2026, code `c8fab42`.

| File | What it holds |
|---|---|
| `run.json` | commits, GPU, `runAllSec` (first cell to last, setup included), seconds per stage, sha256 of the output video |
| `compose.json` | the notebook's `synced_compose.json`, without the output path |
| `generate.json` | the notebook's `synced_generate.json`, without process ids |

The run was a private copy of [`kaggle/latentsync_t4_v2.ipynb`](../../../kaggle/latentsync_t4_v2.ipynb), before the
`v2.1.0` tag existed. Three things differed from the published file: `REPO_REF` pointed at the release branch, a first
cell stopped the run on any GPU other than a T4, and a last cell wrote the wall time. After `c8fab42` the `lst4/` code
changed in one place only: `prepare` and `run` now name a missing input file instead of printing a traceback.

The one frame passed through (9.03 s) is a tracking jump at a cut in the source clip, not a hand: `handFrames` is 0, so this run says nothing
about hand passes.
