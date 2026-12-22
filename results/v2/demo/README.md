# PUBLIC DEMO: no raw record here yet

Since `v2.1.0` the demo is LatentSync's `demo3` clip (556 frames at 30 fps, two chunks, no hand over the mouth). Its T4
run is not recorded here yet, so its time and memory are not measured.

The PUBLIC DEMO numbers come from the public Kaggle notebook's own output, not from the bench kernel:
[LatentSync 1.6 long-video lip-sync on a free T4](https://www.kaggle.com/code/ardaboyac/latentsync-1-6-long-video-lip-sync-on-a-free-t4).
Each Kaggle version keeps its log and the `synced_compose.json` / `synced_generate.json` files next to the video.

To add them here: download those two files from the notebook's output, remove the `out` path, and save them as
`demo/compose.json` and `demo/generate.json`.
