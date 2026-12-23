# latentsync-t4

Long-video [LatentSync 1.6](https://github.com/bytedance/LatentSync) lip-sync on one free Kaggle T4 (16 GB). Long videos
run in 320-frame chunks, one process each: in the longest measured run (67.7 s, 6 chunks) the worker's RAM stayed
flat at 10.4 GiB. Not everything is per chunk: the Whisper audio features of the whole track grow linearly with
length (23.04 MB per minute of audio) and every worker loads them; disk space and the Kaggle session limit also
apply. Delivered at the source frame rate (29.97, 30, VFR normalized to CFR); before the
single final encode, the eyes, glasses and background are the source pixels.

https://github.com/user-attachments/assets/c25399c7-2508-4168-8719-49d8c75fa7ff

*Silent 16 s side-by-side (Source · upstream v1 · v2): hand-over-mouth passthrough and chunk boundary. All three use the same original voice track (not dubbing); v1 plays at its native 25 fps timing.*

v1 of this repo made LatentSync fit a T4 for a 10 s clip (fp16 + VAE slicing; [v1 README](https://github.com/zero5works/latentsync-t4/blob/main/docs/v1.md)). v2 is about real
recordings: a minute or more, 30 fps, hands, head turns.

**Video:** [I Fixed LatentSync 1.6 for Long Videos on a Free Kaggle T4](https://youtu.be/UggFNZFzxxo) · **Full tables:** [zero5works.me/t4](https://zero5works.me/t4)

## Quick start

**Try it on Kaggle (free T4, nothing to install):** open
[LatentSync 1.6 long-video lip-sync on a free T4](https://www.kaggle.com/code/ardaboyac/latentsync-1-6-long-video-lip-sync-on-a-free-t4),
*Copy & Edit*, set GPU T4 and Internet on, then **Run All**. With no input it runs LatentSync's `demo3` clip with its
separate voice track: two chunks, 30 fps, no hand over the mouth.

**Run it locally** (NVIDIA GPU with CUDA, Python 3.10, ffmpeg, git):

```bash
git clone https://github.com/zero5works/latentsync-t4.git && cd latentsync-t4
uv venv --python 3.10 .venv && source .venv/bin/activate   # or: python3.10 -m venv .venv
python -m lst4 setup  --latentsync LatentSync   # LatentSync at a229c39, pinned packages, 5 weights (sha256)
python -m lst4 doctor --latentsync LatentSync   # ends with "Ready." or says what's missing
python -m lst4 run --latentsync LatentSync --video talk.mp4 --audio dub.wav --work work --out talk_synced.mp4
```

**Have an AI agent set it up:** point it at [`AGENTS.md`](AGENTS.md). For example: *"Set up
github.com/zero5works/latentsync-t4 locally by following its AGENTS.md, then show me the output of
`python -m lst4 doctor`."*

**Limits in one line:** one speaker and one T4 type measured, about 1 hour per minute of video, soft teeth, and
**not measured: SyncNet**. Details in [Limits](#limits).

## Results: three separate tests

https://github.com/user-attachments/assets/3b1515d5-2219-48e6-a5ef-74ec1159e67b

I recorded one clip of myself to test v2 on a real recording: 67.7 s, 1920×1080, 30 fps, glasses, a close-up, two
hand passes over the mouth and a profile turn. The audio is my own voice, so my real mouth is the ground truth
(self-reconstruction). Same settings for every run: 10 steps, guidance 1.5, DeepCache, seed 1247, fp16, one Kaggle
T4.

The numbers come from three tests. Each table says which one, and they shouldn't be mixed.

**FULL CLIP (67.7 s, 2029 frames): memory and completion**

| | v1 (`main`, upstream pipeline) | v2 |
|---|---|---|
| Result | **no output**: my memory guard stopped it at 47.6 min, when free host RAM fell below 1.5 GiB (a guard stop, not an OS OOM kill) | **completed** in 56.9 min |
| Where it failed | after generating all 1692 frames, while pasting faces back (RSS 13.9 → 29.2 GiB in ~106 s) | n/a |
| Host RAM, process tree (2 s samples, same monitor for both) | 29.2 GiB RSS (of ~31 GiB host) | 9.98 GiB RSS; free host RAM never below 20.4 GiB |
| Host RAM, one generation worker (`getrusage` peak RSS) | n/a (one process) | 10.4 GiB per worker, flat across 6 chunks |
| GPU memory peak (nvidia-smi) | 10.6 GiB, growing during the run | 7.3 GiB, constant |
| Output frames | none | 2029 of 2029, 30 fps |
| A/V end difference (audio stream end minus video stream end; not a lip-sync measure) | n/a | −0.3 ms |
| Hand passes, profile turn | n/a | passed through: 37.9–38.8 s, 50.9–52.4 s, 63.4–64.0 s |

**MATCHED TEST (20 s window with both hand passes, 36–56 s): quality.** v1 can only finish a window this short.

| | v1 | v2 (keep) | encode-only control |
|---|---|---|---|
| Output | 502 frames at 25 fps | 600 frames at 30 fps (= source) | 600 at 30 fps |
| Wall time | 15.3 min | 17.5 min (tracking + per-frame composition on CPU) | n/a |
| Picture vs audio: content offset (frame timeline match, see below) | −59.5 ms mean, −107 ms worst | 0 ms | 0 ms |
| A/V end difference (stream ends, not lip sync) | −69 ms (1.7 frames) | 0.0 ms | n/a |
| Eye/glasses region PSNR (median) | 36.8 dB | **44.2 dB** | 44.4 dB |
| Everything outside the patch, PSNR (median) | 42.7 dB | **50.4 dB** | 50.7 dB |
| Pixels outside the patch changed before encoding | the whole frame (re-encoded twice, resampled) | **0** | n/a |
| Hand over the mouth (mean change inside the hand) | 19.1: lips drawn over the fingers | **1.19**: frame passed through | 1.19 |
| Mouth PSNR / SSIM vs source (median, self-reconstruction) | 30.1 dB / 94.3 | **32.3 dB / 95.9** | 44.7 / 99.0 |
| Mouth-opening correlation with the source | 0.74 (best at +40 ms) | **0.91** (best at +20 ms) | n/a |

**PUBLIC DEMO (18.5 s, 556 frames at 30 fps): the public Kaggle notebook, Run All on a T4.** Since `v2.1.0` the demo
is LatentSync's own `demo3` clip with its separate voice track. It runs two chunks (320 + 144 frames at 25 fps),
delivers at 30 fps, and the notebook stops with an error if the frame or chunk count is wrong. **No hand covers the
mouth in this clip**, so the demo doesn't test hand passes; the MATCHED TEST above does. A new voice has no
ground-truth mouth, so there is no mouth score either.

| | v2.1.0 demo |
|---|---|
| Total time, Run All including setup | 18.3 min |
| Host RAM, one generation worker (`getrusage` peak RSS) | 10.4 GiB in both chunks |
| GPU memory peak (nvidia-smi) | 7.3 GiB |
| Output frames | 556 of 556, 30 fps |
| Frames passed through | 1 (landmark jump at 9.03 s) |
| A/V end difference (stream ends, not lip sync) | 0.7 ms |

One run on 23 December 2026, in a private copy of the notebook set to the release branch (code `c8fab42`), before the
tag existed. Records: [`results/v2/demo/`](results/v2/demo/). (The demo up to `v2.0.2` was 9.6 s, 240 frames, one
chunk; its Kaggle Version 3 run took 10:36.)

How each number is measured: [`tools/bench_compare.py`](tools/bench_compare.py) (docstring). v1's 25 fps
frames are matched to the best of the nine nearest source frames by eye-region PSNR, which favours v1. The
kernel: [`kaggle/dev/bench_obs_t4.py`](kaggle/dev/bench_obs_t4.py). Raw records (anonymised JSON and memory CSVs):
[`results/v2/`](results/v2/). `python tools/check_results_v2.py` rebuilds the numbers of all three
tests above from them (except the mouth-opening correlation) and checks this README against them.

What the sync and memory numbers do and don't say:

- **Content offset** checks the frame timeline: which source instant each output frame shows, against the time it
  is displayed at. v2 delivers output frame k as source frame k, so at the source rate this is 0 ms by construction.
  It shows that v2 doesn't shift or resample the picture (v1's `ffmpeg -r 25` does). It does not show that the
  generated lips match the audio: that is what the mouth PSNR/SSIM and the mouth-opening correlation are for, and
  SyncNet is not measured.
- **A/V end difference** is the audio stream's end time minus the video stream's end time in the output file
  (`avEndSkewMs` in `compose.json`). Negative: the audio ends before the picture (−0.3 ms is a hundredth of a
  frame). It catches a stream that is too long or too short, not lip-sync error.
- **Host RAM:** v1's 29.2 GiB and v2's 9.98 GiB are the same measurement (the kernel's 2 s process-tree RSS
  samples). The 10.4 GiB per worker is each generation worker's own `getrusage` peak; the parent process is not in
  it, and it is not the whole machine's memory use. The lowest free host RAM in the v2 run was 20.4 GiB of ~31.
- **v1's stop** was my memory guard (the kernel kills the run when free host RAM drops below 1.5 GiB), not the
  kernel OOM killer. At the stop the process tree held 29.2 GiB and was still climbing.
- **GPU:** 10.6 GiB is v1's nvidia-smi peak in this long run; 7.3 GiB is v2's. (v1's 7.56 GiB in
  [docs/v1.md](docs/v1.md) is PyTorch peak reserved on the 10 s demo, a different measurement.)
- The mouth-opening correlation (0.74 / 0.91) is not computed by `bench_compare.py`, and neither the script that
  produced it nor its output is in this repo or in `results/v2/`. It can't be checked from here; treat it as
  unverified.

## Run it

### Kaggle

The notebook is the same file as [`kaggle/latentsync_t4_v2.ipynb`](kaggle/latentsync_t4_v2.ipynb). It runs the
release tag in `REPO_REF` (`v2.1.0`), so later changes on `main` don't change what it does. Set `VIDEO`
(and `AUDIO` for a new voice), or leave them `None` to try LatentSync's `demo3` clip, then **Run All**. About 1 hour per
minute of video after a ~4 min setup. If the session stops, run the cells again: finished chunks are kept.

The v1 notebook (10 s demo, fp32 OOM vs fp16 + VAE slicing) is still public:
[LatentSync 1.6 on a free Kaggle T4](https://www.kaggle.com/code/ardaboyac/latentsync-1-6-on-a-free-kaggle-t4-7-73-gib-peak).

### Local

Run the commands from the repo root (`lst4` is not pip-installed). `python -m lst4 setup` does what the notebook
does, with the same pins:

1. clones LatentSync into `--latentsync` and checks out `a229c39` (an existing checkout is never changed);
2. installs LatentSync's own `requirements.txt` minus what the inference path doesn't use, plus MediaPipe, with
   PyTorch 2.5.1 for CUDA 12.1 (uses `uv` when it's on PATH, else `pip`; refuses to install outside a virtual env);
3. downloads the UNet, Whisper tiny, the VAE and MediaPipe's face and hand models at fixed revisions into
   `LatentSync/checkpoints/` and checks each sha256. Interrupted downloads resume.

Useful setup flags: `--dry-run` (print the plan, change nothing), `--skip-deps`, `--skip-weights`,
`--torch-index none` (keep the torch you already have), `--only FILE ...`.

`python -m lst4 doctor` checks Python, ffmpeg, the packages, the GPU, the LatentSync commit and the weights, and
prints the command that fixes each problem (`--verify` also checks every sha256). `prepare`, `generate` and `run`
run the same checks first and stop with that message instead of a traceback; `LST4_SKIP_CHECKS=1` skips them.

```bash
python -m lst4 run --latentsync LatentSync --video talk.mp4 --audio dub.wav --work work --out talk_synced.mp4
```

`--audio` defaults to the video's own audio. An interrupted run continues from the last finished chunk when you
run the same command again. Stages can also run one by one: `prepare` (CPU: face and hand tracking, audio
features), `generate` (GPU, one process per 320-frame chunk), `compose` (CPU: delivery at the source rate).
Useful flags: `--fps-mode native`, `--seed`, `--allow-length-mismatch`, `--chunk`; `python -m lst4 -h` lists all.

### Versions

- `v2.1.0`: the same pipeline; the notebook's demo is now LatentSync's `demo3` clip with a separate voice track (two
  chunks, 30 fps) and checks its own frame and chunk counts.
- `v2.0.2`: the same pipeline; `lst4.__version__` set, the A/V end sign documented and tested, raw records in
  `results/v2/` with a check script, and the notebook fixes (audio cache keyed by content hash, a changed `REPO_REF`
  applied to an existing checkout).
- `v2.0.1`: the v2.0 pipeline unchanged, plus `python -m lst4 setup` / `doctor`, `AGENTS.md` and clearer
  measurement definitions. The commands in this README need `v2.0.1` or later.
- `v2.0`: first long-video release. It has no `setup` or `doctor` command; use the notebook's install cell instead.
- `v1.0`: fp16 + VAE slicing for a 10 s clip ([docs/v1.md](docs/v1.md)).

## What v2 changes

| Problem with long, real videos | v2 |
|---|---|
| Upstream keeps every frame, face crop and result in RAM: memory grows with length (v1: 29 GiB at 68 s) | 320-frame chunks in separate processes; 10.4 GiB per worker, flat across the 6 measured chunks (only the Whisper features, 23.04 MB per audio minute, scale with length) |
| `feature2chunks` returns 2 extra audio windows, and `loop_video` plays the video backwards to fill them | exactly one audio window per frame |
| Whisper encodes back-to-back 30 s windows: no context at every 30 s edge | overlapping windows, ≥ 3 s context on both sides of every row |
| Face-crop smoothing restarts at every chunk boundary | one tracking pass for the whole video |
| `ffmpeg -r 25 -crf 18` re-encodes the input; the picture runs up to ~107 ms behind the audio | exact frame selection on a 25 fps grid; nothing re-encoded |
| Output is 25 fps | delivered at the source rate: the 25 fps mouth is placed with each source frame's own head pose |
| The whole face crop is re-rendered (eyes, glasses through the VAE) | only the lower face, limited to the face's own outline; everything else is the source pixel |
| Lips drawn over hands; crash on frames without a face | hand over the mouth, no face, strong head turn: the frame passes through, with a 0.2 s fade |
| Chunked output could depend on how the video was split | chunked = unchunked, bit for bit in the CPU tests (tiny random-weight models with LatentSync's real classes); not checked on the T4 with the real weights |

## Limits

- **Not measured: SyncNet.** Sync in the tables above is the content offset, the mouth PSNR/SSIM and the
  mouth-opening correlation.
- Measured on one speaker and one T4 type. MediaPipe's alignment weights were fitted on one face.
- Worker RAM was flat across the 6 chunks of the longest measured run (67.7 s). The Whisper features of the whole
  audio track grow linearly (23.04 MB per minute, Whisper tiny, float32) and every worker loads them, so very long
  videos add that on top. Longer videos also need disk space for the per-chunk cache and must fit (or be resumed
  across) Kaggle sessions.
- About 1 hour per minute of video on a T4.
- One noise image is shared by every frame (upstream design), so the seed decides the look of the whole video.
  v2 uses upstream's noise for a given seed; on the benchmark clip one other derived seed washed out the beard.
  The run summary warns when the generated chin is much brighter than the input: try another `--seed`.
- Teeth and the inside of the mouth stay soft (LatentSync's 512 px VAE).
- 4K: the mouth is still generated at 512 px; only the rest of the frame keeps its resolution.
- Before encoding, pixels outside the patch are exactly the source. The single final encode goes through RGB and
  costs ~0.2 dB in the eye region against a plain re-encode on the benchmark (44.2 vs 44.4 dB).
- `keep` (default) generates at 25 fps and repeats a 25 fps mouth on about 1 in 6 frames at 30 fps.
  `--fps-mode native` generates at the source rate: on the benchmark +0.3 dB mouth PSNR for +19 % generation time.
- Extreme close-ups: the generated jaw/beard edge can differ from the source next to the face outline (inside it).

## Tests

CPU only, no GPU weights needed (tiny random-weight models with LatentSync's real classes):

```bash
pip install -r requirements-dev.txt          # Python 3.10
python -m lst4 setup --latentsync LatentSync --skip-deps --skip-weights   # LatentSync at a229c39
LST4_LATENTSYNC=$PWD/LatentSync pytest tests  # unit + integration
```

The end-to-end smoke test also needs Whisper tiny and the two MediaPipe models (small downloads, sha256-checked):

```bash
python -m lst4 setup --latentsync LatentSync --skip-deps --only tiny.pt face_landmarker.task hand_landmarker.task
LST4_LATENTSYNC=$PWD/LatentSync python tests/smoke_cpu.py
```

## Files

| Path | What it is |
|---|---|
| `lst4/` | the v2 pipeline (`python -m lst4`) |
| `lst4/doctor.py` | `setup` and `doctor`: local install and environment checks (standard library only) |
| `AGENTS.md` | setup steps for AI coding agents |
| `kaggle/latentsync_t4_v2.ipynb` | the Kaggle notebook |
| `kaggle/dev/` | the kernels that produced the measurements above |
| `tools/` | verification and benchmark tools (`bench_compare.py`, `t4_verify.py`, `gen_diag.py`, `compose_diag.py`) |
| `tests/` | unit, integration and CPU smoke tests |
| `results/v2/` | anonymised raw records of the v2 benchmark; `tools/check_results_v2.py` checks the README against them |
| `run_ls16.py`, `ls_mp_face.py`, `latentsync16-free-t4.ipynb`, `results/` | v1 (see [docs/v1.md](docs/v1.md)) |

## Licenses

This repo: Apache-2.0. LatentSync code and weights are downloaded, not included; see the
[LatentSync 1.6 model card](https://huggingface.co/ByteDance/LatentSync-1.6) (OpenRAIL++) before commercial use.
MediaPipe models: Apache-2.0. Use footage you own or have consent for. Not affiliated with ByteDance.
