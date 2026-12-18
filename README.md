# latentsync-t4

Long-video [LatentSync 1.6](https://github.com/bytedance/LatentSync) lip-sync on one free Kaggle T4 (16 GB). Any
length, delivered at the source frame rate (29.97, 30, VFR normalized to CFR), with the eyes, glasses and background
left exactly as they were.

v1 of this repo made LatentSync fit a T4 for a 10 s clip (fp16 + VAE slicing; [v1 README](docs/v1.md)). v2 is about real
recordings: a minute or more, 30 fps, hands, head turns.

## Before / after on a real recording

One self-recorded clip: 67.7 s, 1920×1080, 30 fps, glasses, a close-up, two hand passes over the mouth and a
profile turn. The audio is the speaker's own, so the source mouth is ground truth (self-reconstruction). Same
settings for both: 10 steps, guidance 1.5, DeepCache, seed 1247, fp16, one Kaggle T4.

**Full clip (67.7 s, 2029 frames)**

| | v1 (`main`, upstream pipeline) | v2 |
|---|---|---|
| Result | **no output**: stopped after 47.6 min when host RAM ran out (would be OOM-killed) | **completed** in 56.9 min |
| Where it failed | after generating all 1692 frames, while pasting faces back (RSS 13.9 → 29.2 GiB in ~106 s) | — |
| Host RAM peak | 29.2 GiB (of ~31) | 10.4 GiB per worker, flat across 6 chunks |
| GPU memory peak (nvidia-smi) | 10.6 GiB, growing during the run | 7.3 GiB, constant |
| Output frames | — | 2029 of 2029, 30 fps, A/V end difference −0.3 ms |
| Hand passes, profile turn | — | passed through: 37.9–38.8 s, 50.9–52.4 s, 63.4–64.0 s |

**20 s window with both hand passes (36–56 s), the only length v1 can finish**

| | v1 | v2 (keep) | encode-only control |
|---|---|---|---|
| Output | 502 frames at 25 fps | 600 frames at 30 fps (= source) | 600 at 30 fps |
| Wall time | 15.3 min | 17.5 min (tracking + per-frame composition on CPU) | — |
| Picture vs audio (content offset) | −59 ms mean, −107 ms worst | 0 ms | 0 ms |
| A/V end difference | −69 ms (1.7 frames) | 0.0 ms | — |
| Eye/glasses region PSNR (median) | 36.8 dB | **44.2 dB** | 44.4 dB |
| Everything outside the patch, PSNR (median) | 42.7 dB | **50.4 dB** | 50.7 dB |
| Pixels outside the patch changed before encoding | the whole frame (re-encoded twice, resampled) | **0** | — |
| Hand over the mouth (mean change inside the hand) | 19.1: lips drawn over the fingers | **1.19**: frame passed through | 1.19 |
| Mouth PSNR / SSIM vs source (median, self-reconstruction) | 30.1 dB / 94.3 | **32.3 dB / 95.9** | 44.7 / 99.0 |
| Mouth-opening correlation with the source | 0.74 (best at +40 ms) | **0.91** (best at +20 ms) | — |

How each number is measured: [`tools/bench_compare.py`](tools/bench_compare.py) (docstring). v1's 25 fps
frames are matched to the best of the nine nearest source frames by eye-region PSNR, which favours v1. The
kernel: [`kaggle/dev/bench_obs_t4.py`](kaggle/dev/bench_obs_t4.py).

## Run it

**Kaggle (free T4):** [LatentSync 1.6 long-video lip-sync on a free T4](https://www.kaggle.com/code/ardaboyac/latentsync-1-6-long-video-lip-sync-on-a-free-t4)
→ *Copy & Edit* (same file as [`kaggle/latentsync_t4_v2.ipynb`](kaggle/latentsync_t4_v2.ipynb)). Settings → GPU T4,
Internet on. Set `VIDEO` (and `AUDIO` for a new voice), or leave them `None` to try
LatentSync's demo clip, then **Run All**. About 1 hour per minute of video after a ~4 min setup. The public version's demo run (9.6 s, 240 frames) took
~9 min on a T4: setup 2 min, generation 6 min, worker RAM 10.4 GiB, GPU 7.2 GiB. If the session
stops, run the cells again: finished chunks are kept.

The v1 notebook (10 s demo, fp32 OOM vs fp16 + VAE slicing) is still public:
[LatentSync 1.6 on a free Kaggle T4](https://www.kaggle.com/code/ardaboyac/latentsync-1-6-on-a-free-kaggle-t4-7-73-gib-peak).

Anywhere with a CUDA GPU, Python 3.10 and ffmpeg (LatentSync checked out at `a229c39` with its checkpoints, plus
MediaPipe's `face_landmarker.task` and `hand_landmarker.task` in `checkpoints/`):

```bash
python -m lst4 run --latentsync LatentSync --video talk.mp4 --audio dub.wav --work work --out talk_synced.mp4
```

`--audio` defaults to the video's own audio. An interrupted run continues from the last finished chunk when you
run the same command again. Stages can also run one by one: `prepare` (CPU: face and hand tracking, audio
features), `generate` (GPU, one process per 320-frame chunk), `compose` (CPU: delivery at the source rate).
Useful flags: `--fps-mode native`, `--seed`, `--allow-length-mismatch`, `--chunk`; `python -m lst4 -h` lists all.

## What v2 changes

| Problem with long, real videos | v2 |
|---|---|
| Upstream keeps every frame, face crop and result in RAM: memory grows with length (v1: 29 GiB at 68 s) | 320-frame chunks in separate processes; ~10.4 GiB per worker whatever the length |
| `feature2chunks` returns 2 extra audio windows, and `loop_video` plays the video backwards to fill them | exactly one audio window per frame |
| Whisper encodes back-to-back 30 s windows: no context at every 30 s edge | overlapping windows, ≥ 3 s context on both sides of every row |
| Face-crop smoothing restarts at every chunk boundary | one tracking pass for the whole video |
| `ffmpeg -r 25 -crf 18` re-encodes the input; the picture runs up to ~107 ms behind the audio | exact frame selection on a 25 fps grid; nothing re-encoded |
| Output is 25 fps | delivered at the source rate: the 25 fps mouth is placed with each source frame's own head pose |
| The whole face crop is re-rendered (eyes, glasses through the VAE) | only the lower face, limited to the face's own outline; everything else is the source pixel |
| Lips drawn over hands; crash on frames without a face | hand over the mouth, no face, strong head turn: the frame passes through, with a 0.2 s fade |
| Chunked output could depend on how the video was split | chunked = unchunked, bit for bit (tests) |

## Limits

- One noise image is shared by every frame (upstream design), so the seed decides the look of the whole video.
  v2 uses upstream's noise for a given seed; on the benchmark clip one other derived seed washed out the beard.
  The run summary warns when the generated chin is much brighter than the input: try another `--seed`.
- Teeth and the inside of the mouth stay soft (LatentSync's 512 px VAE).
- 4K: the mouth is still generated at 512 px; only the rest of the frame keeps its resolution.
- Before encoding, pixels outside the patch are exactly the source. The single final encode goes through RGB and
  costs ~0.2 dB in the eye region against a plain re-encode on the benchmark (44.2 vs 44.4 dB).
- `keep` (default) generates at 25 fps and repeats a 25 fps mouth on about 1 in 6 frames at 30 fps.
  `--fps-mode native` generates at the source rate: on the benchmark +0.3 dB mouth PSNR for +19 % time.
  Sync was not measured with SyncNet.
- Extreme close-ups: the generated jaw/beard edge can differ from the source next to the face outline (inside it).
- Measured on one speaker and one T4 type. MediaPipe's alignment weights were fitted on one face.

## Tests

CPU only, no weights needed (tiny random-weight models with LatentSync's real classes):

```bash
pip install -r requirements-dev.txt          # Python 3.10
git clone https://github.com/bytedance/LatentSync.git && git -C LatentSync checkout a229c39
LST4_LATENTSYNC=$PWD/LatentSync pytest tests  # unit + integration
LST4_LATENTSYNC=$PWD/LatentSync python tests/smoke_cpu.py   # end to end; needs Whisper tiny + MediaPipe models
```

`smoke_cpu.py` also expects `whisper/tiny.pt`, `face_landmarker.task` and `hand_landmarker.task` under
`LatentSync/checkpoints/` (sha256 in the notebook's weights cell).

## Files

| Path | What it is |
|---|---|
| `lst4/` | the v2 pipeline (`python -m lst4`) |
| `kaggle/latentsync_t4_v2.ipynb` | the Kaggle notebook |
| `kaggle/dev/` | the kernels that produced the measurements above |
| `tools/` | verification and benchmark tools (`bench_compare.py`, `t4_verify.py`, `gen_diag.py`, `compose_diag.py`) |
| `tests/` | unit, integration and CPU smoke tests |
| `run_ls16.py`, `ls_mp_face.py`, `latentsync16-free-t4.ipynb`, `results/` | v1 (see [docs/v1.md](docs/v1.md)) |

## Licenses

This repo: Apache-2.0. LatentSync code and weights are downloaded, not included; see the
[LatentSync 1.6 model card](https://huggingface.co/ByteDance/LatentSync-1.6) (OpenRAIL++) before commercial use.
MediaPipe models: Apache-2.0. Use footage you own or have consent for. Not affiliated with ByteDance.
