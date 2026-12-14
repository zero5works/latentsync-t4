# latentsync-t4

Run [LatentSync 1.6](https://github.com/bytedance/LatentSync) lip-sync inference on a free Kaggle T4 (16 GB).

Upstream LatentSync 1.6 runs out of memory on a T4. Two changes in my own runner fix it: load the UNet and VAE in fp16, and turn on VAE slicing. LatentSync's code stays untouched. I also swapped the face detector for MediaPipe, because the default InsightFace models are licensed for non-commercial use only.

![Peak VRAM on one 16 GB T4: fp32 without slicing runs out of memory at 13.48 GiB reserved; fp16 with VAE slicing finishes 242/242 frames at 7.56 GiB](assets/vram-fp32-vs-fp16-t4.png)

## Results (Kaggle Version #4, GPU T4 ×2)

One 10 s upstream demo clip (`assets/demo1_video.mp4` + `demo1_audio.wav`), 10 steps, guidance 1.5, DeepCache, seed 1247. Each config ran on its own T4.

| | A: upstream rule (fp32, no slicing) | B: fp16 + VAE slicing |
|---|---|---|
| status | **OOM** | **ok, 242/242 frames** |
| weights on GPU | 5.21 GiB | 2.66 GiB |
| peak allocated | 13.28 GiB | 6.78 GiB |
| peak reserved | 13.48 GiB | 7.56 GiB |
| speed | n/a | 0.557 frames/s |

Raw numbers: [`results/result.json`](results/result.json). Installed packages: [`results/freeze.txt`](results/freeze.txt) (torch 2.5.1+cu121, diffusers 0.32.2, accelerate 0.26.1, mediapipe 0.10.14).

## Why it runs out of memory

- `scripts/inference.py` picks fp16 only when the GPU's compute capability major version is above 7. A T4 is 7.5, so it loads in fp32.
- `LipsyncPipeline` has `enable_vae_slicing()`, but nothing calls it, so the VAE decodes 16 frames at 512×512 in one pass.

The fix in the runner:

```python
dtype = torch.float16          # instead of the capability check
pipeline.enable_vae_slicing()  # decode one frame at a time
```

The runner also sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

## Run it

1. Open the public notebook on Kaggle: [LatentSync 1.6 on a free Kaggle T4](https://www.kaggle.com/code/ardaboyac/latentsync-1-6-on-a-free-kaggle-t4-7-73-gib-peak) → **Copy & Edit**.
2. Settings → Accelerator: **GPU T4 ×2**, Internet: **on**. With one GPU, B runs first, then A.
3. Run All. Setup takes about 2 minutes, both runs about 8.5 minutes.

Outputs land in `/kaggle/working`: `result.json`, `freeze.txt`, `run_A.log`, `run_B.log`, `demo1_fp16_vae_slicing.mp4`.

To use your own clip, set `OWN_VIDEO` and `OWN_AUDIO` in the config cell. Use only footage you own or have consent for.

## Running outside Kaggle

I only measured on Kaggle. These are the same steps the notebook runs, for any CUDA GPU with Python 3.10 and ffmpeg:

1. Clone LatentSync and check out the pinned commit: `git clone https://github.com/bytedance/LatentSync.git && git -C LatentSync checkout a229c39`.
2. Install torch 2.5.1 (cu121), then LatentSync's `requirements.txt` without `insightface`, `onnxruntime-gpu`, `gradio` and `mediapipe`, plus `mediapipe==0.10.21`. The notebook's dependency cell has the full skip list and constraints; `results/freeze.txt` has the versions Version #4 got.
3. Put the weights under `LatentSync/checkpoints/`: `latentsync_unet.pt` and `whisper/tiny.pt` from `ByteDance/LatentSync-1.6`, `sd-vae-ft-mse/` from `stabilityai/sd-vae-ft-mse`, and `face_landmarker.task` from MediaPipe. The config cell lists the revisions and sha256 sums.
4. Copy `run_ls16.py` and `ls_mp_face.py` from this repo anywhere, then run from inside the LatentSync checkout (LatentSync reads `configs/` and `checkpoints/` relative to the working directory):

```bash
cd LatentSync
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python /path/to/run_ls16.py \
  --repo . --video assets/demo1_video.mp4 --audio assets/demo1_audio.wav \
  --out out.mp4 --stats stats.json --dtype fp16 --vae-slicing --deepcache
```

`--dtype auto` without `--vae-slicing` reproduces run A (the upstream rule). The script exits with code 3 on OOM and still writes `stats.json`. `--deepcache` needs the `DeepCache` package, which is in LatentSync's requirements.

## Files

| File | What it is |
|---|---|
| `latentsync16-free-t4.ipynb` | The Kaggle notebook, same 16 cells as the current public version (Version #7). It pins `mediapipe==0.10.21`. |
| `run_ls16.py` | The runner from notebook cell 10 as a standalone file: one LatentSync call with peak-memory stats. |
| `ls_mp_face.py` | MediaPipe FaceLandmarker in place of InsightFace `buffalo_l`. It builds the three points LatentSync's alignment reads from MediaPipe's 478 landmarks. Notebook cell 9 holds the same detector. |
| `results/` | Raw `result.json` and `freeze.txt` from Version #4. |
| `assets/` | The VRAM chart above. |

Note on versions: `results/` is the raw output of Version #4, which installed `mediapipe==0.10.14`. That release has since been removed from PyPI (404), so the notebook now pins `0.10.21`. Version #7 ran with `0.10.21` and got the same result: A OOM at 13.48 GiB reserved, B 242 frames at 7.56 GiB. I kept the Version #4 files as they were rather than replace them.

`ls_mp_face.py` timestamps frames at 25 fps on purpose: LatentSync resamples every input to 25 fps with ffmpeg before face detection (`read_video`, `change_fps=True`), so the detector never sees the source rate.

The notebook pins the LatentSync commit (`a229c39`), the Hugging Face revisions and the sha256 of every weight file.

## Limits

- One 10 s demo clip. I didn't test long videos in this run.
- The MediaPipe point weights were fitted on one speaker (363 frames). On another face, compare against InsightFace again before trusting the alignment.
- Speed is with 10 steps and DeepCache. More steps will be slower.

## Licenses

- This repo (notebook and `ls_mp_face.py`): Apache License 2.0, see [`LICENSE`](LICENSE).
- LatentSync code and weights are not included. The notebook downloads them from the upstream repo and Hugging Face. Their own licenses apply; check the [LatentSync 1.6 model card](https://huggingface.co/ByteDance/LatentSync-1.6) before commercial use.
- MediaPipe FaceLandmarker (code and model): Apache 2.0.
- Not affiliated with ByteDance.

## More

- Write-up: [LatentSync 1.6 on a free Kaggle T4: fp32 OOM vs fp16 + VAE slicing at 7.56 GiB](https://dev.to/zero5works/latentsync-16-on-a-free-kaggle-t4-fp32-oom-vs-fp16-vae-slicing-at-756-gib-3gkh)
- Video: [LatentSync vs MuseTalk vs X-Dub on a free Kaggle GPU](https://youtu.be/5-AMecJ3Z0E)
- Measurement page: [zero5works.me/t4](https://zero5works.me/t4?utm_source=gh)
- Channel: [Zero5 Works on YouTube](https://www.youtube.com/@Zero5Works)

If you run it on another GPU or clip, open an issue with the **Benchmark report** template and your `result.json`.
