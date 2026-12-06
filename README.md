# latentsync-t4

Run [LatentSync 1.6](https://github.com/bytedance/LatentSync) lip-sync inference on a free Kaggle T4 (16 GB).

Upstream LatentSync 1.6 runs out of memory on a T4. Two changes in my own runner fix it: load the UNet and VAE in fp16, and turn on VAE slicing. LatentSync's code stays untouched. I also swapped the face detector for MediaPipe, because the default InsightFace models are licensed for non-commercial use only.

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

## Files

| File | What it is |
|---|---|
| `latentsync16-free-t4.ipynb` | The Kaggle notebook (same 16 cells as Version #4). |
| `ls_mp_face.py` | MediaPipe FaceLandmarker in place of InsightFace `buffalo_l`. It builds the three points LatentSync's alignment reads from MediaPipe's 478 landmarks. |
| `results/` | Raw `result.json` and `freeze.txt` from Version #4. |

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
- Channel: [Zero5 Works on YouTube](https://www.youtube.com/@Zero5Works)

If you run it on another GPU or clip, open an issue or a PR with your `result.json`.
