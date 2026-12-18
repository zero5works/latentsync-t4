"""One chunk in one process: load LatentSync 1.6, generate the chunk's 16-frame groups, save them atomically.

Run by the orchestrator as `python -m lst4.worker JOB.json`. Process isolation returns all host memory to the
system after every chunk (upstream buffers the whole clip; in media-engine one worker reached 25 GiB at 795 frames).

The group loop mirrors LipsyncPipeline.__call__ (lipsync_pipeline.py:357-458 at a229c39) and calls the pipeline's
own helpers: prepare_masks_and_masked_images, prepare_mask_latents, prepare_image_latents, prepare_latents,
decode_latents, paste_surrounding_pixels_back. What it does differently:
  - Inputs come from the global caches (aligned faces, Whisper rows), not from read_video / feature2chunks /
    loop_video. Each frame has exactly one audio window; nothing is replayed in reverse.
  - Randomness: the initial noise is the same single image repeated over the 16 frames, as upstream does. The two
    VAE `.sample()` calls take a generator seeded by (seed, global group index) instead of the global RNG stream,
    so the output doesn't depend on how the frames were split into chunks.
  - Optional fixed reference window (experimental, off by default): its faces condition the UNet (`ref_latents`)
    only. The pixels outside the mouth mask are still pasted back from each frame's own face, because upstream
    pastes `ref_pixel_values` there (lipsync_pipeline.py:455) and a fixed reference would freeze the face.
"""
from __future__ import annotations

import json
import os
import resource
import sys
import time
import traceback
from typing import Optional, Sequence

import numpy as np

EXIT_OK, EXIT_OOM, EXIT_ERROR = 0, 3, 4


def group_seed(seed: int, group: int) -> int:
    return (seed * 1_000_003 + group) % (2 ** 63)


def generate_frames(pipe, image_processor, faces, features, frames: Sequence[int], first_group: int, *,
                    steps: int = 10, guidance: float = 1.5, seed: int = 1247, dtype=None, device=None,
                    resolution: int = 512, ref_frames: Optional[Sequence[int]] = None, num_frames: int = 16,
                    progress=None, fps: float = 25, rng_mode: str = "group") -> np.ndarray:
    """Generate len(frames) faces (uint8, (N, R, R, 3)). `faces` is the (n25, R, R, 3) uint8 cache (memmap ok),
    `features` the global Whisper rows (n_rows, L, C). len(frames) must be a multiple of num_frames."""
    import torch
    from .whisper_feats import frame_windows

    if len(frames) % num_frames:
        raise ValueError("frame list must be a multiple of the group size")
    device = torch.device(device) if device is not None else pipe._execution_device
    dtype = dtype or torch.float16
    cfg = guidance > 1.0
    pipe.scheduler.set_timesteps(steps, device=device)
    timesteps = pipe.scheduler.timesteps
    out = np.zeros((len(frames), resolution, resolution, 3), np.uint8)
    n_lat = pipe.vae.config.latent_channels
    ref_pixels_fixed = None
    if ref_frames is not None:
        if len(ref_frames) != num_frames:
            raise ValueError("reference window must have num_frames frames")
        ref_pixels_fixed, _, _ = image_processor.prepare_masks_and_masked_images(
            torch.from_numpy(np.ascontiguousarray(faces[list(ref_frames)])), affine_transform=False)

    all_noise = None
    if rng_mode == "global":
        # Upstream's random stream, for parity checks: seed once, draw one noise image for all frames from the
        # global RNG, then the VAE samples of every group from the same global stream (chunk-dependent).
        torch.manual_seed(seed)
        all_noise = pipe.prepare_latents(len(frames), n_lat, resolution, resolution, dtype, device, None)
    elif rng_mode != "group":
        raise ValueError("rng_mode must be 'group' or 'global'")
    with torch.no_grad():
        for k in range(len(frames) // num_frames):
            g = first_group + k
            idx = list(frames[k * num_frames:(k + 1) * num_frames])
            if rng_mode == "group":
                gen = torch.Generator(device=device).manual_seed(group_seed(seed, g))
                # The initial noise is ONE image shared by every frame of the video (upstream design), so this
                # single draw decides the look of the whole output. Seeding a fresh generator with `seed` gives the
                # same first draw as upstream's set_seed(seed) on that device: same noise as LatentSync's own
                # inference.py for the same seed. (A derived seed was a bad draw on the OBS benchmark clip: beard
                # washed out, mouth PSNR 19.6 dB vs 30-31 dB for upstream and seeds 1-4.)
                noise_gen = torch.Generator(device=device).manual_seed(seed)
            else:
                gen = noise_gen = None

            audio = frame_windows(features, idx, fps).to(device, dtype=dtype)
            if cfg:
                audio = torch.cat([torch.zeros_like(audio), audio])
            batch = torch.from_numpy(np.ascontiguousarray(faces[idx]))
            ref_pixel_values, masked_pixel_values, masks = image_processor.prepare_masks_and_masked_images(
                batch, affine_transform=False)
            mask_latents, masked_image_latents = pipe.prepare_mask_latents(
                masks, masked_pixel_values, resolution, resolution, dtype, device, gen, cfg)
            cond = ref_pixels_fixed if ref_pixels_fixed is not None else ref_pixel_values
            ref_latents = pipe.prepare_image_latents(cond, device, dtype, gen, cfg)
            if all_noise is not None:
                latents = all_noise[:, :, k * num_frames:(k + 1) * num_frames]
            else:
                latents = pipe.prepare_latents(num_frames, n_lat, resolution, resolution, dtype, device, noise_gen)
            extra = pipe.prepare_extra_step_kwargs(gen, 0.0)

            for t in timesteps:
                x = torch.cat([latents] * 2) if cfg else latents
                x = pipe.scheduler.scale_model_input(x, t)
                x = torch.cat([x, mask_latents, masked_image_latents, ref_latents], dim=1)
                eps = pipe.unet(x, t, encoder_hidden_states=audio).sample
                if cfg:
                    e_u, e_a = eps.chunk(2)
                    eps = e_u + guidance * (e_a - e_u)
                latents = pipe.scheduler.step(eps, t, latents, **extra).prev_sample

            decoded = pipe.decode_latents(latents)
            decoded = pipe.paste_surrounding_pixels_back(decoded, ref_pixel_values, 1 - masks, device, dtype)
            out[k * num_frames:(k + 1) * num_frames] = pipe.pixel_values_to_images(decoded)
            if progress:
                progress(k + 1, len(frames) // num_frames)
    return out


def chin_delta_l(gen: np.ndarray, inp: np.ndarray) -> float:
    """Mean Lab L of the generated chin minus the input chin (aligned space, y 0.80-0.92, x 0.38-0.62).
    The chin is regenerated but should keep its tone and beard; a large positive value means the shared noise
    draw washed it out (on the OBS clip: +40.8 for a bad draw, -1.8 to +4.3 otherwise)."""
    import cv2

    R = gen.shape[1]
    ys, xs = slice(int(.80 * R), int(.92 * R)), slice(int(.38 * R), int(.62 * R))
    L = lambda f: cv2.cvtColor(np.ascontiguousarray(f[ys, xs]), cv2.COLOR_RGB2LAB)[..., 0].mean()
    return round(float(np.mean([L(g) - L(i) for g, i in zip(gen, inp)])), 2)


def load_pipeline(ls_repo: str, unet_ckpt: str, vae_dir: str, dtype_name: str = "fp16", vae_slicing: bool = True,
                  deepcache: bool = True, device: str = "cuda", config_path: str = None):
    """Same construction as scripts/inference.py (and v1's run_ls16.py), with the T4 fixes."""
    import torch
    from omegaconf import OmegaConf
    from diffusers import AutoencoderKL, DDIMScheduler
    from latentsync.models.unet import UNet3DConditionModel
    from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline

    dtype = torch.float16 if dtype_name == "fp16" else torch.float32
    cfg = OmegaConf.load(config_path or os.path.join(ls_repo, "configs/unet/stage2_512.yaml"))
    sched = DDIMScheduler.from_pretrained(os.path.join(ls_repo, "configs"))
    vae = AutoencoderKL.from_pretrained(vae_dir, torch_dtype=dtype)
    vae.config.scaling_factor = 0.18215
    vae.config.shift_factor = 0
    unet, _ = UNet3DConditionModel.from_pretrained(OmegaConf.to_container(cfg.model), unet_ckpt, device="cpu")
    unet = unet.to(dtype=dtype)
    # audio_encoder is not used by the group loop (features are precomputed); LipsyncPipeline only stores it.
    pipe = LipsyncPipeline(vae=vae, audio_encoder=None, unet=unet, scheduler=sched).to(device)
    if vae_slicing:
        pipe.enable_vae_slicing()
    if deepcache:
        from DeepCache import DeepCacheSDHelper
        helper = DeepCacheSDHelper(pipe=pipe)
        helper.set_params(cache_interval=3, cache_branch_id=0)
        helper.enable()
    pipe.unet.eval()
    return pipe, cfg, dtype


def resolve_mask_path(ls_repo: str, mask_path: str = "latentsync/utils/mask.png") -> str:
    """The UNet config's data.mask_image_path is relative to the LatentSync checkout (upstream resolves it against
    the working directory). Resolve it against ls_repo, and fail with a clear message instead of OpenCV's
    `!_src.empty()` assertion when the file is missing or cannot be decoded."""
    import cv2

    p = mask_path if os.path.isabs(mask_path) else os.path.join(ls_repo, mask_path)
    if not os.path.isfile(p):
        raise FileNotFoundError(f"mask image not found: {p}")
    if cv2.imread(p) is None:
        raise RuntimeError(f"OpenCV cannot decode the mask image {p} ({os.path.getsize(p)} bytes). If the log shows "
                           f"'libpng error: bad parameters to zlib', another library loaded an incompatible zlib "
                           f"before cv2 (see lst4/compat.py).")
    return p


def make_image_processor(ls_repo: str, resolution: int, mask_path: str = "latentsync/utils/mask.png"):
    """ImageProcessor without a face detector (device='cpu' skips it): faces are already aligned."""
    from latentsync.utils.image_processor import ImageProcessor, load_fixed_mask

    mask = load_fixed_mask(resolution, resolve_mask_path(ls_repo, mask_path))
    return ImageProcessor(resolution, device="cpu", mask_image=mask)


def main(job_path: str) -> int:
    job = json.load(open(job_path))
    res = {"chunk": job["name"], "status": "started", "pid": os.getpid(), "frames": len(job["frames"]),
           "owned": job["owned"]}
    res_path = job["result_path"]
    t_all = time.time()
    import torch
    try:
        from .compat import ensure_latentsync_importable
        ensure_latentsync_importable(job["ls_repo"])
        from . import cache

        t0 = time.time()
        pipe, cfg, dtype = load_pipeline(job["ls_repo"], job["unet_ckpt"], job["vae_dir"], job["dtype"],
                                         job["vae_slicing"], job["deepcache"], job.get("device", "cuda"),
                                         job.get("unet_config"))
        ip = make_image_processor(job["ls_repo"], cfg.data.resolution,
                                  cfg.data.get("mask_image_path", "latentsync/utils/mask.png"))
        res["loadSec"] = round(time.time() - t0, 1)
        if torch.cuda.is_available():
            res["weightsGiB"] = round(torch.cuda.memory_allocated() / 2 ** 30, 2)
            torch.cuda.reset_peak_memory_stats()
        faces = np.load(job["faces_path"], mmap_mode="r")
        if faces.shape[1] != cfg.data.resolution:
            raise ValueError(f"face cache is {faces.shape[1]} px, model config wants {cfg.data.resolution}")
        features = torch.load(job["features_path"], weights_only=True)
        t1 = time.time()
        out = generate_frames(pipe, ip, faces, features, job["frames"], job["first_group"], steps=job["steps"],
                              guidance=job["guidance"], seed=job["seed"], dtype=dtype, resolution=cfg.data.resolution,
                              ref_frames=job.get("ref_frames"), fps=job.get("infer_fps", 25),
                              progress=lambda a, b: print(f"[{job['name']}] group {a}/{b}", flush=True))
        res["genSec"] = round(time.time() - t1, 1)
        res["chinDeltaL"] = chin_delta_l(out[: job["owned"]], faces[job["frames"][: job["owned"]]])
        res["framesPerSec"] = round(len(job["frames"]) / max(res["genSec"], 1e-9), 3)
        out = out[: job["owned"]]
        meta = cache.save(job["chunks_dir"], job["name"], out, job["key"],
                          {"start": job["start"], "end": job["end"], "first_group": job["first_group"],
                           "genSec": res["genSec"]})
        res["sha256"] = meta["sha256"]
        res["status"] = "ok"
    except Exception as e:  # noqa: BLE001 - record and exit non-zero
        msg = str(e)
        res["status"] = "oom" if "out of memory" in msg.lower() else "error"
        res["error"] = (msg.strip().splitlines() or [type(e).__name__])[0][:500]
        res["traceback"] = traceback.format_exc()[-3000:]
    finally:
        if torch.cuda.is_available():
            res["peakAllocatedGiB"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
            res["peakReservedGiB"] = round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        res["rssPeakGiB"] = round(ru / (2 ** 30 if sys.platform == "darwin" else 2 ** 20), 2)
        res["wallSec"] = round(time.time() - t_all, 1)
        from .media import write_json
        write_json(res_path, res)
    return {"ok": EXIT_OK, "oom": EXIT_OOM}.get(res["status"], EXIT_ERROR)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
