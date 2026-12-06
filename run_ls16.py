"""One LatentSync 1.6 call with peak-memory stats. Follows scripts/inference.py main() at a229c39.

Two switches; everything else matches upstream:
  --dtype auto    upstream rule: fp16 only if compute capability major > 7 (T4 is 7.5, so fp32)
  --dtype fp16    force fp16
  --vae-slicing   call pipeline.enable_vae_slicing() (exists upstream, never called)
Weights load from local pinned copies (the upstream script pulls the VAE by name, unpinned).

Derived from LatentSync scripts/inference.py (Copyright ByteDance, Apache License 2.0).
Changes: the two switches above, MediaPipe face detection (ls_mp_face.py), peak-memory stats.
"""
import argparse, json, os, resource, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--video", required=True)
ap.add_argument("--audio", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--stats", required=True)
ap.add_argument("--dtype", choices=("auto", "fp16"), default="auto")
ap.add_argument("--vae-slicing", action="store_true")
ap.add_argument("--steps", type=int, default=10)
ap.add_argument("--guidance", type=float, default=1.5)
ap.add_argument("--deepcache", action="store_true")
ap.add_argument("--seed", type=int, default=1247)
a = ap.parse_args()

sys.path.insert(0, a.repo)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # ls_mp_face.py next to this file
import ls_mp_face as MPF
MPF.install_stub_insightface()  # before importing latentsync
import torch
from omegaconf import OmegaConf
from diffusers import AutoencoderKL, DDIMScheduler
from accelerate.utils import set_seed
from latentsync.models.unet import UNet3DConditionModel
from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline
from latentsync.whisper.audio2feature import Audio2Feature

R = {"args": vars(a), "device": torch.cuda.get_device_name(0), "cc": list(torch.cuda.get_device_capability(0)),
     "totalGiB": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2), "status": "started"}
gib = lambda x: round(x / 2**30, 2)
MPF.patch_latentsync(os.path.join(a.repo, "checkpoints/face_landmarker.task"))
cfg = OmegaConf.load(os.path.join(a.repo, "configs/unet/stage2_512.yaml"))
if a.dtype == "auto":
    dtype = torch.float16 if torch.cuda.get_device_capability()[0] > 7 else torch.float32
else:
    dtype = torch.float16
R["dtype"] = str(dtype).replace("torch.", "")
try:
    t0 = time.time()
    sched = DDIMScheduler.from_pretrained(os.path.join(a.repo, "configs"))
    enc = Audio2Feature(model_path=os.path.join(a.repo, "checkpoints/whisper/tiny.pt"), device="cuda",
                        num_frames=cfg.data.num_frames, audio_feat_length=cfg.data.audio_feat_length)
    vae = AutoencoderKL.from_pretrained(os.path.join(a.repo, "checkpoints/sd-vae-ft-mse"), torch_dtype=dtype)
    vae.config.scaling_factor = 0.18215
    vae.config.shift_factor = 0
    unet, _ = UNet3DConditionModel.from_pretrained(OmegaConf.to_container(cfg.model),
                                                   os.path.join(a.repo, "checkpoints/latentsync_unet.pt"),
                                                   device="cpu")
    unet = unet.to(dtype=dtype)
    pipe = LipsyncPipeline(vae=vae, audio_encoder=enc, unet=unet, scheduler=sched).to("cuda")
    if a.vae_slicing:
        pipe.enable_vae_slicing()
    if a.deepcache:
        from DeepCache import DeepCacheSDHelper
        helper = DeepCacheSDHelper(pipe=pipe)
        helper.set_params(cache_interval=3, cache_branch_id=0)
        helper.enable()
    R["loadSec"] = round(time.time() - t0, 1)
    R["weightsGiB"] = gib(torch.cuda.memory_allocated())
    set_seed(a.seed)
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    pipe(video_path=a.video, audio_path=a.audio, video_out_path=a.out, num_frames=cfg.data.num_frames,
         num_inference_steps=a.steps, guidance_scale=a.guidance, weight_dtype=dtype,
         width=cfg.data.resolution, height=cfg.data.resolution,
         mask_image_path=os.path.join(a.repo, cfg.data.mask_image_path), temp_dir="temp_mux")
    R["callSec"] = round(time.time() - t1, 1)
    R["status"] = "ok"
except Exception as e:  # record OOM (and anything else), then exit non-zero
    msg = str(e)
    R["status"] = "oom" if "out of memory" in msg.lower() else "error"
    R["error"] = (msg.strip().splitlines() or [type(e).__name__])[0][:500]
finally:
    R["peakReservedGiB"] = gib(torch.cuda.max_memory_reserved())
    R["peakAllocatedGiB"] = gib(torch.cuda.max_memory_allocated())
    R["rssPeakGiB"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)
    json.dump(R, open(a.stats, "w"), indent=2)
sys.exit(0 if R["status"] == "ok" else 3)
