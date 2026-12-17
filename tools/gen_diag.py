"""Generation diagnostic on a prepared work dir (GPU): same frames, several random streams, compared in the
aligned face space against the input faces (self-reconstruction), with no composition in between.

  python tools/gen_diag.py --work W --frames 64 --seeds 1247,1,2,3,4 [--upstream-video UP.mp4] --report R.json

Variants: rng_mode=group for each seed (v2 default), rng_mode=global with the first seed (upstream's stream).
--upstream-video: an upstream LipsyncPipeline output (25 fps) of the same clip; its frames are warped into the
aligned space with the work dir's 25 fps transforms and measured the same way.
Metrics per variant: chin L (aligned y 0.80-0.92, x 0.38-0.62) minus the input's, mouth-core PSNR/SSIM vs input,
lower-face mean L shift.
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]


def main():
    import cv2
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--seeds", default="1247,1,2,3,4")
    ap.add_argument("--upstream-video")
    ap.add_argument("--report", required=True)
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.work, "config.json")))
    from lst4.compat import ensure_latentsync_importable
    ensure_latentsync_importable(cfg["ls_repo"])
    from bench_compare import psnr, ssim_gray
    from lst4 import compose as C, media, tracking, worker
    from latentsync.utils.image_processor import load_fixed_mask
    R = cfg["resolution"]
    faces = np.load(os.path.join(a.work, "faces25.npy"), mmap_mode="r")
    feats = torch.load(os.path.join(a.work, "features.pt"), weights_only=True)
    tr = np.load(os.path.join(a.work, "track.npz"))
    n = min(a.frames, len(faces)) // 16 * 16
    frames = list(range(n))
    keep = load_fixed_mask(R, worker.resolve_mask_path(cfg["ls_repo"]))[0].numpy()
    core = C.lower_face_alpha(keep) > 0.5
    lower = keep < 0.5
    chin = np.zeros((R, R), bool)
    chin[int(.80 * R):int(.92 * R), int(.38 * R):int(.62 * R)] = True
    L = lambda x: cv2.cvtColor(np.ascontiguousarray(x), cv2.COLOR_RGB2LAB)[..., 0].astype(np.float64)
    ref = np.array(faces[:n])
    refL = [L(f) for f in ref]

    def metrics(gen):
        g = [L(f) for f in gen]
        return {"chinDeltaL": round(float(np.mean([a_[chin].mean() - b[chin].mean() for a_, b in zip(g, refL)])), 2),
                "lowerDeltaL": round(float(np.mean([a_[lower].mean() - b[lower].mean() for a_, b in zip(g, refL)])), 2),
                "mouthPsnr": round(float(np.median([psnr(x[core], y[core]) for x, y in zip(gen, ref)])), 2),
                "mouthSsim": round(float(np.median([ssim_gray(x, y, core) for x, y in zip(gen, ref)])) * 100, 2)}

    pipe, ucfg, dtype = worker.load_pipeline(cfg["ls_repo"], cfg["unet_ckpt"], cfg["vae_dir"], cfg["dtype"],
                                             cfg["vae_slicing"], cfg["deepcache"], cfg.get("device", "cuda"),
                                             cfg.get("unet_config"))
    ip = worker.make_image_processor(cfg["ls_repo"], ucfg.data.resolution, ucfg.data.get("mask_image_path"))
    out = {"frames": n}
    seeds = [int(x) for x in a.seeds.split(",")]
    for sd in seeds:
        g = worker.generate_frames(pipe, ip, faces, feats, frames, 0, steps=cfg["steps"], guidance=cfg["guidance"],
                                   seed=sd, dtype=dtype, resolution=R)
        out[f"group_seed{sd}"] = metrics(g)
        print(f"group seed {sd}", out[f"group_seed{sd}"], flush=True)
    g = worker.generate_frames(pipe, ip, faces, feats, frames, 0, steps=cfg["steps"], guidance=cfg["guidance"],
                               seed=seeds[0], dtype=dtype, resolution=R, rng_mode="global")
    out[f"global_seed{seeds[0]}"] = metrics(g)
    print("global", out[f"global_seed{seeds[0]}"], flush=True)
    if a.upstream_video:
        vi = media.probe_video(a.upstream_video)
        restorer = tracking.make_restorer(R)
        up = []
        for k, f in enumerate(media.read_frames(vi.path, vi.width, vi.height, vi.matrix)):
            if k >= n:
                break
            up.append(tracking.warp_face(restorer, f, tr["affine25"][k], R))
        out["upstream_call"] = metrics(up)
        print("upstream", out["upstream_call"], flush=True)
    json.dump(out, open(a.report, "w"), indent=2)


if __name__ == "__main__":
    main()
