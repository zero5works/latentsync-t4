"""CLI: python -m lst4 {prepare,generate,preview,compose,run} --latentsync DIR --video IN.mp4 [--audio DUB.wav] --work DIR

First time on this machine:
  python -m lst4 setup  --latentsync LatentSync   LatentSync at a229c39, Python packages, 5 weights (sha256)
  python -m lst4 doctor --latentsync LatentSync   check the environment, print what is missing
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def build_cfg(a) -> dict:
    ls = os.path.abspath(a.latentsync)
    ck = os.path.join(ls, "checkpoints")
    ref = None
    if a.ref_window is not None:
        ref = list(range(a.ref_window, a.ref_window + 16))
    return {
        "work": os.path.abspath(a.work), "ls_repo": ls, "video": os.path.abspath(a.video),
        "audio": os.path.abspath(a.audio) if a.audio else None,
        "unet_ckpt": a.unet or os.path.join(ck, "latentsync_unet.pt"),
        "vae_dir": a.vae or os.path.join(ck, "sd-vae-ft-mse"),
        "whisper_ckpt": a.whisper or os.path.join(ck, "whisper", "tiny.pt"),
        "face_model": a.face_model or os.path.join(ck, "face_landmarker.task"),
        "fps": a.fps, "length_tol": a.length_tol, "allow_length_mismatch": a.allow_length_mismatch,
        "resolution": 512, "whisper_stride": a.whisper_stride, "chunk": a.chunk, "steps": a.steps,
        "guidance": a.guidance, "seed": a.seed, "dtype": a.dtype, "deepcache": not a.no_deepcache,
        "vae_slicing": True, "ref_frames": ref, "retries": a.retries, "crf": a.crf, "device": a.device,
        "worker_timeout": a.worker_timeout, "unet_config": a.unet_config, "fps_mode": a.fps_mode,
        "hand_model": a.hand_model or (os.path.join(ck, "hand_landmarker.task")
                                       if os.path.exists(os.path.join(ck, "hand_landmarker.task")) else None),
    }


def missing_input(cfg: dict):
    """One line that names the first input file that isn't there, else None."""
    for flag, key in (("--video", "video"), ("--audio", "audio")):
        if cfg[key] and not os.path.isfile(cfg[key]):
            return f"lst4: {flag} file not found: {cfg[key]}\nCheck the path and run the same command again."
    return None


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] in ("setup", "doctor"):   # standard library only: works before anything is installed
        from . import doctor
        return doctor.cli(argv)
    ap = argparse.ArgumentParser(prog="lst4", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 usage="python -m lst4 {setup,doctor,prepare,generate,preview,compose,run} [options]")
    ap.add_argument("stage", choices=("prepare", "generate", "preview", "compose", "run"))
    ap.add_argument("--latentsync", required=True, help="LatentSync checkout at a229c39 with checkpoints/")
    ap.add_argument("--video", required=True)
    ap.add_argument("--audio", help="audio to sync to (default: the video's own audio)")
    ap.add_argument("--work", required=True, help="work directory (caches, chunks, logs)")
    ap.add_argument("--out", help="output video (preview/run)")
    ap.add_argument("--unet-config", help="UNet yaml (default: LatentSync's configs/unet/stage2_512.yaml)")
    ap.add_argument("--unet"), ap.add_argument("--vae"), ap.add_argument("--whisper"), ap.add_argument("--face-model")
    ap.add_argument("--fps", help="force CFR normalization to this rate, e.g. 30000/1001")
    ap.add_argument("--fps-mode", choices=("keep", "native"), default="keep",
                    help="keep: infer at 25 fps, deliver at the source rate with per-frame inverse warp (M+). "
                         "native: EXPERIMENTAL, infer at the source rate (for 20 s A/B tests)")
    ap.add_argument("--hand-model", help="MediaPipe hand_landmarker.task: pass frames through where a hand "
                                         "covers the mouth region (default: checkpoints/hand_landmarker.task if present)")
    ap.add_argument("--length-tol", default="0.25", help="max |audio - video| duration in seconds (default 0.25)")
    ap.add_argument("--allow-length-mismatch", action="store_true")
    ap.add_argument("--whisper-stride", type=int, default=2400, help="mel frames between 30 s windows (2400 = 24 s)")
    ap.add_argument("--chunk", type=int, default=320, help="25 fps frames per worker (multiple of 16)")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--guidance", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=1247)
    ap.add_argument("--no-deepcache", action="store_true")
    ap.add_argument("--ref-window", type=int, help="EXPERIMENTAL: first 25 fps frame of a fixed 16-frame reference")
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--max-chunks", type=int, help="generate at most N new chunks, then stop (resume later)")
    ap.add_argument("--crf", type=int, default=17)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", choices=("fp16", "fp32"), default="fp16", help="fp16 (T4 default) or fp32 (CPU tests)")
    ap.add_argument("--worker-timeout", type=float)
    a = ap.parse_args(argv)
    cfg = build_cfg(a)
    from . import doctor
    if not doctor.preflight(cfg, a.stage):
        return 3
    if a.stage in ("prepare", "run"):   # the stages that read the inputs; later ones work from the work dir
        why = missing_input(cfg)
        if why:
            print(why, file=sys.stderr)
            return 1
    from . import pipeline   # numpy and friends: imported only after the environment check passed
    if a.stage in ("prepare", "run"):
        pipeline.prepare(cfg)
    if a.stage in ("generate", "run"):
        s = pipeline.generate(cfg, max_chunks=a.max_chunks)
        print(json.dumps({"complete": s["complete"], "memory": s["memory"], "stopped": s.get("stopped")}, indent=2))
        if not s["complete"]:
            return 2
    if a.stage == "preview":
        if not a.out:
            ap.error("--out is required for preview")
        print(json.dumps(pipeline.preview(cfg, a.out), indent=2))
    if a.stage in ("compose", "run"):
        if not a.out:
            ap.error("--out is required for compose/run")
        from . import compose
        print(json.dumps(compose.compose(cfg, a.out), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
