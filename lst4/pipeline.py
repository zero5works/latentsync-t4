"""Orchestrator: prepare (CPU) -> generate (sequential isolated GPU workers, resumable) -> preview (25 fps).

Work directory layout:
  config.json      settings of this run (prepare writes it, later stages read it)
  timeline.json    global timeline (lst4.timeline.Timeline)
  prepare.json     tracking and Whisper stats, hashes of the caches
  audio_master.wav one continuous track, exactly the video's duration (muxed once at the end)
  audio_16k.wav    the same track at 16 kHz mono, input to Whisper
  track.npz, faces25.npy, features.pt
  chunks/cNNNN.npy + .json   generated faces (uint8) + commit marker with key and sha256
  jobs/cNNNN/      per-worker cwd, job.json, result.json, log.txt
  memlog.csv       1 Hz memory samples, generate.json run summary
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from fractions import Fraction
from typing import Optional

import numpy as np

from . import __version__, cache, media, plan, timeline
from .memwatch import MemWatch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
CODE_FILES = ("worker.py", "whisper_feats.py", "plan.py", "tracking.py", "mp_face.py", "timeline.py", "compat.py")


def _p(work: str, *names: str) -> str:
    return os.path.join(work, *names)


def code_hash() -> str:
    h = hashlib.sha256(__version__.encode())
    for f in CODE_FILES:
        h.update(open(os.path.join(HERE, f), "rb").read())
    return h.hexdigest()


def ls_commit(ls_repo: str) -> str:
    try:
        return subprocess.run(["git", "-C", ls_repo, "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _ensure_ls_import(ls_repo: str) -> None:
    from .compat import ensure_latentsync_importable
    ensure_latentsync_importable(ls_repo)


# --------------------------------------------------------------------------------------------------- prepare

def prepare(cfg: dict, log=print) -> dict:
    work = cfg["work"]
    os.makedirs(work, exist_ok=True)
    t0 = time.time()
    _ensure_ls_import(cfg["ls_repo"])

    src = media.probe_video(cfg["video"])
    log(f"video: {src.width}x{src.height}, {src.n} frames, rate {src.rate} ({float(src.rate):.3f}), "
        f"{'CFR' if src.cfr else 'VFR'} (max jitter {float(src.max_jitter) * 1000:.2f} ms)")
    video = src
    normalized = False
    if not src.cfr or cfg.get("fps"):
        rate = Fraction(cfg["fps"]) if cfg.get("fps") else src.rate
        dst = _p(work, "video_cfr.mp4")
        if not os.path.exists(dst):
            log(f"normalizing to CFR {rate} -> {dst}")
            media.normalize_to_cfr(src.path, dst, rate)
        video = media.probe_video(dst)
        if not video.cfr:
            raise RuntimeError("normalized video is still not CFR")
        normalized = True

    a_path = cfg.get("audio") or cfg["video"]
    aud = media.probe_audio(a_path)
    if aud is None:
        raise ValueError(f"no audio stream in {a_path}")
    # Offset relative to the first frame of the original video when audio comes from the same file; an
    # external audio file starts at the first frame.
    ref_start = src.start if a_path == cfg["video"] else aud.start
    offset = aud.start - ref_start
    dur = timeline.duration_of(video.n, video.rate)
    timeline.check_durations(dur, aud.duration + offset, Fraction(cfg["length_tol"]).limit_denominator(1000),
                             cfg["allow_length_mismatch"])
    n_master = media.prepare_audio(aud, ref_start, dur, _p(work, "audio_master.wav"))
    n16 = media.prepare_audio(aud, ref_start, dur, _p(work, "audio_16k.wav"), sample_rate=16000, mono=True)
    mode = cfg.get("fps_mode", "keep")
    irate = timeline.infer_rate_for(mode, video.rate)
    s25 = timeline.infer_to_src_map(video.n, video.rate, irate)
    tl = timeline.Timeline(n_src=video.n, rate_src=str(video.rate), duration=str(dur), n25=len(s25), src_of_25=s25,
                           video_start=str(video.start), audio_offset=str(offset), audio_sr=aud.sample_rate,
                           audio_samples=n_master, audio16k_samples=n16, normalized=normalized,
                           infer_rate=str(irate), fps_mode=mode)
    media.write_json(_p(work, "timeline.json"), tl.to_dict())
    log(f"timeline: {float(dur):.3f} s, {video.n} source frames -> {len(s25)} inference frames at {irate} fps "
        f"(fps mode {mode}); "
        f"audio offset {float(offset) * 1000:+.1f} ms")

    from . import tracking, whisper_feats
    log("tracking faces (one continuous pass) ...")
    tr = tracking.build(video, s25, cfg["face_model"], _p(work, "track.npz"), _p(work, "faces25.npy"),
                        cfg["resolution"], hand_model=cfg.get("hand_model"), jump_thr=cfg.get("jump_thr", 0.3),
                        yaw_thr=cfg.get("yaw_thr", 0.6))
    log(f"  faces in {tr['validSrc']}/{tr['nSrc']} source frames; landmark jumps {tr['jumpSrc']}, strong yaw "
        f"{tr['yawBadSrc']}, frames with hands {tr['handFramesSrc']}; unusable source intervals {tr['invalidSrc']}")

    import torch
    from latentsync.whisper.whisper import load_model
    t = time.time()
    wm = load_model(cfg["whisper_ckpt"], device="cpu")
    feats, winfo = whisper_feats.extract_global(wm, _p(work, "audio_16k.wav"), stride=cfg["whisper_stride"])
    del wm
    tmp = _p(work, "features.pt.tmp")
    torch.save(feats, tmp)
    os.replace(tmp, _p(work, "features.pt"))
    winfo["sec"] = round(time.time() - t, 1)
    log(f"whisper: {winfo['n_rows']} rows at 50 Hz from {winfo['windows']} overlapping windows "
        f"(stride {winfo['stride']} mel frames) in {winfo['sec']} s")

    info = {"tracking": tr, "whisper": winfo, "sec": round(time.time() - t0, 1),
            "sha256": {k: media.sha256_file(_p(work, f)) for k, f in
                       (("faces25", "faces25.npy"), ("features", "features.pt"), ("track", "track.npz"),
                        ("audio_master", "audio_master.wav"))},
            "inputs": {"video": media.sha256_file(cfg["video"]),
                       "audio": media.sha256_file(a_path)}}
    media.write_json(_p(work, "prepare.json"), info)
    media.write_json(_p(work, "config.json"), cfg)
    return info


# -------------------------------------------------------------------------------------------------- generate

def chunk_jobs(cfg: dict):
    work = cfg["work"]
    tl = timeline.Timeline.from_dict(json.load(open(_p(work, "timeline.json"))))
    prep = json.load(open(_p(work, "prepare.json")))
    chunks = plan.plan_chunks(tl.n25, cfg["chunk"])
    models = cfg.get("model_sha") or {
        "unet": media.sha256_file_cached(cfg["unet_ckpt"], _p(work, ".shacache")),
        "vae": media.sha256_file_cached(os.path.join(cfg["vae_dir"], "diffusion_pytorch_model.safetensors"),
                                        _p(work, ".shacache")),
        "whisper": media.sha256_file_cached(cfg["whisper_ckpt"], _p(work, ".shacache")),
    }
    settings = {k: cfg[k] for k in ("steps", "guidance", "seed", "dtype", "deepcache", "vae_slicing", "resolution",
                                    "ref_frames")}
    common = {"inputs": prep["inputs"], "caches": prep["sha256"], "models": models, "code": code_hash(),
              "latentsync": ls_commit(cfg["ls_repo"]), "settings": settings,
              "timeline": {"rate": tl.rate_src, "n_src": tl.n_src, "n25": tl.n25, "infer_rate": tl.infer_rate}}
    jobs = []
    for c in chunks:
        key = plan.cache_key(**common, frames=[c.start, c.end, c.frames[-1], len(c.frames)])
        jobs.append((c, key))
    return tl, jobs


def generate(cfg: dict, log=print, max_chunks: Optional[int] = None, verify: bool = True) -> dict:
    work = cfg["work"]
    tl, jobs = chunk_jobs(cfg)
    chunks_dir = _p(work, "chunks")
    os.makedirs(chunks_dir, exist_ok=True)
    mw = MemWatch(_p(work, "memlog.csv"), work, cfg.get("mem_interval", 1.0)).start()
    summary = {"chunks": [], "n25": tl.n25, "chunk": cfg["chunk"], "started": time.time()}
    ran = 0
    try:
        for c, key in jobs:
            entry = {"chunk": c.name, "start": c.start, "end": c.end, "frames": len(c.frames)}
            if cache.is_complete(chunks_dir, c.name, key, verify=verify):
                entry["status"] = "cached"
                summary["chunks"].append(entry)
                log(f"{c.name} [{c.start}, {c.end}) cached")
                continue
            if max_chunks is not None and ran >= max_chunks:
                entry["status"] = "skipped (max_chunks)"
                summary["chunks"].append(entry)
                continue
            jd = _p(work, "jobs", c.name)
            os.makedirs(jd, exist_ok=True)
            job = {"name": c.name, "start": c.start, "end": c.end, "owned": c.owned, "frames": c.frames,
                   "first_group": c.first_group, "key": key, "chunks_dir": os.path.abspath(chunks_dir),
                   "faces_path": os.path.abspath(_p(work, "faces25.npy")),
                   "features_path": os.path.abspath(_p(work, "features.pt")),
                   "result_path": os.path.join(os.path.abspath(jd), "result.json"),
                   **{k: cfg[k] for k in ("ls_repo", "unet_ckpt", "vae_dir", "dtype", "vae_slicing", "deepcache",
                                          "steps", "guidance", "seed", "ref_frames")},
                   "unet_config": cfg.get("unet_config"), "device": cfg.get("device", "cuda"),
                   "infer_fps": float(tl.irate)}
            media.write_json(os.path.join(jd, "job.json"), job)
            for attempt in range(1 + cfg["retries"]):
                res = _run_worker(cfg, jd, mw, c.name, log)
                res["attempt"] = attempt + 1
                if res.get("status") == "ok" and cache.is_complete(chunks_dir, c.name, key, verify=True):
                    break
                log(f"{c.name} attempt {attempt + 1} failed: {res.get('status')} {res.get('error', '')[:200]}")
            entry.update(res)
            entry["mem"] = mw.peaks.get(c.name, {})
            summary["chunks"].append(entry)
            ran += 1
            if res.get("status") != "ok":
                summary["stopped"] = f"{c.name}: {res.get('status')}"
                break
            log(f"{c.name} [{c.start}, {c.end}) ok: load {res.get('loadSec')} s, gen {res.get('genSec')} s "
                f"({res.get('framesPerSec')} frames/s), torch peak {res.get('peakReservedGiB')} GiB reserved, "
                f"worker RSS peak {res.get('rssPeakGiB')} GiB")
    finally:
        mw.stop()
        summary["finished"] = time.time()
        summary["complete"] = all(cache.is_complete(chunks_dir, c.name, k, verify=False) for c, k in jobs)
        summary["memory"] = memory_summary(summary["chunks"])
        media.write_json(_p(work, "generate.json"), summary)
        with open(_p(work, "generate_runs.jsonl"), "a") as f:   # every pass, not only the last one
            f.write(json.dumps(summary, default=str) + "\n")
    return summary


def _run_worker(cfg: dict, jd: str, mw: MemWatch, name: str, log) -> dict:
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "MPLBACKEND": "Agg",
           "PYTHONPATH": os.pathsep.join([REPO_ROOT, cfg["ls_repo"]])}
    res_path = os.path.join(jd, "result.json")
    if os.path.exists(res_path):
        os.remove(res_path)
    t = time.time()
    with open(os.path.join(jd, "log.txt"), "a") as lf:
        # cwd = the job dir: upstream helpers that write relative temp dirs can't collide between jobs
        p = subprocess.Popen([cfg.get("python") or sys.executable, "-m", "lst4.worker", os.path.join(jd, "job.json")],
                             cwd=jd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        mw.chunk, mw.child_pid = name, p.pid
        rc = p.wait(timeout=cfg.get("worker_timeout"))
        mw.child_pid = None
    res = json.load(open(res_path)) if os.path.exists(res_path) else {}
    res["rc"] = rc
    res["wallSecParent"] = round(time.time() - t, 1)
    if rc < 0:
        res.setdefault("status", "killed")
        res["status"] = "killed" if res.get("status") in (None, "started") else res["status"]
        res["error"] = f"worker killed by signal {-rc} (SIGKILL usually means the host ran out of memory)"
    elif not res:
        res = {"status": "error", "rc": rc, "error": "worker wrote no result"}
    return res


def memory_summary(entries) -> dict:
    """Worker peak RSS per generated chunk, and its spread: bounded memory means no growth across chunks."""
    peaks = [e["rssPeakGiB"] for e in entries if e.get("status") == "ok" and "rssPeakGiB" in e]
    sampled = [e["mem"].get("child_rss_mib") for e in entries if e.get("mem", {}).get("child_rss_mib")]
    gpu = [e["mem"].get("gpu_used_mib") for e in entries if e.get("mem", {}).get("gpu_used_mib")]
    torch_peak = [e["peakReservedGiB"] for e in entries if "peakReservedGiB" in e]
    out = {"workerRssPeakGiB": peaks, "sampledChildRssPeakMiB": sampled, "nvidiaSmiPeakMiB": gpu,
           "torchPeakReservedGiB": torch_peak}
    chin = [e["chinDeltaL"] for e in entries if "chinDeltaL" in e]
    if chin:
        out["chinDeltaL"] = chin
        if max(chin) > 10:
            out["warning"] = (f"generated chin is {max(chin):+.1f} L brighter than the input: the shared initial "
                              f"noise may be a bad draw for this clip (beard/skin washed out). Try another --seed.")
    if len(peaks) >= 2:
        out["rssSpreadGiB"] = round(max(peaks) - min(peaks), 2)
        xs = np.arange(len(peaks))
        out["rssSlopeGiBPerChunk"] = round(float(np.polyfit(xs, peaks, 1)[0]), 3)
    return out


# --------------------------------------------------------------------------------------------------- preview

def preview(cfg: dict, out_path: str, log=print, device: Optional[str] = None) -> dict:
    """25 fps preview: generated faces restored into the selected source frames with upstream's AlignRestore,
    invalid frames passed through, encoded once (CRF 17) with the prepared audio muxed once."""
    import torch
    import torchvision
    from torchvision import transforms

    work = cfg["work"]
    _ensure_ls_import(cfg["ls_repo"])
    from . import tracking

    tl, jobs = chunk_jobs(cfg)
    chunks_dir = _p(work, "chunks")
    missing = [c.name for c, k in jobs if not cache.is_complete(chunks_dir, c.name, k, verify=False)]
    if missing:
        raise RuntimeError(f"chunks not generated yet: {missing[:5]}{'...' if len(missing) > 5 else ''}")
    tr = np.load(_p(work, "track.npz"))
    aff, valid25, s25 = tr["affine25"], tr["valid25"], tr["src_of_25"]
    video_path = _p(work, "video_cfr.mp4") if tl.normalized else cfg["video"]
    vi = media.probe_video(video_path)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    restorer = tracking.make_restorer(cfg["resolution"], device)
    fh, fw = restorer.face_size[1], restorer.face_size[0]
    enc = ["ffmpeg", "-v", "error", "-y", "-nostdin", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
           f"{vi.width}x{vi.height}", "-r", "25", "-i", "-", "-i", _p(work, "audio_master.wav"),
           "-map", "0:v", "-map", "1:a", "-vf", f"scale=out_color_matrix=bt709:flags={media.SWS},format=yuv420p",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
           "-c:v", "libx264", "-crf", str(cfg.get("crf", 17)), "-preset", "medium",
           "-c:a", "aac", "-b:a", "192k", out_path]
    p = subprocess.Popen(enc, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    t0 = time.time()
    j = 0
    chunk_arr, chunk_rng = None, (0, 0)
    starts = [(c.start, c.end, c.name) for c, _ in jobs]
    try:
        for i, frame in enumerate(media.read_frames(video_path, vi.width, vi.height)):
            while j < tl.n25 and s25[j] == i:
                if valid25[j]:
                    if not (chunk_rng[0] <= j < chunk_rng[1]):
                        s, e, name = next(x for x in starts if x[0] <= j < x[1])
                        chunk_arr, chunk_rng = cache.load(chunks_dir, name), (s, e)
                    face = torch.from_numpy(np.ascontiguousarray(chunk_arr[j - chunk_rng[0]])).permute(2, 0, 1)
                    face = face.to(device=device, dtype=torch.float32) / 127.5 - 1.0
                    face = torchvision.transforms.functional.resize(
                        face, size=(fh, fw), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True)
                    out = restorer.restore_img(np.ascontiguousarray(frame), face, aff[j])
                else:
                    out = frame
                p.stdin.write(np.ascontiguousarray(out, dtype=np.uint8).tobytes())
                j += 1
            if j == tl.n25:
                break
    finally:
        p.stdin.close()
        err = p.stderr.read().decode(errors="replace")
        rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"encode failed rc={rc}: {err[-1500:]}")
    if j != tl.n25:
        raise RuntimeError(f"wrote {j} of {tl.n25} frames")
    info = {"frames": j, "sec": round(time.time() - t0, 1), "out": out_path,
            **check_output(out_path, tl.n25, tl.irate)}
    media.write_json(_p(work, "preview.json"), info)
    return info


def check_output(path: str, expected_frames: int, rate) -> dict:
    """Frame count, timestamp monotonicity, A/V end skew of an encoded output at `rate` fps.

    avEndSkewMs = audio stream end - video stream end (last frame's pts + one frame), in ms. Negative: the audio
    ends before the picture. It catches a stream that is too long or too short; it is not a lip-sync measure."""
    rate = Fraction(rate)
    v = media.probe_video(path)
    a = media.probe_audio(path)
    pts = v.pts
    mono = all(b > a_ for a_, b in zip(pts, pts[1:]))
    v_end = v.pts[-1] + 1 / rate
    a_end = (a.start + a.duration) if a else None
    return {"outFrames": v.n, "expectedFrames": expected_frames, "framesMatch": v.n == expected_frames,
            "ptsMonotonic": mono, "outRate": str(v.rate), "videoEndSec": float(v_end),
            "audioEndSec": None if a is None else float(a_end),
            "avEndSkewMs": None if a is None else round(float(a_end - v_end) * 1000, 2),
            "avEndSkewFrames": None if a is None else round(float((a_end - v_end) * rate), 3)}
