"""End-to-end CPU smoke test of the v2 core with real LatentSync code and real subprocess workers.

Real: ffprobe/ffmpeg, MediaPipe FaceLandmarker, LatentSync's Whisper tiny (pinned checkpoint), AlignRestore,
LipsyncPipeline helpers, DeepCache, the orchestrator and `python -m lst4.worker` processes.
Tiny: the UNet and VAE (random weights, real classes), 256 px, 2 DDIM steps. This checks wiring, counts, caching
and resume, not image quality.

Input: LatentSync's demo1 clip (25 fps, 1080x1920), cut to 6 s, scaled to 540x960, resampled to 30000/1001 and
muxed with its own audio as AAC (the self-reconstruction path: audio read from the video file).

    .venv/bin/python tests/smoke_cpu.py [--out report.json]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import conftest  # noqa: E402,F401  (paths, decord/insightface stubs)
import tiny_models as T  # noqa: E402
from lst4 import cache, pipeline, timeline  # noqa: E402

LS = T.LS_DEFAULT


def ff(*a):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-nostdin", *a], check=True)


def check(cond, msg, report):
    report["checks"].append({"ok": bool(cond), "check": msg})
    print(("PASS " if cond else "FAIL ") + msg, flush=True)


def moving_fixture(tmp, base, rate, mode, report):
    """demo1, 6 s, cropped with a moving + zooming window (head motion), a gray frame-filling box at
    2.0-2.4 s (no face), resampled to `rate`; prepare (real MediaPipe face + hands, real Whisper), generate
    (tiny model), compose at the source rate."""
    import numpy as np
    from lst4 import compose as C, tracking
    tag = f"{rate.replace('/', '_')}_{mode}"
    src = os.path.join(tmp, f"moving_{tag}.mp4")
    ff("-i", f"{LS}/assets/demo1_video.mp4", "-i", f"{LS}/assets/demo1_audio.wav", "-t", "6", "-filter_complex",
       "[0:v]crop=w=900:h=1600:x='90+80*sin(2*PI*t/2.5)':y='160+120*sin(2*PI*t/3.1)',scale=540:960,"
       "drawbox=x=0:y=0:w=iw:h=ih:color=gray:t=fill:enable='between(t,2.0,2.4)'[v]",
       "-map", "[v]", "-map", "1:a", "-r", rate, "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
       "-c:a", "aac", "-b:a", "128k", src)
    cfg = {**base, "work": os.path.join(tmp, f"wm_{tag}"), "video": src, "fps_mode": mode,
           "hand_model": f"{LS}/checkpoints/hand_landmarker.task", "x264_preset": "ultrafast"}
    pipeline.prepare(cfg, log=lambda *_: None)
    g = pipeline.generate(cfg, log=lambda *_: None)
    tr = dict(np.load(os.path.join(cfg["work"], "track.npz")))
    tl = timeline.Timeline.from_dict(json.load(open(os.path.join(cfg["work"], "timeline.json"))))
    aff = tracking.affine_sequence(tracking.fill_invalid(tr["lm3_src"], tr["geom_ok_src"]), 256)
    from latentsync.utils.image_processor import load_fixed_mask
    alpha = C.lower_face_alpha(load_fixed_mask(256, f"{LS}/latentsync/utils/mask.png")[0].numpy())
    import cv2
    seen = {"ext": 0, "pass": 0, "above": 0}

    def sink(i, s_, o, w):
        ch = (o != s_).any(axis=2)
        if w == 0:
            seen["pass"] += int(ch.sum())
            return
        M = C.aligned_matrix(aff[i], 256)
        a = cv2.warpAffine(alpha, M, (s_.shape[1], s_.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        seen["ext"] += int((ch & (a == 0)).sum())
        q = np.argwhere(ch)[:, ::-1].astype(np.float64) @ M[:, :2].T + M[:, 2]
        seen["above"] += int((q[:, 1] < 0.45 * 256 - 1.5).sum()) if len(q) else 0

    info = C.compose(cfg, os.path.join(tmp, f"composed_{tag}.mp4"), frame_sink=sink)
    gap = [i for i in range(tl.n_src) if 2.0 <= i / float(tl.rate) < 2.4]
    fr = np.load(os.path.join(cfg["work"], "compose_frames.npz"))
    name = f"[{rate} {mode}]"
    check(g["complete"] and tl.infer_rate == (rate if mode == "native" else "25"),
          f"{name} generated {tl.n25} inference frames at {tl.infer_rate} fps", report)
    check(info["framesMatch"] and info["outFrames"] == tl.n_src,
          f"{name} output frames {info['outFrames']} == source frames {tl.n_src}", report)
    check(info["ptsMonotonic"] and info["outRate"] == rate, f"{name} pts monotonic, rate {info['outRate']}", report)
    check(abs(info["avEndSkewFrames"]) <= 1, f"{name} A/V end skew {info['avEndSkewMs']} ms", report)
    check(seen["ext"] == 0 and seen["above"] == 0,
          f"{name} pre-encode: 0 changed pixels outside the warped mask, 0 above the nose line", report)
    check(seen["pass"] == 0 and all(fr["weight"][i] == 0 for i in gap),
          f"{name} faceless gap {len(gap)} frames passed through unchanged "
          f"(no-face frames {info['noFaceFrames']}, bad intervals {info['badIntervalsSec']})", report)
    return {"tag": tag, **{k: info[k] for k in ("frames", "patched", "passthrough", "ramped", "badIntervalsSec",
                                                  "noFaceFrames", "handFrames", "avEndSkewMs", "sec")}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="lst4-smoke-")
    report = {"checks": [], "tmp": tmp}
    t_all = time.time()

    src = os.path.join(tmp, "in_2997.mp4")
    ff("-i", f"{LS}/assets/demo1_video.mp4", "-i", f"{LS}/assets/demo1_audio.wav", "-t", "6",
       "-vf", "scale=540:960", "-r", "30000/1001", "-map", "0:v", "-map", "1:a",
       "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", src)
    ck, ucfg, vae = T.save_tiny(os.path.join(tmp, "tiny"), resolution=256)
    base = {"ls_repo": LS, "video": src, "audio": None, "unet_ckpt": ck, "unet_config": ucfg, "vae_dir": vae,
            "whisper_ckpt": f"{LS}/checkpoints/whisper/tiny.pt", "face_model": f"{LS}/checkpoints/face_landmarker.task",
            "fps": None, "length_tol": "0.25", "allow_length_mismatch": False, "resolution": 256,
            "whisper_stride": 2400, "chunk": 64, "steps": 2, "guidance": 1.5, "seed": 1247, "dtype": "fp32",
            "deepcache": True, "vae_slicing": True, "ref_frames": None, "retries": 0, "crf": 17, "device": "cpu",
            "python": sys.executable, "mem_interval": 0.5}

    # 0. duration guard: upstream demo pair is 10.0 s video vs 9.6 s audio
    bad = {**base, "work": os.path.join(tmp, "bad"), "video": f"{LS}/assets/demo1_video.mp4",
           "audio": f"{LS}/assets/demo1_audio.wav"}
    try:
        pipeline.prepare(bad, log=lambda *_: None)
        check(False, "duration mismatch (10.0 s video vs 9.6 s audio) is rejected", report)
    except timeline.DurationMismatch as e:
        check("longer" in str(e), f"duration mismatch rejected: {str(e)[:70]}...", report)

    # 1. prepare
    cfg = {**base, "work": os.path.join(tmp, "w64")}
    t = time.time()
    prep = pipeline.prepare(cfg)
    report["prepareSec"] = round(time.time() - t, 1)
    tl = timeline.Timeline.from_dict(json.load(open(os.path.join(cfg["work"], "timeline.json"))))
    report["timeline"] = {k: v for k, v in tl.to_dict().items() if k != "src_of_25"}
    check(tl.rate == Fraction(30000, 1001), f"source rate is exactly 30000/1001 (got {tl.rate_src})", report)
    check(tl.n25 == -(-tl.n_src * 25 * 1001 // 30000), f"n25 = ceil(n_src*25/rate) = {tl.n25}", report)
    check(tl.audio_samples == int(tl.dur * tl.audio_sr + Fraction(1, 2)),
          f"master audio has exactly round(D*sr) = {tl.audio_samples} samples", report)
    check(prep["tracking"]["validSrc"] == tl.n_src, f"face found in {prep['tracking']['validSrc']}/{tl.n_src} frames",
          report)
    check(prep["whisper"]["n_rows"] >= 2 * (tl.n25 - 1), f"whisper rows {prep['whisper']['n_rows']} cover all frames",
          report)

    # 2. interrupted run: only one chunk
    s1 = pipeline.generate(cfg, max_chunks=1)
    st = [c["status"] for c in s1["chunks"]]
    check(st[0] == "ok" and all(x.startswith("skipped") for x in st[1:]) and not s1["complete"],
          f"interrupted run: statuses {st}", report)

    # 3. resume
    s2 = pipeline.generate(cfg)
    st = [c["status"] for c in s2["chunks"]]
    check(st[0] == "cached" and all(x == "ok" for x in st[1:]) and s2["complete"], f"resume: statuses {st}", report)
    report["generate"] = s2

    # 4. corrupted chunk is detected and regenerated, others stay cached
    _, jobs = pipeline.chunk_jobs(cfg)
    npy, _ = cache.paths(os.path.join(cfg["work"], "chunks"), jobs[1][0].name)
    with open(npy, "r+b") as f:
        f.seek(-7, 2)
        f.write(b"\x00garbage"[:7])
    s3 = pipeline.generate(cfg)
    st = [c["status"] for c in s3["chunks"]]
    check(st == ["cached", "ok"] + ["cached"] * (len(st) - 2), f"corrupted c0001 regenerated only: {st}", report)

    # 5. a worker killed by SIGKILL is reported as such and stops the run (no silent success)
    killer = os.path.join(tmp, "killer.sh")
    open(killer, "w").write("#!/bin/sh\nkill -9 $$\n")
    os.chmod(killer, 0o755)
    kcfg = {**cfg, "work": os.path.join(tmp, "wkill"), "python": killer}
    shutil.copytree(cfg["work"], kcfg["work"], ignore=shutil.ignore_patterns("chunks", "jobs", "memlog.csv"))
    sk = pipeline.generate(kcfg)
    c0 = sk["chunks"][0]
    check(c0["status"] == "killed" and c0["rc"] == -9 and "stopped" in sk and not sk["complete"],
          f"SIGKILL worker: status={c0['status']} rc={c0['rc']} stopped={sk.get('stopped')}", report)

    # 6. one 160-frame chunk == three 64-frame chunks, bit for bit
    c160 = {**cfg, "work": os.path.join(tmp, "w160"), "chunk": 160}
    shutil.copytree(cfg["work"], c160["work"], ignore=shutil.ignore_patterns("chunks", "jobs", "memlog.csv"))
    s4 = pipeline.generate(c160)
    import numpy as np
    a64 = np.concatenate([cache.load(os.path.join(cfg["work"], "chunks"), c.name) for c, _ in jobs])
    _, j160 = pipeline.chunk_jobs(c160)
    a160 = np.concatenate([cache.load(os.path.join(c160["work"], "chunks"), c.name) for c, _ in j160])
    check(s4["complete"] and a64.shape == a160.shape == (tl.n25, 256, 256, 3) and np.array_equal(a64, a160),
          f"chunk=64 x{len(jobs)} vs chunk=160 x{len(j160)}: identical {a64.shape}", report)

    # 7. preview: frame count, monotonic pts, A/V end skew
    out = os.path.join(tmp, "preview.mp4")
    pv = pipeline.preview(cfg, out, device="cpu")
    report["preview"] = pv
    check(pv["framesMatch"], f"preview frames {pv['outFrames']} == n25 {pv['expectedFrames']}", report)
    check(pv["ptsMonotonic"], "preview pts strictly increasing", report)
    check(abs(pv["avEndSkewFrames"]) <= 1, f"A/V end skew {pv['avEndSkewMs']} ms ({pv['avEndSkewFrames']} frames)",
          report)

    # 8. day 3: source-rate delivery (M+) on moving faces at 29.97 and 30 fps, with a faceless gap
    for rate, mode in (("30000/1001", "keep"), ("30", "keep"), ("30000/1001", "native")):
        r = moving_fixture(tmp, base, rate, mode, report)
        report.setdefault("compose", []).append(r)

    report["totalSec"] = round(time.time() - t_all, 1)
    ok = all(c["ok"] for c in report["checks"])
    report["result"] = f"PASS {sum(c['ok'] for c in report['checks'])}/{len(report['checks'])}"
    print(report["result"], f"in {report['totalSec']} s")
    if a.out:
        json.dump(report, open(a.out, "w"), indent=2, default=str)
    if not a.keep:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
