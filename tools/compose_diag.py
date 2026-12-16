"""Local diagnostic for the delivery stage on a real recording, without a GPU or LatentSync weights.

Runs the real prepare (MediaPipe face + hands, Whisper), then fills the chunk cache with stand-in "generated"
faces instead of running the model:
  identity  the aligned input faces themselves: composition should give back the source; the PSNR inside the
            patch measures M+ registration on real head motion (25 fps faces placed on source-rate frames)
  tint      the same faces with LatentSync's generated region tinted green: shows where the patch lands
Then composes at the source rate and writes stats + a contact sheet of the moments that matter (hands, turns,
zoom extremes, passthrough ramps).

  python tools/compose_diag.py --latentsync DIR --video REC.mov --work DIR [--mode identity,tint]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latentsync", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--mode", default="identity,tint")
    ap.add_argument("--hand-model")
    ap.add_argument("--resolution", type=int, default=512)
    a = ap.parse_args()

    from lst4.compat import ensure_latentsync_importable
    ensure_latentsync_importable(a.latentsync)
    import cv2
    from latentsync.utils.image_processor import load_fixed_mask
    from lst4 import cache, compose as C, pipeline, tracking
    from lst4.timeline import Timeline

    ls = os.path.abspath(a.latentsync)
    cfg = {"work": os.path.abspath(a.work), "ls_repo": ls, "video": os.path.abspath(a.video), "audio": None,
           "unet_ckpt": "-", "vae_dir": "-", "whisper_ckpt": f"{ls}/checkpoints/whisper/tiny.pt",
           "face_model": f"{ls}/checkpoints/face_landmarker.task",
           "hand_model": a.hand_model or f"{ls}/checkpoints/hand_landmarker.task", "fps": None,
           "length_tol": "0.25", "allow_length_mismatch": False, "resolution": a.resolution, "whisper_stride": 2400,
           "chunk": 320, "steps": 10, "guidance": 1.5, "seed": 1247, "dtype": "fp16", "deepcache": True,
           "vae_slicing": True, "ref_frames": None, "model_sha": {"unet": "diagnostic"}, "crf": 17,
           "x264_preset": "veryfast", "fps_mode": "keep"}
    w = cfg["work"]
    if not os.path.exists(os.path.join(w, "prepare.json")):
        prep = pipeline.prepare(cfg)
    else:
        prep = json.load(open(os.path.join(w, "prepare.json")))
    tl = Timeline.from_dict(json.load(open(os.path.join(w, "timeline.json"))))
    tr = dict(np.load(os.path.join(w, "track.npz")))
    R = a.resolution
    keep = load_fixed_mask(R, f"{ls}/latentsync/utils/mask.png")[0].numpy()
    alpha = C.lower_face_alpha(keep)
    faces = np.load(os.path.join(w, "faces25.npy"), mmap_mode="r")
    aff = tracking.affine_sequence(tracking.fill_invalid(tr["lm3_src"], tr["geom_ok_src"]), R)
    _, jobs = pipeline.chunk_jobs(cfg)
    report = {"prepare": {k: prep["tracking"][k] for k in prep["tracking"] if k != "invalid25"},
              "timeline": {k: v for k, v in tl.to_dict().items() if k != "src_of_25"}}
    gen_region = (keep < 0.5)[..., None]
    from lst4 import media, timeline
    vi = media.probe_video(cfg["video"])
    s_of_i = np.asarray(timeline.src_to_infer_map(tl.n_src, tl.rate, tl.n25, tl.irate), np.int64)
    why = C.bad_frames(tr, alpha, aff, (vi.height, vi.width), s_of_i)
    weights = C.passthrough_weights(why["bad"], int(round(0.2 * float(tl.rate))))

    for mode in a.mode.split(","):
        for c, key in jobs:
            arr = np.array(faces[c.start:c.end])
            if mode == "tint":
                green = np.zeros_like(arr)
                green[..., 1] = 255
                arr = np.where(gen_region, (0.55 * arr + 0.45 * green).astype(np.uint8), arr)
            cache.save(os.path.join(w, "chunks"), c.name, arr, key, {"diagnostic": mode})
        stats = {"ext": 0, "brow_nose_alpha_max": 0.0, "psnr": [], "pick": {}}
        sheet_idx = pick_frames(tl, tr, why, weights)
        crops = {}

        def sink(i, src, out, wt):
            if wt > 0:
                M = C.aligned_matrix(aff[i], R)
                am = cv2.warpAffine(alpha, M, (src.shape[1], src.shape[0]),
                                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT,
                                    borderValue=0)
                stats["ext"] += int(((out != src).any(axis=2) & (am == 0)).sum())
                if tr["valid_src"][i]:
                    for p in tr["lm3_src"][i]:   # brows and nose center: must stay untouched
                        x, y = int(round(p[0])), int(round(p[1]))
                        if 0 <= y < am.shape[0] and 0 <= x < am.shape[1]:
                            stats["brow_nose_alpha_max"] = max(stats["brow_nose_alpha_max"], float(am[y, x]))
                if mode == "identity":
                    m = am > 0.5
                    if m.any():
                        mse = ((out[m].astype(np.float64) - src[m]) ** 2).mean()
                        stats["psnr"].append(99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse))
            if i in sheet_idx:
                crops[i] = (face_crop(src, tr, i), face_crop(out, tr, i), float(wt))

        info = C.compose(cfg, os.path.join(w, f"composed_{mode}.mp4"), frame_sink=sink)
        ps = np.array(stats["psnr"])
        report[mode] = {**{k: info[k] for k in ("frames", "patched", "passthrough", "ramped", "badIntervalsSec",
                                                  "noFaceFrames", "geometryFrames", "handFrames", "handCoverMax",
                                                  "fromBadInferenceFrames", "colorShiftLabMeanAbs", "framesMatch",
                                                  "ptsMonotonic", "avEndSkewMs", "outRate", "sec")},
                        "preEncodeChangedOutsideMask": stats["ext"],
                        "alphaAtBrowsAndNoseMax": stats["brow_nose_alpha_max"]}
        if len(ps):
            report[mode]["patchPsnrDb"] = {"p5": round(float(np.percentile(ps, 5)), 2),
                                           "median": round(float(np.median(ps)), 2),
                                           "p95": round(float(np.percentile(ps, 95)), 2)}
        write_sheet(crops, sheet_idx, tl, os.path.join(w, f"sheet_{mode}.png"))
    json.dump(report, open(os.path.join(w, "diag.json"), "w"), indent=2, default=str)
    print(json.dumps(report, indent=2, default=str))


def pick_frames(tl, tr, why, wt):
    """Frames worth looking at: first hand frame, deepest hand cover, strongest yaw, zoom extremes, ramps."""
    out = {}
    lm = tr["lm3_src"]
    d = np.linalg.norm(lm[:, 1] - lm[:, 0], axis=1)
    d[~tr["valid_src"]] = np.nan
    if np.isfinite(d).any():
        out[int(np.nanargmax(d))] = "zoom max"
        out[int(np.nanargmin(d))] = "zoom min"
    yaw = tr["yaw_src"]
    if np.isfinite(yaw).any():
        out[int(np.nanargmax(yaw))] = "max yaw"
    hc = why["handCover"]
    if hc.max() > 0:
        out[int(np.argmax(hc))] = "max hand cover"
        out[int(np.flatnonzero(hc > 0)[0])] = "first hand"
    ramp = np.flatnonzero((wt > 0) & (wt < 1))
    if len(ramp):
        out[int(ramp[len(ramp) // 2])] = "ramp"
    nf = np.flatnonzero(why["noFace"])
    if len(nf):
        out[int(nf[0])] = "no face"
    out.setdefault(int(tl.n_src // 2), "middle")
    return out


def face_crop(img, tr, i, size=360):
    import cv2
    lm = tr["lm3_src"][i] if tr["valid_src"][i] else None
    H, W = img.shape[:2]
    if lm is None:
        cx, cy, s = W // 2, H // 2, H // 2
    else:
        c = lm.mean(0)
        s = int(max(60, 2.4 * np.linalg.norm(lm[1] - lm[0])))
        cx, cy = int(c[0]), int(c[1] + 0.35 * s)
    x0, y0 = max(0, cx - s), max(0, cy - s)
    crop = img[y0:min(H, cy + s), x0:min(W, cx + s)]
    return cv2.resize(crop, (size, size))


def write_sheet(crops, labels, tl, path):
    import cv2
    rows = []
    for i in sorted(crops):
        a, b, wt = crops[i]
        row = np.concatenate([a, b], 1).copy()
        txt = f"{labels[i]}  frame {i}  t={i / float(tl.rate):.2f}s  w={wt:.2f}"
        cv2.putText(row, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        rows.append(row)
    if rows:
        cv2.imwrite(path, cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
