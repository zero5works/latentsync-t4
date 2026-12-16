"""Verification of the delivery stage on real generated output (Kaggle T4 runs).

  compose  run lst4.compose on a finished work dir with a frame sink that checks, before encoding:
           - pixels outside the warped lower-face alpha are identical to the source (count must be 0)
           - passthrough frames are identical to the source
           - lateral spill: share of the change (sum |out - src|) that falls outside the cheek lines
             (aligned x < 0.15 R or x > 0.85 R), i.e. on background/shirt beside the jaw
           and writes a contact sheet (source | output | diff x4) of the closest, most tilted and most
           spilling frames.
  ab       compare two composed outputs of the same source (keep = M+ vs native): per-frame mouth-region
           difference, mouth cadence measured in the aligned face space (share of near-repeated mouth frames:
           M+ repeats a 25 fps mouth on ~1 in 6 frames at 29.97) and a side-by-side sheet.

  python tools/t4_verify.py compose --work W --out OUT.mp4 --report R.json --sheet S.png
  python tools/t4_verify.py ab --work-a WA --out-a A.mp4 --work-b WB --out-b B.mp4 --report R.json --sheet S.png
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
SPILL_X = (0.15, 0.85)


def load(work):
    from lst4.compat import ensure_latentsync_importable
    cfg = json.load(open(os.path.join(work, "config.json")))
    ensure_latentsync_importable(cfg["ls_repo"])
    from latentsync.utils.image_processor import load_fixed_mask
    from lst4 import compose as C, tracking
    from lst4.timeline import Timeline
    from lst4.worker import resolve_mask_path
    tl = Timeline.from_dict(json.load(open(os.path.join(work, "timeline.json"))))
    tr = dict(np.load(os.path.join(work, "track.npz")))
    R = cfg["resolution"]
    keep = load_fixed_mask(R, resolve_mask_path(cfg["ls_repo"]))[0].numpy()
    alpha = C.lower_face_alpha(keep, cfg.get("cut_y", 0.45), cfg.get("full_y", 0.52))
    aff = tracking.affine_sequence(tracking.fill_invalid(tr["lm3_src"], tr.get("geom_ok_src", tr["valid_src"])), R)
    return cfg, tl, tr, alpha, aff, R


def face_crop(img, lm, size=300):
    import cv2
    H, W = img.shape[:2]
    c = lm.mean(0)
    s = int(max(60, 2.4 * np.linalg.norm(lm[1] - lm[0])))
    cx, cy = int(c[0]), int(c[1] + 0.35 * s)
    crop = img[max(0, cy - s):min(H, cy + s), max(0, cx - s):min(W, cx + s)]
    return cv2.resize(crop, (size, size))


def heat(src, out):
    import cv2
    d = np.abs(out.astype(np.int16) - src.astype(np.int16)).max(2)
    h = cv2.applyColorMap(np.clip(d * 4, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    h = cv2.cvtColor(h, cv2.COLOR_BGR2RGB)
    h[d == 0] = 0
    return h


def write_sheet(rows, path):
    import cv2
    if rows:
        cv2.imwrite(path, cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))


def label(img, txt):
    import cv2
    img = img.copy()
    cv2.putText(img, txt, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
    return img


def cmd_compose(a):
    import cv2
    from lst4 import compose as C
    cfg, tl, tr, alpha, aff, R = load(a.work)
    lm = tr["lm3_src"]
    valid = tr["valid_src"]
    zoom = np.where(valid, np.linalg.norm(lm[:, 1] - lm[:, 0], axis=1), np.nan)
    roll = np.where(valid, np.degrees(np.arctan2(lm[:, 1, 1] - lm[:, 0, 1], lm[:, 1, 0] - lm[:, 0, 0])), np.nan)
    cand = set(range(0, tl.n_src, max(1, tl.n_src // 60)))
    for arr in (zoom, np.abs(roll)):
        order = np.argsort(np.nan_to_num(arr, nan=-1))[::-1]
        cand |= set(int(i) for i in order[:12])
    st = {"ext": 0, "pass_changed": 0, "spill": np.zeros(tl.n_src, np.float32), "crops": {}}

    def sink(i, src, out, w):
        changed = (out != src).any(axis=2)
        if w == 0:
            st["pass_changed"] += int(changed.sum())
        else:
            M = C.aligned_matrix(aff[i], R)
            am = cv2.warpAffine(alpha, M, (src.shape[1], src.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            st["ext"] += int((changed & (am == 0)).sum())
            if changed.any():
                ys, xs = np.nonzero(changed)
                q = np.stack([xs, ys], 1).astype(np.float64) @ M[:, :2].T + M[:, 2]
                mag = np.abs(out[ys, xs].astype(np.int16) - src[ys, xs].astype(np.int16)).sum(1).astype(np.float64)
                side = (q[:, 0] < SPILL_X[0] * R) | (q[:, 0] > SPILL_X[1] * R)
                st["spill"][i] = float(mag[side].sum() / max(mag.sum(), 1e-9))
        if i in cand and valid[i]:
            st["crops"][i] = (face_crop(src, lm[i]), face_crop(out, lm[i]), face_crop(heat(src, out), lm[i]), w)

    info = C.compose(cfg, a.out, frame_sink=sink)
    sp = st["spill"]
    picks = {}
    stored = sorted(st["crops"])
    for i in sorted(stored, key=lambda k: -sp[k])[:3]:
        picks[i] = f"spill {sp[i]:.2f}"
    for name, arr in (("closest", zoom), ("most tilted", np.abs(roll))):
        i = max(stored, key=lambda k: np.nan_to_num(arr[k], nan=-1))
        picks.setdefault(i, f"{name}")
    if stored:
        picks.setdefault(stored[len(stored) // 2], "typical")
    rows = []
    for i in sorted(picks):
        s_, o_, h_, w = st["crops"][i]
        txt = f"{picks[i]} | f{i} t={i / float(tl.rate):.2f}s zoom={zoom[i]:.0f}px roll={roll[i]:+.1f} w={w:.2f}"
        rows.append(np.concatenate([label(s_, "source  " + txt), label(o_, "output"), label(h_, "|diff| x4")], 1))
    write_sheet(rows, a.sheet)
    patched = sp[sp > 0]
    rep = {**info, "preEncodeChangedOutsideMask": st["ext"], "passthroughChangedPixels": st["pass_changed"],
           "lateralSpillShare": {"p50": round(float(np.median(patched)), 4) if len(patched) else None,
                                 "p95": round(float(np.percentile(patched, 95)), 4) if len(patched) else None,
                                 "max": round(float(patched.max()), 4) if len(patched) else None,
                                 "bandX": SPILL_X},
           "zoomPx": [round(float(np.nanmin(zoom)), 1), round(float(np.nanmax(zoom)), 1)],
           "rollDeg": [round(float(np.nanmin(roll)), 1), round(float(np.nanmax(roll)), 1)],
           "sheetFrames": {str(k): v for k, v in picks.items()}}
    json.dump(rep, open(a.report, "w"), indent=2, default=str)
    print(json.dumps({k: rep[k] for k in ("framesMatch", "outFrames", "ptsMonotonic", "avEndSkewMs",
                                         "preEncodeChangedOutsideMask", "passthroughChangedPixels",
                                         "lateralSpillShare")}, indent=2))


def cmd_ab(a):
    import cv2
    from lst4 import compose as C, media
    cfg, tl, tr, alpha, aff, R = load(a.work_a)
    tlb = json.load(open(os.path.join(a.work_b, "timeline.json")))
    if tlb["n_src"] != tl.n_src:
        raise SystemExit(f"different sources: {tl.n_src} vs {tlb['n_src']} frames")
    src = media.probe_video(cfg["video"])
    va, vb = media.probe_video(a.out_a), media.probe_video(a.out_b)
    gens = [media.read_frames(p.path, p.width, p.height, p.matrix) for p in (src, va, vb)]
    diff_ab, da, db = [], [], []
    prev = None
    lm = tr["lm3_src"]
    picks = set(int(x) for x in np.linspace(tl.n_src * 0.1, tl.n_src * 0.9, 6))
    rows = []
    m = alpha > 0.5  # mouth/jaw core, aligned space
    for i, (s_, A, B) in enumerate(zip(*gens)):
        # Back into the canonical face space with this frame's own transform: head motion cancels out, what is
        # left is the change of the mouth itself (M+ repeats a 25 fps mouth on about 1 in 6 frames at 29.97).
        M = C.aligned_matrix(aff[i], R)
        Aa = cv2.warpAffine(A, M, (R, R), flags=cv2.INTER_LINEAR)[m].astype(np.int16)
        Ba = cv2.warpAffine(B, M, (R, R), flags=cv2.INTER_LINEAR)[m].astype(np.int16)
        ok = tr["valid_src"][i]
        if ok:
            diff_ab.append(float(np.abs(Aa - Ba).mean()))
            if prev is not None:
                da.append(float(np.abs(Aa - prev[0]).mean()))
                db.append(float(np.abs(Ba - prev[1]).mean()))
        prev = (Aa, Ba) if ok else None
        if i in picks and tr["valid_src"][i]:
            rows.append(np.concatenate([label(face_crop(s_, lm[i]), f"source f{i}"),
                                        label(face_crop(A, lm[i]), "keep (M+)"),
                                        label(face_crop(B, lm[i]), "native")], 1))
    write_sheet(rows, a.sheet)

    def cadence(d):
        d = np.array(d)
        med = np.median(d) if len(d) else 0
        return {"meanInterFrame": round(float(d.mean()), 3), "nearRepeatShare": round(float((d < 0.25 * med).mean()), 4)}

    def gload(w):
        p = os.path.join(w, "generate.json")
        return json.load(open(p)) if os.path.exists(p) else None

    ga, gb = gload(a.work_a), gload(a.work_b)

    def gsum(g):
        if g is None:
            return None
        ok = [c for c in g["chunks"] if c.get("status") == "ok"]
        return {"inferenceFrames": g["n25"], "genSec": round(sum(c.get("genSec", 0) for c in ok), 1),
                "loadSec": round(sum(c.get("loadSec", 0) for c in ok), 1),
                "framesPerSec": [c.get("framesPerSec") for c in ok], "memory": g.get("memory")}

    rep = {"frames": tl.n_src, "mouthDiffKeepVsNative": {"mean": round(float(np.mean(diff_ab)), 3),
                                                          "p95": round(float(np.percentile(diff_ab, 95)), 3)},
           "cadenceKeep": cadence(da), "cadenceNative": cadence(db), "keep": gsum(ga), "native": gsum(gb)}
    json.dump(rep, open(a.report, "w"), indent=2)
    print(json.dumps(rep, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compose")
    c.add_argument("--work", required=True), c.add_argument("--out", required=True)
    c.add_argument("--report", required=True), c.add_argument("--sheet", required=True)
    b = sub.add_parser("ab")
    for k in ("work-a", "out-a", "work-b", "out-b", "report", "sheet"):
        b.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    {"compose": cmd_compose, "ab": cmd_ab}[a.cmd](a)


if __name__ == "__main__":
    main()
