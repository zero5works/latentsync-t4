"""Before/after comparison of lip-sync outputs against their source, on a self-reconstruction clip (the audio is
the speaker's own, so the source mouth is ground truth).

Every candidate output is matched to source frames:
  src   output frame k is source frame k (v2 delivers at the source rate)
  25    output frame k (25 fps, v1/upstream resampling) is the best of the nine source frames nearest to
        t = k / 25, chosen by eye-region PSNR (favours the candidate; the eye region is never lip-synced)
and measured, after encoding, in the aligned face space of the matched source frame (v2's tracking):
  eyePsnr      brows/eyes/glasses band (aligned y 0.10-0.40, x 0.15-0.85)
  mouthPsnr, mouthSsim   lower-face core (v2's alpha > 0.5) against the source mouth (self-reconstruction)
  outsidePsnr  the whole frame outside v2's patch region (alpha == 0 mapped into the frame)
  handDiff     mean |out - src| inside the hand hulls on frames v2 passes through for a hand (0 = untouched)
  contentOffsetMs  matched source time - display time per output frame (negative: the picture shows an
               earlier instant than the audio at that moment; ffmpeg's -r 25 drifts this way)
Mouth metrics use only frames v2 patches with full weight, the same frames for every candidate.

  python tools/bench_compare.py --work V2WORK --src SRC.mp4 --cand v1=v1.mp4:25 --cand v2=v2.mp4:src \
      --cand control=enc.mp4:src --report R.json --sheet S.png [--sheet-cols v1,v2]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def ssim_gray(a, b, mask):
    """Mean SSIM (gray, Gaussian window 1.5) over mask."""
    import cv2
    x = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float64)
    y = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float64)
    g = lambda z: cv2.GaussianBlur(z, (11, 11), 1.5)
    mx, my = g(x), g(y)
    sxx, syy, sxy = g(x * x) - mx * mx, g(y * y) - my * my, g(x * y) - mx * my
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return float(s[mask].mean())


class SourceBuffer:
    """Sequential source decoder with random access to a sliding window of recent frames."""

    def __init__(self, vi, keep=6):
        from lst4 import media
        self.gen = media.read_frames(vi.path, vi.width, vi.height, vi.matrix)
        self.buf = collections.OrderedDict()
        self.next = 0
        self.keep = keep
        self.n = vi.n

    def get(self, i):
        while self.next <= i:
            self.buf[self.next] = next(self.gen)
            self.next += 1
            while len(self.buf) > self.keep:
                self.buf.popitem(last=False)
        return self.buf.get(i)


def face_crop(img, lm, size=300):
    import cv2
    H, W = img.shape[:2]
    c = lm.mean(0)
    s = int(max(60, 2.4 * np.linalg.norm(lm[1] - lm[0])))
    cx, cy = int(c[0]), int(c[1] + 0.35 * s)
    crop = img[max(0, cy - s):min(H, cy + s), max(0, cx - s):min(W, cx + s)]
    return cv2.resize(crop, (size, size))


def main():
    import cv2
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--cand", action="append", required=True, help="name=path:src|25")
    ap.add_argument("--report", required=True)
    ap.add_argument("--sheet")
    ap.add_argument("--sheet-cols", default="")
    a = ap.parse_args()

    import t4_verify as V
    from lst4 import compose as C, media
    cfg, tl, tr, alpha, aff, R = V.load(a.work)
    fr = np.load(os.path.join(a.work, "compose_frames.npz"))
    weight, hand_flag = fr["weight"], fr["hand"]
    src_vi = media.probe_video(a.src)
    if src_vi.n != tl.n_src:
        raise SystemExit(f"--src has {src_vi.n} frames, the v2 work dir {tl.n_src}")
    eye = np.zeros((R, R), bool)
    eye[int(0.10 * R):int(0.40 * R), int(0.15 * R):int(0.85 * R)] = True
    mouth = alpha > 0.5
    lm = tr["lm3_src"]
    valid = tr["valid_src"]
    full = (weight == 1.0) & valid

    # sheet frames: deepest hand cover, a ramp frame, the closest frame, two typical ones
    picks = {}
    hc = fr["hand_cover"]
    if hc.max() > 0:
        picks[int(np.argmax(hc))] = "hand over mouth"
    ramp = np.flatnonzero((weight > 0) & (weight < 1))
    if len(ramp):
        picks[int(ramp[len(ramp) // 2])] = "ramp"
    d = np.where(valid, np.linalg.norm(lm[:, 1] - lm[:, 0], axis=1), np.nan)
    picks.setdefault(int(np.nanargmax(d)), "closest")
    for q in (0.3, 0.7):
        k = np.flatnonzero(full)
        if len(k):
            picks.setdefault(int(k[int(q * (len(k) - 1))]), "typical")
    crops = collections.defaultdict(dict)
    near = {}

    results = {}
    for spec in a.cand:
        name, rest = spec.split("=", 1)
        path, kind = rest.rsplit(":", 1)
        vi = media.probe_video(path)
        sb = SourceBuffer(src_vi, keep=12)
        m = {"eye": [], "mouthPsnr": [], "mouthSsim": [], "outside": [], "hand": [], "offset": []}
        matched = []
        for k, out in enumerate(media.read_frames(path, vi.width, vi.height, vi.matrix)):
            if kind == "src":
                i = k
                if i >= tl.n_src:
                    break
                s_ = sb.get(i)
            else:
                c0 = int(round(k * float(tl.rate) / 25))
                best = None
                for i_ in range(c0 - 4, c0 + 5):  # ffmpeg -r 25 drifts up to ~2 frames from round(1.2 k)
                    if not (0 <= i_ < tl.n_src) or not valid[i_]:
                        continue
                    s_c = sb.get(i_)
                    if s_c is None:
                        continue
                    M = C.aligned_matrix(aff[i_], R)
                    e = psnr(cv2.warpAffine(out, M, (R, R))[eye], cv2.warpAffine(s_c, M, (R, R))[eye])
                    if best is None or e > best[0]:
                        best = (e, i_, s_c)
                if best is None:
                    continue
                i, s_ = best[1], best[2]
            if s_ is None or not valid[i]:
                continue
            matched.append(i)
            m["offset"].append(float((i / tl.rate - k / vi.rate) * 1000))  # content time - display time, ms
            M = C.aligned_matrix(aff[i], R)
            oa, sa = cv2.warpAffine(out, M, (R, R)), cv2.warpAffine(s_, M, (R, R))
            m["eye"].append(psnr(oa[eye], sa[eye]))
            am = cv2.warpAffine(alpha, M, (s_.shape[1], s_.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            m["outside"].append(psnr(out[am == 0], s_[am == 0]))
            if full[i]:
                m["mouthPsnr"].append(psnr(oa[mouth], sa[mouth]))
                m["mouthSsim"].append(ssim_gray(oa, sa, mouth))
            if hand_flag[i]:
                hm = np.zeros(s_.shape[:2], np.uint8)
                for h in tr["hands_src"][i]:
                    if not np.isnan(h).any():
                        cv2.fillConvexPoly(hm, cv2.convexHull(h.astype(np.int32)), 1)
                sel = (hm > 0) & (am > 0)
                if sel.any():
                    m["hand"].append(float(np.abs(out[sel].astype(np.int16) - s_[sel]).mean()))
            # 25 fps candidates don't hit every source frame: use the nearest matched frame (|i - pick| <= 1)
            hit = next((p for p in picks if abs(p - i) <= (0 if kind == "src" else 1)
                        and abs(p - i) < near.get((name, p), 9)), None)
            if hit is not None:
                near[(name, hit)] = abs(hit - i)
                crops[hit][name] = face_crop(out, lm[hit])
                if kind == "src" or "source" not in crops[hit]:
                    crops[hit]["source"] = face_crop(sb.get(hit) if sb.get(hit) is not None else s_, lm[hit])
                if hit is not None and name == (a.sheet_cols.split(",")[-1] if a.sheet_cols else name):
                    dd = np.abs(out.astype(np.int16) - s_.astype(np.int16)).max(2)
                    h = cv2.cvtColor(cv2.applyColorMap(np.clip(dd * 4, 0, 255).astype(np.uint8), cv2.COLORMAP_JET),
                                     cv2.COLOR_BGR2RGB)
                    h[dd == 0] = 0
                    crops[hit]["diff"] = face_crop(h, lm[hit])

        def st(v):
            v = np.array(v)
            return None if not len(v) else {"mean": round(float(v.mean()), 2), "p5": round(float(np.percentile(v, 5)), 2),
                                            "median": round(float(np.median(v)), 2), "n": int(len(v))}

        results[name] = {"frames": vi.n, "rate": str(vi.rate), "matchedSourceFrames": len(matched),
                         "eyePsnr": st(m["eye"]), "outsidePsnr": st(m["outside"]),
                         "mouthPsnr": st(m["mouthPsnr"]), "mouthSsim": st([x * 100 for x in m["mouthSsim"]]),
                         "handDiff": st(m["hand"]),
                         "contentOffsetMs": None if not m["offset"] else {
                             "mean": round(float(np.mean(m["offset"])), 1), "min": round(float(np.min(m["offset"])), 1),
                             "max": round(float(np.max(m["offset"])), 1)}}
        print(name, json.dumps(results[name]), flush=True)

    json.dump({"sourceFrames": tl.n_src, "rate": tl.rate_src, "mouthFrames": int(full.sum()),
               "handFrames": int(hand_flag.sum()), "candidates": results,
               "sheetFrames": {str(k): v for k, v in picks.items()}}, open(a.report, "w"), indent=2)

    if a.sheet:
        cols = ["source"] + [c for c in a.sheet_cols.split(",") if c] + ["diff"]
        rows = []
        for i in sorted(picks):
            if not all(c in crops[i] for c in cols):
                continue
            row = []
            for c in cols:
                img = crops[i][c].copy()
                txt = c if c != "source" else f"source  {picks[i]}  t={i / float(tl.rate):.2f}s  w={weight[i]:.2f}"
                if c == "diff":
                    txt = f"|{cols[-2]} - source| x4"
                cv2.putText(img, txt, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
                row.append(img)
            rows.append(np.concatenate(row, 1))
        if rows:
            cv2.imwrite(a.sheet, cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
