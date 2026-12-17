"""Source-rate delivery (M+): lower-face patch, inverse-warped with each target frame's own transform.

For every source frame i (at its own rational rate):
  j      = nearest inference frame, round(i / rate * infer_rate)          (identity in native mode)
  G_j    = generated face (aligned 512 px space) from the chunk cache
  M_i    = S @ A_i: source pixels -> aligned space, A_i from frame i's own landmarks (source-rate p_bias chain)
  patch  = G_j sampled through M_i (cv2 WARP_INVERSE_MAP), so the mouth follows the head at the source rate
           instead of being pasted where the head was at the 25 fps instant. No frame interpolation, no ghosts.
  alpha  = lower-face alpha (aligned space) sampled through M_i, times the frame's passthrough weight w_i
  out    = src + alpha * (patch - src) where alpha > 0, and exactly src elsewhere.

The lower-face alpha is LatentSync's generated region (mask.png == 0) below the nose line, eroded and feathered,
then multiplied by the hard region again: it is exactly 0 on and outside the region boundary, and exactly 0 above
the nose line (eyes, brows, glasses). In the frame it is further limited to the face's own silhouette (MediaPipe
face oval of that frame, see oval_limit), so it never reaches shirt or background beside the jaw. Pixels with
alpha == 0 are copied from the decoded source frame without any arithmetic, so the difference to the source
before encoding is 0 there by construction.

Color: the generated region drifts in color (VAE). The source frame is warped into the aligned space too, the Lab
mean difference is measured in the seam band (0 < alpha < 0.5) and applied to the patch with a ramp that is 0 in
the mouth interior (teeth, tongue keep their generated colors). The shift is smoothed over time (EMA).

Passthrough: a frame is bad when no usable face was found (missing, too small, landmark jump, strong yaw), when a
hand overlaps the patch region, or when the inference frame it uses was generated from a bad frame. w_i ramps
from 1 to 0 over `ramp_s` seconds before and after every bad interval; w_i == 0 means the source frame unchanged.

The output is encoded once (libx264, CRF 17 by default) at the exact source rate, with the prepared continuous
audio track muxed once.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from fractions import Fraction
from typing import Callable, Optional

import numpy as np

from . import cache, media, timeline

NOSE_Y = 0.40  # nose center in the aligned crop (AlignRestore template: y = 40 of 100)


def face_size(resolution: int):
    """(width, height) of AlignRestore's crop before the resize to resolution x resolution."""
    ratio = resolution / 256 * 2.8
    return int(75 * ratio), int(100 * ratio)


def aligned_matrix(affine: np.ndarray, resolution: int) -> np.ndarray:
    """2x3 source -> aligned (resolution x resolution) matrix: upstream's crop affine followed by the resize."""
    fw, fh = face_size(resolution)
    S = np.array([[resolution / fw, 0, 0], [0, resolution / fh, 0], [0, 0, 1]], np.float64)
    A = np.vstack([np.asarray(affine, np.float64), [0, 0, 1]])
    return (S @ A)[:2]


def lower_face_alpha(keep_mask: np.ndarray, cut_y: float = 0.45, full_y: float = 0.52, erode: Optional[int] = None,
                     feather: Optional[float] = None) -> np.ndarray:
    """Alpha (R, R) float32 in [0, 1], aligned space.

    keep_mask: LatentSync's mask at resolution R (1 = keep, 0 = generated). Allowed region = generated & below
    cut_y * R. Inside it: vertical ramp from cut_y to full_y, erosion, Gaussian feather, then multiplied by the
    hard allowed region so that alpha is exactly 0 outside it.
    """
    import cv2

    R = keep_mask.shape[0]
    erode = int(round(R * 0.03)) if erode is None else erode
    feather = R * 0.012 if feather is None else feather
    allowed = (keep_mask < 0.5)
    allowed[: int(np.ceil(cut_y * R))] = False
    y = (np.arange(R, dtype=np.float32) / R)[:, None]
    ramp = np.clip((y - cut_y) / max(full_y - cut_y, 1e-6), 0, 1)
    core = cv2.erode(allowed.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode + 1,) * 2))
    a = cv2.GaussianBlur(core.astype(np.float32), (0, 0), feather) * ramp
    a[~allowed] = 0.0
    a[a < 1e-3] = 0.0
    return np.clip(a, 0, 1).astype(np.float32)


def mouth_protect_ramp(R: int, center=(0.5, 0.66), axes=(0.2, 0.11), reach: float = 0.08) -> np.ndarray:
    """0 inside an ellipse around the mouth (aligned space), rising to 1 over `reach` * R outside it."""
    import cv2

    yy, xx = np.mgrid[0:R, 0:R].astype(np.float32) / R
    inside = (((xx - center[0]) / axes[0]) ** 2 + ((yy - center[1]) / axes[1]) ** 2) <= 1
    d = cv2.distanceTransform((~inside).astype(np.uint8), cv2.DIST_L2, 5) / R
    return np.clip(d / reach, 0, 1).astype(np.float32)


def oval_limit(oval: np.ndarray, roi, side: float = 0.97, below: float = 1.06, feather_frac: float = 0.012):
    """Soft mask (ROI-sized float32) of the face silhouette, from MediaPipe's 36 face-oval points in frame pixels.

    The patch must not leave the face: LatentSync's generated region is nearly as wide as the aligned crop and
    covers shirt/background beside the jaw in close or tilted shots (OBS clip, 30.10 s). Points are scaled about the
    oval's center: `side` horizontally (slightly inside the cheeks), `below` downwards for points under the center
    (room for the jaw to drop when the generated mouth opens wider than the source). Feathered inwards and exactly 0
    outside the scaled polygon."""
    import cv2

    x0, y0, x1, y1 = roi
    c = oval.mean(0)
    d = oval - c
    sy = np.where(d[:, 1] > 0, below, 1.0)
    p = c + d * np.stack([np.full(len(d), side), sy], 1)
    p = p - np.array([x0, y0], np.float32)
    hard = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(hard, [np.round(p).astype(np.int32)], 1)
    width = float(np.ptp(oval[:, 0]))
    sig = max(1.0, feather_frac * width)
    k = int(np.ceil(3 * sig))
    core = cv2.erode(hard, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1,) * 2))
    soft = cv2.GaussianBlur(core.astype(np.float32), (0, 0), sig)
    soft[hard == 0] = 0.0
    return soft


def passthrough_weights(bad: np.ndarray, ramp_frames: int) -> np.ndarray:
    """1 far from bad frames, 0 on them, linear ramp of `ramp_frames` frames on both sides."""
    n = len(bad)
    if not bad.any():
        return np.ones(n, np.float32)
    idx = np.flatnonzero(bad)
    pos = np.arange(n)
    k = np.searchsorted(idx, pos)
    left = np.where(k > 0, pos - idx[np.maximum(k - 1, 0)], np.inf)
    right = np.where(k < len(idx), idx[np.minimum(k, len(idx) - 1)] - pos, np.inf)
    dist = np.minimum(left, right).astype(np.float64)
    if ramp_frames <= 0:
        return (dist > 0).astype(np.float32)
    return np.clip(dist / (ramp_frames + 1), 0, 1).astype(np.float32)


def hand_overlap(hands: np.ndarray, M: np.ndarray, alpha: np.ndarray, shape, scale: float = 0.25,
                 dilate_frac: float = 0.15) -> float:
    """Fraction of the patch region (alpha > 0, mapped into the frame) covered by the convex hulls of the
    detected hands, each grown by dilate_frac of its own size (motion blur makes fingers spill past the
    landmarks). Computed on a `scale` raster."""
    import cv2

    if np.isnan(hands).all():
        return 0.0
    H, W = shape[:2]
    h, w = max(1, int(H * scale)), max(1, int(W * scale))
    Sm = np.array([[scale, 0, 0], [0, scale, 0], [0, 0, 1]], np.float64)
    M3 = np.vstack([M, [0, 0, 1]]) @ np.linalg.inv(Sm)                 # small raster -> aligned
    region = cv2.warpAffine(alpha, M3[:2], (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    area = int(region.sum())
    if area == 0:
        return 0.0
    hm = np.zeros((h, w), np.uint8)
    for hand in hands:
        if np.isnan(hand).any():
            continue
        p = hand * scale
        c = p.mean(0)
        p = c + (p - c) * (1 + dilate_frac)
        cv2.fillConvexPoly(hm, cv2.convexHull(p.astype(np.int32)), 1)
    return float((region & (hm > 0)).sum()) / area


class Composer:
    """Per-frame M+ composition with color matching and temporal smoothing of the color shift."""

    def __init__(self, alpha: np.ndarray, protect: np.ndarray, ema: float = 0.5):
        self.alpha = alpha
        self.R = alpha.shape[0]
        ys, xs = np.nonzero(alpha > 0)
        self.box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)  # alpha support, aligned space
        self.band = (alpha > 0) & (alpha < 0.5)
        self.protect = protect
        self.ema = ema
        self.shift = None

    def reset(self):
        self.shift = None

    def roi(self, M: np.ndarray, shape):
        """Bounding box (x0, y0, x1, y1) in the frame of the alpha support mapped through M^-1, clipped."""
        import cv2

        x0, y0, x1, y1 = self.box
        inv = cv2.invertAffineTransform(M)
        pts = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]], np.float64)
        q = pts @ inv[:, :2].T + inv[:, 2]
        H, W = shape[:2]
        a0, b0 = np.floor(q.min(0)).astype(int) - 2
        a1, b1 = np.ceil(q.max(0)).astype(int) + 2
        a0, b0, a1, b1 = max(a0, 0), max(b0, 0), min(a1, W), min(b1, H)
        return (a0, b0, a1, b1) if a1 > a0 and b1 > b0 else None

    def color_shift(self, frame: np.ndarray, G: np.ndarray, M: np.ndarray) -> np.ndarray:
        import cv2

        S = cv2.warpAffine(frame, M, (self.R, self.R), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        Ls = cv2.cvtColor(S, cv2.COLOR_RGB2LAB).astype(np.float32)[self.band]
        Lg = cv2.cvtColor(G, cv2.COLOR_RGB2LAB).astype(np.float32)[self.band]
        cur = Ls.mean(0) - Lg.mean(0)
        self.shift = cur if self.shift is None else self.ema * self.shift + (1 - self.ema) * cur
        return self.shift

    def __call__(self, frame: np.ndarray, G: np.ndarray, M: np.ndarray, weight: float,
                 color: bool = True, stats: Optional[dict] = None, oval: Optional[np.ndarray] = None) -> np.ndarray:
        """Returns a new frame. Pixels where the warped alpha * weight is 0 are copied from `frame` untouched."""
        import cv2

        out = frame.copy()
        if weight <= 0:
            return out
        r = self.roi(M, frame.shape)
        if r is None:
            return out
        x0, y0, x1, y1 = r
        Mr = M.copy()
        Mr[:, 2] = M[:, :2] @ np.array([x0, y0], np.float64) + M[:, 2]   # ROI pixel -> aligned
        if color:
            sh = self.color_shift(frame, G, M)
            L = cv2.cvtColor(G, cv2.COLOR_RGB2LAB).astype(np.float32)
            L += self.protect[..., None] * sh[None, None, :]
            Gc = cv2.cvtColor(np.clip(L + 0.5, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
            if stats is not None:
                stats["shift"] = [round(float(v), 2) for v in sh]
        else:
            Gc = G
        size = (x1 - x0, y1 - y0)
        P = cv2.warpAffine(Gc, Mr, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        a = cv2.warpAffine(self.alpha, Mr, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0.0) * float(weight)
        if oval is not None and not np.isnan(oval).any():
            a *= oval_limit(oval, (x0, y0, x1, y1))
        src = frame[y0:y1, x0:x1]
        blend = src.astype(np.float32) + a[..., None] * (P - src.astype(np.float32))
        sel = a > 0
        roi = out[y0:y1, x0:x1]
        roi[sel] = np.clip(blend[sel] + 0.5, 0, 255).astype(np.uint8)
        if stats is not None:
            stats["roi"] = [int(x0), int(y0), int(x1), int(y1)]
            stats["alphaPixels"] = int(sel.sum())
        return out


def persistent(flags: np.ndarray, min_run: int) -> np.ndarray:
    """Keep only runs of True that last at least min_run frames."""
    out = np.zeros_like(flags, bool)
    i, n = 0, len(flags)
    while i < n:
        if flags[i]:
            j = i
            while j < n and flags[j]:
                j += 1
            if j - i >= min_run:
                out[i:j] = True
            i = j
        else:
            i += 1
    return out


def bad_frames(track, alpha: np.ndarray, affine_src: np.ndarray, shape, s_of_i: np.ndarray,
               hand_thr: float = 0.02, hand_min_frames: int = 3) -> dict:
    """Per source frame: why it must pass through (no face / geometry / hand / generated from a bad frame).

    Hands count only when they overlap the patch region for hand_min_frames consecutive frames: on the 67.7 s
    OBS test recording, HandLandmarker reported a 'hand' on the beard for 2 frames with no hand in view, while
    real hand passes lasted 26 and 44 frames."""
    n = len(affine_src)
    geom_ok = track["geom_ok_src"] if "geom_ok_src" in track else track["valid_src"]
    hands = track["hands_src"] if "hands_src" in track else None
    cover = np.zeros(n, np.float32)
    if hands is not None:
        for i in range(n):
            if not np.isnan(hands[i]).all():
                cover[i] = hand_overlap(hands[i], aligned_matrix(affine_src[i], alpha.shape[0]), alpha, shape)
    hand_bad = persistent(cover > hand_thr, hand_min_frames)
    own_bad = ~geom_ok | hand_bad
    src_of_25 = track["src_of_25"]
    gen_bad = own_bad[src_of_25[s_of_i]]          # the inference frame was generated from a bad source frame
    return {"bad": own_bad | gen_bad, "noFace": ~track["valid_src"], "geometry": track["valid_src"] & ~geom_ok,
            "hand": hand_bad, "handCover": cover, "fromBadInference": gen_bad & ~own_bad}


def compose(cfg: dict, out_path: str, log=print, frame_sink: Optional[Callable] = None, color: bool = True,
            max_frames: Optional[int] = None) -> dict:
    """Deliver at the source rate. `frame_sink(i, src_frame, out_frame, alpha_mask)` sees every frame before
    encoding (tests use it to check that untouched pixels are exactly the source)."""
    import cv2  # noqa: F401
    from .compat import ensure_latentsync_importable
    from . import pipeline, tracking
    from .worker import resolve_mask_path

    ensure_latentsync_importable(cfg["ls_repo"])
    from latentsync.utils.image_processor import load_fixed_mask

    work = cfg["work"]
    tl, jobs = pipeline.chunk_jobs(cfg)
    chunks_dir = os.path.join(work, "chunks")
    missing = [c.name for c, k in jobs if not cache.is_complete(chunks_dir, c.name, k, verify=False)]
    if missing:
        raise RuntimeError(f"chunks not generated yet: {missing[:5]}{'...' if len(missing) > 5 else ''}")
    track = dict(np.load(os.path.join(work, "track.npz")))
    video_path = os.path.join(work, "video_cfr.mp4") if tl.normalized else cfg["video"]
    vi = media.probe_video(video_path)
    if vi.n != tl.n_src:
        raise RuntimeError(f"source has {vi.n} frames, timeline says {tl.n_src}")
    R = cfg["resolution"]
    keep = load_fixed_mask(R, resolve_mask_path(cfg["ls_repo"], cfg.get("mask_path", "latentsync/utils/mask.png")))
    keep = keep[0].numpy()
    alpha = lower_face_alpha(keep, cfg.get("cut_y", 0.45), cfg.get("full_y", 0.52))
    comp = Composer(alpha, mouth_protect_ramp(R))

    geom_ok = track.get("geom_ok_src", track["valid_src"])
    affine_src = tracking.affine_sequence(tracking.fill_invalid(track["lm3_src"], geom_ok), R)
    s_of_i = np.asarray(timeline.src_to_infer_map(tl.n_src, tl.rate, tl.n25, tl.irate), np.int64)
    why = bad_frames(track, alpha, affine_src, (vi.height, vi.width), s_of_i, cfg.get("hand_thr", 0.02),
                     cfg.get("hand_min_frames", 3))
    ramp = int(round(float(cfg.get("ramp_s", 0.2) * tl.rate)))
    w = passthrough_weights(why["bad"], ramp)

    ovals = track.get("oval_src")  # absent in work dirs prepared before the face-oval limit
    num, den = tl.rate.numerator, tl.rate.denominator
    mx = vi.matrix
    enc = ["ffmpeg", "-v", "error", "-y", "-nostdin", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
           f"{vi.width}x{vi.height}", "-r", f"{num}/{den}", "-i", "-", "-i", os.path.join(work, "audio_master.wav"),
           "-map", "0:v", "-map", "1:a",
           "-vf", f"scale=out_color_matrix={mx}:flags={media.SWS},format=yuv420p",
           "-colorspace", {"bt601": "smpte170m"}.get(mx, mx), "-color_primaries",
           {"bt601": "smpte170m"}.get(mx, mx), "-color_trc", {"bt601": "smpte170m"}.get(mx, mx),
           "-c:v", "libx264", "-crf", str(cfg.get("crf", 17)), "-preset", cfg.get("x264_preset", "medium"),
           "-video_track_timescale", str(num), "-c:a", "aac", "-b:a", "192k", out_path]
    p = subprocess.Popen(enc, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    t0 = time.time()
    starts = [(c.start, c.end, c.name) for c, _ in jobs]
    arr, rng = None, (0, 0)
    n_written, n_patched, shifts = 0, 0, []
    limit = tl.n_src if max_frames is None else min(tl.n_src, max_frames)
    try:
        for i, frame in enumerate(media.read_frames(video_path, vi.width, vi.height, mx)):
            if i >= limit:
                break
            if w[i] > 0:
                j = int(s_of_i[i])
                if not (rng[0] <= j < rng[1]):
                    s, e, name = next(x for x in starts if x[0] <= j < x[1])
                    arr, rng = cache.load(chunks_dir, name), (s, e)
                G = np.ascontiguousarray(arr[j - rng[0]])
                st = {}
                out = comp(frame, G, aligned_matrix(affine_src[i], R), float(w[i]), color=color, stats=st,
                           oval=ovals[i] if ovals is not None and cfg.get("oval_limit", True) else None)
                n_patched += 1
                if "shift" in st:
                    shifts.append(st["shift"])
            else:
                comp.reset()
                out = frame
            if frame_sink is not None:
                frame_sink(i, frame, out, float(w[i]))
            p.stdin.write(np.ascontiguousarray(out).tobytes())
            n_written += 1
    finally:
        p.stdin.close()
        err = p.stderr.read().decode(errors="replace")
        rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"encode failed rc={rc}: {err[-1500:]}")
    if n_written != limit:
        raise RuntimeError(f"wrote {n_written} of {limit} frames")

    def secs(mask):
        return [[round(a / float(tl.rate), 3), round(b / float(tl.rate), 3)]
                for a, b in tracking.invalid_intervals((~mask).tolist())]

    sh = np.array(shifts) if shifts else np.zeros((0, 3))
    info = {"frames": n_written, "patched": n_patched, "passthrough": int((w == 0).sum()),
            "ramped": int(((w > 0) & (w < 1)).sum()), "sec": round(time.time() - t0, 1),
            "fpsMode": tl.fps_mode, "inferRate": tl.infer_rate, "rate": tl.rate_src, "matrix": mx,
            "badIntervalsSec": secs(why["bad"]), "noFaceFrames": int(why["noFace"].sum()),
            "geometryFrames": int(why["geometry"].sum()), "handFrames": int(why["hand"].sum()),
            "handCoverMax": round(float(why["handCover"].max()), 3) if len(why["handCover"]) else 0.0,
            "fromBadInferenceFrames": int(why["fromBadInference"].sum()),
            "colorShiftLabMeanAbs": [round(float(v), 2) for v in np.abs(sh).mean(0)] if len(sh) else None,
            "out": out_path}
    if max_frames is None:
        info.update(pipeline.check_output(out_path, tl.n_src, tl.rate))
    with open(os.path.join(work, "compose.json"), "w") as f:
        json.dump(info, f, indent=2)
    np.savez(os.path.join(work, "compose_frames.npz"), weight=w, bad=why["bad"], hand_cover=why["handCover"],
             no_face=why["noFace"], geometry=why["geometry"], hand=why["hand"])
    return info
