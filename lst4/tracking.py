"""One continuous face-tracking pass over the whole source, then cached affine transforms and aligned faces.

Why one global pass: LatentSync's AlignRestore keeps a smoothing state (`p_bias`, affine_transform.py:136-143)
from frame to frame. If every chunk detects faces in its own process, that state resets at each chunk boundary
and the face crop jumps. Here detection runs once per source frame (at its real timestamp), and the 25 fps
transforms are computed in one sequential pass with upstream's own `transformation_from_points`.

Frames without a usable face (no detection, or smaller than LatentSync's threshold) are marked invalid. For
generation they borrow the nearest valid landmarks, so a 16-frame group can still run. Composition passes the
source frame through for them. Their intervals are logged.

Outputs (work dir):
  track.npz      lm3_src (n_src,3,2), valid_src (n_src,), bbox_src (n_src,4), affine25 (n25,2,3), valid25 (n25,)
  faces25.npy    (n25, R, R, 3) uint8, aligned faces as LatentSync's affine_transform returns them
"""
from __future__ import annotations

import os
import time
from typing import List, Sequence, Tuple

import numpy as np

from . import media


def detect_all(video: media.VideoInfo, model_path: str, log_every: int = 0):
    from .mp_face import MPFaceDetector, landmarks3

    det = MPFaceDetector(model_path=model_path)
    n = video.n
    lm3 = np.zeros((n, 3, 2), np.float32)
    bbox = np.zeros((n, 4), np.int32)
    valid = np.zeros(n, bool)
    last = -1
    count = 0
    t0 = time.time()
    for i, frame in enumerate(media.read_frames(video.path, video.width, video.height)):
        if i >= n:
            raise RuntimeError(f"decoder returned more frames than probed ({n})")
        ts = int(round(float(video.pts[i] - video.start) * 1000))
        ts = max(ts, last + 1)  # MediaPipe needs strictly increasing ms; sub-ms spacing only at > 1000 fps
        last = ts
        count += 1
        b, l106 = det.detect(frame, ts)
        if b is not None:
            lm3[i] = landmarks3(l106)
            bbox[i] = b
            valid[i] = True
        if log_every and (i + 1) % log_every == 0:
            print(f"  tracked {i + 1}/{n} frames, {(i + 1) / (time.time() - t0):.1f} fps", flush=True)
    if count != n:
        raise RuntimeError(f"decoded {count} frames, probed {n}")
    return lm3, bbox, valid


def fill_invalid(lm: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Nearest valid landmarks for invalid entries (ties prefer the earlier frame)."""
    if not valid.any():
        raise RuntimeError("no face found in any frame")
    idx = np.flatnonzero(valid)
    out = lm.copy()
    for i in np.flatnonzero(~valid):
        k = np.searchsorted(idx, i)
        cands = [idx[k - 1]] if k > 0 else []
        if k < len(idx):
            cands.append(idx[k])
        out[i] = lm[min(cands, key=lambda c: (abs(c - i), c))]
    return out


def invalid_intervals(valid: Sequence[bool]) -> List[Tuple[int, int]]:
    """[start, end) runs of invalid frames."""
    out, start = [], None
    for i, v in enumerate(valid):
        if not v and start is None:
            start = i
        if v and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(valid)))
    return out


def make_restorer(resolution: int, device: str = "cpu"):
    import torch
    from latentsync.utils.affine_transform import AlignRestore

    # fp32 on CPU: kornia's fp16 warp isn't supported there. On CUDA upstream uses fp16.
    return AlignRestore(resolution=resolution, device=device,
                        dtype=torch.float16 if device.startswith("cuda") else torch.float32)


def affine_sequence(lm3_seq: np.ndarray, resolution: int = 512) -> np.ndarray:
    """Upstream's smoothed similarity transforms over one continuous sequence (one p_bias chain)."""
    r = make_restorer(resolution)
    p_bias = None
    out = np.zeros((len(lm3_seq), 2, 3), np.float32)
    for k, pts in enumerate(lm3_seq):
        m, p_bias = r.transformation_from_points(pts.astype(np.float64), r.face_template, True, p_bias)
        out[k] = m
    return out


def warp_face(restorer, frame: np.ndarray, affine: np.ndarray, resolution: int) -> np.ndarray:
    """Same ops as AlignRestore.align_warp_face + ImageProcessor.affine_transform's resize, with a given matrix."""
    import cv2
    import kornia
    import torch
    from einops import rearrange

    img = rearrange(torch.from_numpy(np.ascontiguousarray(frame)).to(device=restorer.device, dtype=restorer.dtype),
                    "h w c -> c h w").unsqueeze(0)
    m = torch.from_numpy(affine).to(device=restorer.device, dtype=restorer.dtype).unsqueeze(0)
    face = kornia.geometry.transform.warp_affine(img, m, (restorer.face_size[1], restorer.face_size[0]),
                                                 mode="bilinear", padding_mode="fill",
                                                 fill_value=restorer.fill_value)
    face = rearrange(face.squeeze(0), "c h w -> h w c").cpu().numpy().astype(np.uint8)
    return cv2.resize(face, (resolution, resolution), interpolation=cv2.INTER_LANCZOS4)


def build(video: media.VideoInfo, src_of_25: Sequence[int], model_path: str, track_path: str, faces_path: str,
          resolution: int = 512, log_every: int = 250) -> dict:
    t0 = time.time()
    lm3, bbox, valid = detect_all(video, model_path, log_every)
    t_det = time.time() - t0
    s25 = np.asarray(src_of_25, np.int64)
    valid25 = valid[s25]
    lm25 = fill_invalid(lm3[s25], valid25)
    aff25 = affine_sequence(lm25, resolution)

    # Second decode pass: warp the selected source frames. A source frame can feed several 25 fps frames
    # (sources below 25 fps); s25 is non-decreasing, so one forward pass suffices.
    restorer = make_restorer(resolution)
    faces = np.lib.format.open_memmap(faces_path + ".tmp.npy", mode="w+", dtype=np.uint8,
                                      shape=(len(s25), resolution, resolution, 3))
    j = 0
    for i, frame in enumerate(media.read_frames(video.path, video.width, video.height)):
        while j < len(s25) and s25[j] == i:
            faces[j] = warp_face(restorer, frame, aff25[j], resolution)
            j += 1
        if j == len(s25):
            break
    if j != len(s25):
        raise RuntimeError(f"warped {j} of {len(s25)} faces")
    faces.flush()
    del faces
    os.replace(faces_path + ".tmp.npy", faces_path)
    np.savez(track_path + ".tmp.npz", lm3_src=lm3, bbox_src=bbox, valid_src=valid, affine25=aff25, valid25=valid25,
             src_of_25=s25)
    os.replace(track_path + ".tmp.npz", track_path)
    return {"detectSec": round(t_det, 1), "totalSec": round(time.time() - t0, 1),
            "validSrc": int(valid.sum()), "nSrc": int(len(valid)), "valid25": int(valid25.sum()), "n25": len(s25),
            "invalid25": invalid_intervals(valid25.tolist())}
