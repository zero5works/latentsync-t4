"""One global 50 Hz Whisper feature track with overlapping windows, and exact per-frame audio windows.

Upstream (a229c39) has two problems for long audio:
  1. latentsync/whisper/whisper/transcribe.py:101-128 encodes back-to-back 30 s windows (sample_skip = 3000 mel
     frames, no overlap). Features near every 30 s edge see one-sided context (issue #151 reports degradation).
  2. latentsync/whisper/audio2feature.py:88-103 `feature2chunks` appends before its stop check and returns
     n_rows / (50 / fps) + 2 windows (700 rows at 25 fps -> 352, not 350). The pipeline then plays the video
     backwards to fill the extra frames (lipsync_pipeline.py:281-310, `loop_video`).

Here:
  - The log-mel spectrogram is computed once over the whole track, exactly as upstream does. That matters:
    Whisper clamps it to (global max - 8), so per-file extraction would change the features.
  - 30 s windows start every `stride` mel frames (default 2400 = 24 s). Each 50 Hz row takes its features from the
    window where it has the most context on both sides. Real track edges don't count as missing context.
    Guaranteed context is (30 s - stride) / 2 per side: 3 s at the default (upstream: 0 s at every 30 s edge).
  - For audio of 30 s or less there is one window, and the result equals upstream bit for bit.
  - Per-frame windows come from upstream's own `get_sliced_feature` for exactly the requested frame indices.
"""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import numpy as np

N_FRAMES = 3000   # mel frames per Whisper window (30 s at 100 Hz)
ROWS = 1500       # encoder rows per window (50 Hz)
DEFAULT_STRIDE = 2400


def window_starts(n_mel: int, win: int = N_FRAMES, stride: int = DEFAULT_STRIDE) -> List[int]:
    if stride <= 0 or stride > win or stride % 2:
        raise ValueError("stride must be even and in (0, win]")
    if n_mel <= win:
        return [0]
    starts = list(range(0, n_mel - win, stride))
    last = starts[-1]
    if last + win < n_mel:
        starts.append(last + stride)
    return starts


def assign_rows(n_rows: int, starts_mel: Sequence[int], rows_per_window: int = ROWS) -> List[Tuple[int, int]]:
    """For each global row -> (window index, local row). Picks max(min(left margin, right margin)).

    Margins are measured to the window's edges. A window edge that is also a true track edge (row 0 or the last
    row) counts as unlimited context. Ties go to the earlier window.
    """
    out = []
    spans = []
    for s in starts_mel:
        a = s // 2
        b = min(a + rows_per_window, n_rows)  # exclusive; rows past the track end are padding
        spans.append((a, b))
    for r in range(n_rows):
        best, best_m = None, -1.0
        for w, (a, b) in enumerate(spans):
            if not (a <= r < b):
                continue
            left = math.inf if a == 0 else r - a
            right = math.inf if b == n_rows else (b - 1) - r
            m = min(left, right)
            if m > best_m:
                best, best_m = w, m
        if best is None:
            raise AssertionError(f"row {r} not covered")
        out.append((best, r - spans[best][0]))
    return out


def extract_global(model, audio16k_path: str, stride: int = DEFAULT_STRIDE, dtype=None):
    """Whisper encoder embeddings for the whole track: tensor (n_rows, n_layers + 1, n_state), float32.

    `model` is latentsync.whisper.whisper's Whisper. Uses upstream's own log_mel_spectrogram and pad_or_trim.
    """
    import torch
    from latentsync.whisper.whisper.audio import log_mel_spectrogram, pad_or_trim

    mel = log_mel_spectrogram(audio16k_path)
    n_mel = mel.shape[-1]
    n_rows = n_mel // 2
    starts = window_starts(n_mel, stride=stride)
    dev = next(model.parameters()).device
    dtype = dtype or (torch.float16 if dev.type == "cuda" else torch.float32)
    per_window = []
    with torch.no_grad():
        for s in starts:
            seg = pad_or_trim(mel[:, s:s + N_FRAMES], N_FRAMES).to(dev).to(dtype).unsqueeze(0)
            _, emb = model.encoder(seg, include_embeddings=True)       # (1, L, 1500, C) numpy
            per_window.append(emb.transpose(0, 2, 1, 3).squeeze(0))     # (1500, L, C), upstream's layout
    rows = assign_rows(n_rows, starts)
    feats = np.stack([per_window[w][k] for w, k in rows]).astype(np.float32)
    return torch.from_numpy(feats), {"n_mel": n_mel, "n_rows": n_rows, "starts_mel": starts, "stride": stride,
                                     "windows": len(starts)}


def upstream_concat(per_window_rows: Sequence[np.ndarray], starts_mel: Sequence[int], n_mel: int) -> np.ndarray:
    """What upstream's `_audio2feat` builds from back-to-back windows (for tests): window i keeps
    int((end - start) / 2) rows."""
    parts = []
    for emb, s in zip(per_window_rows, starts_mel):
        e = min(s + N_FRAMES, n_mel)
        parts.append(emb[: int((e - s) / 2)])
    return np.concatenate(parts, axis=0)


def upstream_feature2chunks_count(n_rows: int, fps: float) -> int:
    """Number of windows upstream's feature2chunks returns (copy of its loop, without the features)."""
    mult = 50.0 / fps
    i = 0
    n = 0
    while True:
        start_idx = int(i * mult)
        n += 1
        i += 1
        if start_idx > n_rows:
            break
    return n


def _slicer(embedding_dim: int, audio_feat_length=(2, 2)):
    """An Audio2Feature without a Whisper model: upstream's own slicing methods, attributes set by hand."""
    from latentsync.whisper.audio2feature import Audio2Feature

    a = Audio2Feature.__new__(Audio2Feature)
    a.embedding_dim, a.audio_feat_length, a.num_frames = embedding_dim, list(audio_feat_length), 16
    return a


def frame_windows(features, frame_indices: Sequence[int], fps: float = 25, audio_feat_length=(2, 2)):
    """Exactly len(frame_indices) audio windows, one per global inference frame, via upstream's get_sliced_feature
    (center row int(j * 50 / fps); fps is the inference rate: 25, or the source rate in native mode)."""
    import torch

    sl = _slicer(features.shape[-1], audio_feat_length)
    return torch.stack([sl.get_sliced_feature(features, int(j), fps)[0] for j in frame_indices])
