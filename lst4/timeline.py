"""Global timeline: source frames at their own rational rate, one 25 fps inference grid, exact counts.

Definitions (all exact, Fraction):
  D    = n_src / rate_src                         output duration; every source frame is delivered once
  n25  = ceil(D * 25)                             25 fps frames j = 0..n25-1 at t_j = j / 25 cover [0, D)
  src_of_25(j) = min(n_src - 1, floor(t_j * rate_src + 1/2))   nearest source frame, ties go up

The 25 fps grid replaces LatentSync's `ffmpeg -r 25 -crf 18` re-encode (latentsync/utils/util.py:46-59): no extra
encode, and the frame selection is a pure function we can test.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import List

INFER_FPS = 25


def half_up(x: Fraction) -> int:
    return math.floor(x + Fraction(1, 2))


def duration_of(n_src: int, rate: Fraction) -> Fraction:
    return Fraction(n_src) / rate


def n_infer_frames(n_src: int, rate: Fraction, fps: int = INFER_FPS) -> int:
    return math.ceil(duration_of(n_src, rate) * fps)


def src_index_for_infer(j: int, n_src: int, rate: Fraction, fps: int = INFER_FPS) -> int:
    return min(n_src - 1, half_up(Fraction(j, fps) * rate))


def infer_to_src_map(n_src: int, rate: Fraction, fps: int = INFER_FPS) -> List[int]:
    return [src_index_for_infer(j, n_src, rate, fps) for j in range(n_infer_frames(n_src, rate, fps))]


class DurationMismatch(ValueError):
    pass


def check_durations(video_dur: Fraction, audio_dur: Fraction, tol: Fraction, allow: bool) -> Fraction:
    """Returns audio - video. Raises unless |diff| <= tol or the caller allows it explicitly."""
    diff = audio_dur - video_dur
    if abs(diff) > tol and not allow:
        raise DurationMismatch(
            f"audio is {float(diff):+.3f} s longer than the video ({float(audio_dur):.3f} vs {float(video_dur):.3f} s). "
            f"Tolerance is {float(tol):.3f} s. Trim the inputs, or pass --allow-length-mismatch to pad/trim the audio "
            f"to the video length (the output always has the video's length).")
    return diff


@dataclass
class Timeline:
    n_src: int
    rate_src: str      # "30000/1001"
    duration: str      # exact seconds as a fraction
    n25: int
    src_of_25: List[int]
    video_start: str   # first frame pts in the (possibly normalized) source, seconds
    audio_offset: str  # audio start - video start, seconds (applied when the audio track was prepared)
    audio_sr: int
    audio_samples: int
    audio16k_samples: int
    normalized: bool

    @property
    def rate(self) -> Fraction:
        return Fraction(self.rate_src)

    @property
    def dur(self) -> Fraction:
        return Fraction(self.duration)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Timeline":
        return cls(**d)
