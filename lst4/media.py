"""ffprobe/ffmpeg helpers: exact frame timestamps, VFR detection, VFR->CFR normalization, streamed frame reading.

Every rate and timestamp is a fractions.Fraction. Treating 30000/1001 as 30 drifts 0.09 s (2.7 frames) over 90 s.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterator, List, Optional, Sequence, Tuple

import numpy as np

STANDARD_RATES = [Fraction(24000, 1001), Fraction(24), Fraction(25), Fraction(30000, 1001), Fraction(30),
                  Fraction(50), Fraction(60000, 1001), Fraction(60)]
# swscale defaults round and subsample chroma loosely; in media-engine the default path shifted BGR by up to 1.8 levels.
SWS = "accurate_rnd+full_chroma_int"


def run(cmd: Sequence[str], **kw) -> subprocess.CompletedProcess:
    p = subprocess.run(list(cmd), capture_output=True, **kw)
    if p.returncode != 0:
        err = p.stderr.decode(errors="replace") if isinstance(p.stderr, bytes) else p.stderr
        raise RuntimeError(f"command failed (rc={p.returncode}): {' '.join(cmd)[:200]}\n{err[-2000:]}")
    return p


def sha256_file(path: str, bufsize: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bufsize), b""):
            h.update(b)
    return h.hexdigest()


def sha256_file_cached(path: str, cache_dir: str) -> str:
    """Hash large files (5 GB UNet) once per (path, size, mtime)."""
    st = os.stat(path)
    key = hashlib.sha256(f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:24]
    os.makedirs(cache_dir, exist_ok=True)
    c = os.path.join(cache_dir, key + ".sha256")
    if os.path.exists(c):
        return open(c).read().strip()
    h = sha256_file(path)
    atomic_write_text(c, h)
    return h


def atomic_write_text(path: str, text: str) -> None:
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json(path: str, obj) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, default=str) + "\n")


@dataclass
class VideoInfo:
    path: str
    width: int          # decoded (rotation applied)
    height: int
    pts: List[Fraction]  # presentation time of every decoded frame, seconds, sorted, relative to the container
    rate: Fraction       # nominal constant rate
    cfr: bool
    start: Fraction      # first frame pts (seconds)
    max_jitter: Fraction  # max |delta - 1/rate|, seconds
    color_space: Optional[str] = None  # ffprobe color_space tag (bt709, smpte170m, ...), None if untagged

    @property
    def n(self) -> int:
        return len(self.pts)

    @property
    def matrix(self) -> str:
        """YUV<->RGB matrix used for both decoding and encoding, so untouched pixels survive the round trip.
        Untagged: bt709 for HD (height >= 720), else bt601 (ffmpeg's own convention)."""
        m = {"bt709": "bt709", "smpte170m": "bt601", "bt470bg": "bt601", "fcc": "fcc", "smpte240m": "smpte240m",
             "bt2020nc": "bt2020", "bt2020c": "bt2020"}.get(self.color_space or "")
        return m or ("bt709" if min(self.width, self.height) >= 720 else "bt601")


@dataclass
class AudioInfo:
    path: str
    stream_index: int
    sample_rate: int
    channels: int
    start: Fraction
    duration: Fraction


def snap_rate(r: Fraction, tol: float = 2e-4) -> Fraction:
    best = min(STANDARD_RATES, key=lambda s: abs(float(r / s) - 1))
    return best if abs(float(r / best) - 1) < tol else r


def classify_cfr(pts: Sequence[Fraction], rate: Fraction, tb: Fraction = Fraction(0),
                 tol_frac: float = 0.02) -> Tuple[bool, Fraction]:
    """CFR if every frame interval is within max(tol_frac / rate, one time-base tick) of 1/rate.
    Containers with coarse time bases (MKV: 1 ms) round 30 fps intervals to 33/34 ms; that is still CFR.
    Returns (cfr, max_jitter)."""
    if len(pts) < 2:
        return True, Fraction(0)
    dur = 1 / rate
    jit = max(abs((b - a) - dur) for a, b in zip(pts, pts[1:]))
    return jit <= max(dur * Fraction(tol_frac).limit_denominator(1000), tb), jit


def nominal_rate(pts: Sequence[Fraction], r_frame_rate: Optional[Fraction], tb: Fraction = Fraction(0)) -> Fraction:
    """The source's intended rate.

    1. If the mean interval over the whole clip matches a standard rate within 0.02 %, use it (CFR files, also
       with coarse time bases).
    2. Else if the median interval is within one time-base tick of a standard rate's interval, use that
       (VFR files: dropped or held frames shift the mean, not the median).
    3. Else the mean rate as a fraction.
    """
    if len(pts) < 2:
        if not r_frame_rate:
            raise ValueError("cannot infer frame rate from a single frame")
        return snap_rate(r_frame_rate)
    span = pts[-1] - pts[0]
    if span <= 0:
        raise ValueError("non-increasing timestamps")
    mean_rate = (len(pts) - 1) / span
    best = min(STANDARD_RATES, key=lambda s: abs(float(mean_rate / s) - 1))
    if abs(float(mean_rate / best) - 1) < 2e-4:  # 30 vs 30000/1001 differ by 1e-3
        return best
    d = sorted(b - a for a, b in zip(pts, pts[1:]))
    med = d[len(d) // 2]
    best = min(STANDARD_RATES, key=lambda s: abs(med - 1 / s))
    if abs(med - 1 / best) <= tb + Fraction(1, 10 ** 7):
        return best
    return mean_rate.limit_denominator(100000)


def _probe_json(args: Sequence[str]) -> dict:
    return json.loads(run(["ffprobe", "-v", "error", "-of", "json", *args]).stdout)


def probe_video(path: str) -> VideoInfo:
    s = _probe_json(["-select_streams", "v:0", "-show_entries",
                     "stream=width,height,time_base,r_frame_rate,color_space:stream_side_data=rotation", path])["streams"]
    if not s:
        raise ValueError(f"no video stream: {path}")
    s = s[0]
    w, h = int(s["width"]), int(s["height"])
    rot = 0
    for sd in s.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(sd["rotation"])
    if rot % 180:
        w, h = h, w
    tb = Fraction(s["time_base"])
    rfr = Fraction(s["r_frame_rate"]) if s.get("r_frame_rate", "0/0") != "0/0" else None
    # Decoded frames, not packets: edit lists can hide packets. best_effort_timestamp is what the decoder outputs.
    out = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
               "frame=best_effort_timestamp", "-of", "csv=p=0", path]).stdout.decode().split()
    ticks = sorted(int(x.strip(",")) for x in out if x.strip(",") not in ("", "N/A"))
    if not ticks:
        raise ValueError(f"no decodable frames: {path}")
    if len(set(ticks)) != len(ticks):
        raise ValueError(f"duplicate frame timestamps in {path}; normalize first")
    pts = [t * tb for t in ticks]
    rate = nominal_rate(pts, rfr, tb)
    cfr, jit = classify_cfr(pts, rate, tb)
    cs = s.get("color_space")
    return VideoInfo(path=path, width=w, height=h, pts=pts, rate=rate, cfr=cfr, start=pts[0], max_jitter=jit,
                     color_space=None if cs in (None, "unknown", "reserved") else cs)


def probe_audio(path: str) -> Optional[AudioInfo]:
    s = _probe_json(["-select_streams", "a:0", "-show_entries",
                     "stream=index,sample_rate,channels,start_pts,time_base,duration_ts,duration", path])["streams"]
    if not s:
        return None
    s = s[0]
    tb = Fraction(s.get("time_base", "1/1"))
    start = Fraction(int(s.get("start_pts", 0) or 0)) * tb
    if s.get("duration_ts") not in (None, "N/A"):
        dur = Fraction(int(s["duration_ts"])) * tb
    elif s.get("duration") not in (None, "N/A"):
        dur = Fraction(s["duration"]).limit_denominator(10 ** 6)
    else:
        dur = Fraction(_probe_json(["-show_entries", "format=duration", path])["format"]["duration"]
                       ).limit_denominator(10 ** 6)
    return AudioInfo(path=path, stream_index=int(s["index"]), sample_rate=int(s["sample_rate"]),
                     channels=int(s["channels"]), start=start, duration=dur)


def normalize_to_cfr(src: str, dst: str, rate: Fraction) -> None:
    """VFR -> CFR once, lossless (x264 qp 0), video only, MP4 with a time base of exactly 1/rate per frame.
    Frames are duplicated/dropped by ffmpeg at `rate`."""
    run(["ffmpeg", "-v", "error", "-y", "-nostdin", "-i", src, "-map", "0:v:0", "-fps_mode", "cfr",
         "-r", f"{rate.numerator}/{rate.denominator}", "-c:v", "libx264", "-preset", "veryfast", "-qp", "0",
         "-video_track_timescale", str(rate.numerator), "-an", dst])


def read_frames(path: str, width: int, height: int, matrix: Optional[str] = None) -> Iterator[np.ndarray]:
    """Decoded frames in presentation order, RGB uint8, one at a time (O(1) memory). No rate conversion.
    `matrix` fixes the YUV->RGB matrix (use the same one when encoding)."""
    mx = f":in_color_matrix={matrix}" if matrix else ""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-map", "0:v:0", "-fps_mode", "passthrough",
           "-vf", f"scale=flags={SWS}{mx},format=rgb24", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    size = width * height * 3
    early = False
    try:
        while True:
            buf = p.stdout.read(size)
            if not buf:
                break
            if len(buf) != size:
                raise RuntimeError(f"short frame read ({len(buf)} of {size} bytes)")
            try:
                yield np.frombuffer(buf, np.uint8).reshape(height, width, 3)
            except GeneratorExit:  # the consumer stopped early: not a decode error
                early = True
                raise
    finally:
        if early:
            p.kill()
        p.stdout.close()
        err = p.stderr.read().decode(errors="replace")
        rc = p.wait()
        if not early and rc not in (0, None):
            raise RuntimeError(f"ffmpeg decode failed rc={rc}: {err[-1000:]}")


def prepare_audio(src: AudioInfo, video_start: Fraction, n_samples_at: Fraction, out_path: str,
                  sample_rate: Optional[int] = None, mono: bool = False) -> int:
    """Write one continuous PCM track aligned to the first video frame and exactly `duration` seconds long.

    offset = audio start - video start. Positive: pad silence in front. Negative: drop the leading samples.
    The track is padded with silence or trimmed at the end to round(duration * rate) samples.
    Returns the sample count.
    """
    sr = sample_rate or src.sample_rate
    n = int(n_samples_at * sr + Fraction(1, 2))  # round half up, exact
    off = src.start - video_start
    filt = []
    if sr != src.sample_rate:
        filt.append(f"aresample={sr}:resampler=soxr" if _has_soxr() else f"aresample={sr}")
    if off > 0:
        filt.append(f"adelay=delays={int(off * sr + Fraction(1, 2))}S:all=1")
    elif off < 0:
        filt.append(f"atrim=start_sample={int(-off * sr + Fraction(1, 2))},asetpts=PTS-STARTPTS")
    filt.append(f"apad=whole_len={n},atrim=end_sample={n}")
    cmd = ["ffmpeg", "-v", "error", "-y", "-nostdin", "-i", src.path, "-map", f"0:{src.stream_index}",
           "-af", ",".join(filt)]
    if mono:
        cmd += ["-ac", "1"]
    cmd += ["-c:a", "pcm_s16le", out_path]
    run(cmd)
    return n


_SOXR = None


def _has_soxr() -> bool:
    global _SOXR
    if _SOXR is None:
        p = subprocess.run(["ffmpeg", "-hide_banner", "-buildconf"], capture_output=True, text=True)
        _SOXR = "libsoxr" in p.stdout
    return _SOXR


def count_wav_samples(path: str) -> int:
    import soundfile as sf
    return sf.info(path).frames
