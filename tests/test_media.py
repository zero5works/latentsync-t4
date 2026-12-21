import subprocess
from fractions import Fraction as F

import numpy as np
import pytest
import soundfile as sf

from lst4 import media, timeline


def ff(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-nostdin", *args], check=True)


@pytest.fixture(scope="module")
def ntsc(tmp_path_factory):
    p = str(tmp_path_factory.mktemp("v") / "ntsc.mp4")
    # exactly 100 frames at 30000/1001 + a 1 kHz tone
    ff("-f", "lavfi", "-i", "testsrc2=size=160x96:rate=30000/1001", "-f", "lavfi", "-i", "sine=f=1000:r=48000",
       "-frames:v", "100", "-t", str(100 * 1001 / 30000), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", p)
    return p


def test_probe_ntsc_exact(ntsc):
    v = media.probe_video(ntsc)
    assert v.n == 100 and v.rate == F(30000, 1001) and v.cfr
    assert (v.width, v.height) == (160, 96)
    assert all(b > a for a, b in zip(v.pts, v.pts[1:]))
    frames = list(media.read_frames(ntsc, v.width, v.height))
    assert len(frames) == 100 and frames[0].shape == (96, 160, 3)


def test_vfr_detected_and_normalized(tmp_path):
    src = str(tmp_path / "vfr.mp4")
    # drop every 4th frame and keep the original timestamps -> irregular intervals
    ff("-f", "lavfi", "-i", "testsrc2=size=160x96:rate=30", "-vf", "select='not(eq(mod(n\\,4)\\,1))'",
       "-fps_mode", "vfr", "-frames:v", "60", "-c:v", "libx264", "-pix_fmt", "yuv420p", src)
    v = media.probe_video(src)
    assert not v.cfr and v.n == 60
    assert v.rate == F(30)                          # median interval, not the 22.5 fps mean
    dst = str(tmp_path / "cfr.mp4")
    media.normalize_to_cfr(src, dst, F(30))
    c = media.probe_video(dst)
    assert c.cfr and c.rate == F(30)
    assert abs(c.n - round(float(v.pts[-1] - v.pts[0]) * 30) - 1) <= 1


@pytest.mark.parametrize("offset_ms", [0, 120, -80])
def test_prepare_audio_exact_length_and_offset(tmp_path, offset_ms):
    sr = 48000
    n = sr * 2
    x = np.zeros(n, np.float32)
    x[sr // 2] = 0.9                                 # click at 0.5 s of the audio stream
    p = str(tmp_path / "a.wav")
    sf.write(p, x, sr)
    a = media.probe_audio(p)
    a.start = F(offset_ms, 1000)                     # pretend the stream starts offset after the video
    dur = F(3003, 2000)                              # 1.5015 s: 45 frames at 29.97
    out = str(tmp_path / "o.wav")
    got = media.prepare_audio(a, F(0), dur, out)
    y, sr2 = sf.read(out)
    assert sr2 == sr and len(y) == got == int(dur * sr + F(1, 2))
    peak = int(np.argmax(np.abs(y)))
    assert abs(peak - (sr // 2 + offset_ms * sr // 1000)) <= 1
    out16 = str(tmp_path / "o16.wav")
    assert media.prepare_audio(a, F(0), dur, out16, sample_rate=16000, mono=True) == int(dur * 16000 + F(1, 2))


def test_src_map_against_decoded_timestamps(ntsc):
    v = media.probe_video(ntsc)
    m = timeline.infer_to_src_map(v.n, v.rate)
    for j, i in enumerate(m):
        t = F(j, 25)
        if i == v.n - 1:                            # past the last frame's instant: clipped to the last frame
            assert t < v.n / v.rate
            continue
        assert abs((v.pts[i] - v.start) - t) <= F(1001, 60000) + F(1, 10 ** 6)


def test_coarse_timebase_is_still_cfr(tmp_path):
    p = str(tmp_path / "ms.mkv")                    # MKV: 1 ms time base, intervals 33/34 ms
    ff("-f", "lavfi", "-i", "testsrc2=size=160x96:rate=30000/1001", "-frames:v", "90", "-c:v", "libx264",
       "-pix_fmt", "yuv420p", p)
    v = media.probe_video(p)
    assert v.cfr and v.rate == F(30000, 1001) and v.n == 90


@pytest.mark.parametrize("audio_sec,sign", [(1.2, 1), (0.8, -1)])
def test_av_end_skew_sign_is_audio_minus_video(tmp_path, audio_sec, sign):
    """avEndSkewMs = audio end - video end: audio longer than the picture is positive, shorter is negative."""
    from lst4 import pipeline
    p = str(tmp_path / "av.mov")
    ff("-f", "lavfi", "-t", "1", "-i", "testsrc2=size=160x96:rate=30",
       "-f", "lavfi", "-t", str(audio_sec), "-i", "sine=f=1000:r=48000",
       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", p)
    r = pipeline.check_output(p, 30, 30)
    assert r["framesMatch"] and abs(r["videoEndSec"] - 1.0) < 1e-6
    assert r["avEndSkewMs"] == pytest.approx(r["audioEndSec"] * 1000 - r["videoEndSec"] * 1000, abs=0.01)
    assert r["avEndSkewMs"] == pytest.approx(sign * 200, abs=5)
