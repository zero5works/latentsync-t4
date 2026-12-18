"""M+ composition: exterior pixels exactly the source, passthrough, inverse-warp registration, source-rate output.

No MediaPipe: tracks are synthetic, so these run anywhere. The mask is LatentSync's real mask.png.
"""
import json
import os
import subprocess
from fractions import Fraction as F

import cv2
import numpy as np
import pytest

from conftest import needs_ls
from tiny_models import LS_DEFAULT

pytestmark = needs_ls
R = 256


@pytest.fixture(scope="module")
def keep():
    from lst4.compat import ensure_latentsync_importable
    ensure_latentsync_importable(LS_DEFAULT)
    from latentsync.utils.image_processor import load_fixed_mask
    return load_fixed_mask(R, os.path.join(LS_DEFAULT, "latentsync/utils/mask.png"))[0].numpy()


def test_lower_face_alpha_is_below_nose_and_inside_generated_region(keep):
    from lst4.compose import lower_face_alpha
    a = lower_face_alpha(keep, cut_y=0.45, full_y=0.52)
    assert a.max() == pytest.approx(1.0, abs=1e-3) and a.min() == 0.0
    assert (a[: int(np.ceil(0.45 * R))] == 0).all()           # eyes, brows, glasses, nose bridge: untouched
    assert (a[keep >= 0.5] == 0).all()                        # never outside LatentSync's generated region
    ys, xs = np.nonzero(a > 0)
    assert ys.min() >= 0.45 * R and ys.max() < 0.95 * R
    # no hard step at the boundary: alpha is ~0 next to the region edge
    edge = cv2.dilate((a > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) - (a > 0).astype(np.uint8)
    inner_edge = cv2.erode((a > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    ring = (a > 0) & (inner_edge == 0)
    assert a[ring].max() < 0.05 and edge.sum() > 0


def test_passthrough_weights_ramp():
    from lst4.compose import passthrough_weights
    bad = np.zeros(30, bool)
    bad[10:13] = True
    w = passthrough_weights(bad, 4)
    assert (w[10:13] == 0).all()
    assert w[0] == 1 and w[29] == 1
    np.testing.assert_allclose(w[5:10], [1, 0.8, 0.6, 0.4, 0.2])
    np.testing.assert_allclose(w[13:18], [0.2, 0.4, 0.6, 0.8, 1])
    assert (passthrough_weights(np.zeros(5, bool), 4) == 1).all()


def ellipse_oval(cx, cy, rx, ry, n=36):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([cx + rx * np.sin(t), cy - ry * np.cos(t)], 1).astype(np.float32)


def scaled_poly_mask(oval, shape, side=0.97, below=1.06):
    c = oval.mean(0)
    d = oval - c
    p = c + d * np.stack([np.full(len(d), side), np.where(d[:, 1] > 0, below, 1.0)], 1)
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
    return m > 0


def test_oval_limit_is_zero_outside_and_soft_inside():
    from lst4.compose import oval_limit
    oval = ellipse_oval(200, 150, 60, 80)
    m = oval_limit(oval, (100, 40, 320, 280))
    hard = scaled_poly_mask(oval - np.array([100, 40], np.float32), m.shape)
    assert (m[~hard] == 0).all()
    assert m.max() == pytest.approx(1.0, abs=1e-3)
    assert 0 < m[hard].min() < 0.2          # feathered edge, no hard step


def test_composer_stays_inside_face_oval(keep):
    from lst4.compose import Composer, lower_face_alpha, mouth_protect_ramp
    rng = np.random.RandomState(3)
    comp = Composer(lower_face_alpha(keep), mouth_protect_ramp(R))
    frame = rng.randint(0, 255, (360, 480, 3), dtype=np.uint8)
    G = rng.randint(0, 255, (R, R, 3), dtype=np.uint8)
    M = similarity(240, 170, 1.0, 0.0)
    wide = comp(frame, G, M, 1.0)
    oval = ellipse_oval(240, 190, 70, 120)                    # narrower than the generated region
    narrow = comp(frame, G, M, 1.0, oval=oval)
    ch_w, ch_n = (wide != frame).any(2), (narrow != frame).any(2)
    assert ch_n.sum() < ch_w.sum()                            # the silhouette cut something
    assert not (ch_n & ~scaled_poly_mask(oval, frame.shape[:2])).any()
    assert np.array_equal(comp(frame, G, M, 1.0, oval=np.full((36, 2), np.nan, np.float32)), wide)


def test_hand_needs_persistence():
    from lst4.compose import persistent
    f = np.array([0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1], bool)
    assert persistent(f, 3).tolist() == [0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1]
    assert persistent(f, 1).tolist() == f.tolist()
    assert not persistent(np.zeros(4, bool), 3).any()


def similarity(cx, cy, s, th, R=R):
    """Aligned (R x R) -> frame placement of a face centered at (cx, cy); returns source->aligned M (2x3)."""
    c, si = np.cos(th) * s, np.sin(th) * s
    A = np.array([[c, -si, cx - (c * R / 2 - si * R / 2)], [si, c, cy - (si * R / 2 + c * R / 2)], [0, 0, 1]])
    return np.linalg.inv(A)[:2]


def render(tex, M, shape, bg):
    """Frame whose pixels are tex sampled through M (source -> aligned), on top of bg."""
    f = bg.copy()
    m = cv2.warpAffine(np.ones(tex.shape[:2], np.uint8), M, (shape[1], shape[0]),
                       flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
    w = cv2.warpAffine(tex, M, (shape[1], shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    f[m] = w[m]
    return f


def test_composer_exterior_exact_and_passthrough(keep):
    from lst4.compose import Composer, lower_face_alpha, mouth_protect_ramp
    rng = np.random.RandomState(0)
    comp = Composer(lower_face_alpha(keep), mouth_protect_ramp(R))
    for k in range(6):
        frame = rng.randint(0, 255, (360, 480, 3), dtype=np.uint8)
        G = rng.randint(0, 255, (R, R, 3), dtype=np.uint8)
        M = similarity(200 + 15 * k, 170 - 5 * k, 0.9 + 0.05 * k, 0.1 * (k - 3))
        out = comp(frame, G, M, 1.0)
        a = cv2.warpAffine(comp.alpha, M, (480, 360), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        assert np.array_equal(out[a == 0], frame[a == 0])               # bit-exact outside the patch
        assert (out != frame).any(axis=2).sum() > 1000                  # and the patch did change pixels
        changed = np.argwhere((out != frame).any(axis=2))[:, ::-1].astype(np.float64)
        q = changed @ M[:, :2].T + M[:, 2]                              # changed pixels in aligned space
        assert q[:, 1].min() >= 0.45 * R - 1.5                           # never above the nose line
        assert np.array_equal(comp(frame, G, M, 0.0), frame)            # weight 0: untouched frame


def test_inverse_warp_follows_the_moving_head(keep):
    """A rigid textured 'face' moves (translation, zoom, roll). The generated face is the texture itself, made at
    another instant (frame j). M+ (frame i's own transform) puts it back exactly; reusing frame j's transform
    (what a 25 fps paste would do) misplaces it."""
    from lst4.compose import Composer, lower_face_alpha, mouth_protect_ramp
    rng = np.random.RandomState(1)
    tex = cv2.GaussianBlur(rng.randint(0, 255, (R, R, 3), dtype=np.uint8), (0, 0), 2)
    bg = rng.randint(0, 255, (360, 480, 3), dtype=np.uint8)
    comp = Composer(lower_face_alpha(keep), mouth_protect_ramp(R))
    Ms = [similarity(220 + 6 * t, 180 + 3 * t, 1.0 + 0.02 * t, 0.02 * t) for t in range(10)]
    errs_mp, errs_naive = [], []
    for i in range(1, 10):
        frame = render(tex, Ms[i], bg.shape, bg)
        a = cv2.warpAffine(comp.alpha, Ms[i], (480, 360), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) > 0.5
        good = comp(frame, tex, Ms[i], 1.0, color=False)
        naive = comp(frame, tex, Ms[i - 1], 1.0, color=False)
        errs_mp.append(np.abs(good.astype(int) - frame.astype(int))[a].mean())
        errs_naive.append(np.abs(naive.astype(int) - frame.astype(int))[a].mean())
    assert max(errs_mp) < 2.0                       # interpolation only
    assert min(errs_naive) > 5 * max(errs_mp)       # one 30 fps step of head motion is already visible


def test_hand_overlap(keep):
    from lst4.compose import hand_overlap, lower_face_alpha
    a = lower_face_alpha(keep)
    M = similarity(240, 180, 1.0, 0.0)
    inv = cv2.invertAffineTransform(M)
    mouth = np.array([R / 2, 0.66 * R]) @ inv[:, :2].T + inv[:, 2]
    hand = np.full((2, 21, 2), np.nan, np.float32)
    ang = np.linspace(0, 2 * np.pi, 21)
    hand[0] = mouth + np.stack([60 * np.cos(ang), 40 * np.sin(ang)], 1)
    assert hand_overlap(hand, M, a, (360, 480)) > 0.3
    far = hand.copy()
    far[0] = np.array([30, 30]) + np.stack([20 * np.cos(ang), 20 * np.sin(ang)], 1)
    assert hand_overlap(far, M, a, (360, 480)) == 0.0
    assert hand_overlap(np.full((2, 21, 2), np.nan, np.float32), M, a, (360, 480)) == 0.0


# ------------------------------------------------------------------------------------------- end to end

def ff(*a):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-nostdin", *a], check=True)


def make_workdir(tmp, rate: F, n_src=90, gap=(30, 36), hand=(55, 62)):
    """A work dir as prepare/generate would leave it, with a synthetic moving face track (no MediaPipe)."""
    from lst4 import cache, media, pipeline, timeline
    from lst4.plan import plan_chunks
    work = os.path.join(tmp, f"w{rate.numerator}")
    os.makedirs(work)
    src = os.path.join(tmp, f"src_{rate.numerator}.mp4")
    ff("-f", "lavfi", "-i", f"testsrc2=size=480x360:rate={rate.numerator}/{rate.denominator}",
       "-f", "lavfi", "-i", "sine=f=440:r=48000", "-frames:v", str(n_src), "-t", str(float(n_src / rate)),
       "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", src)
    vi = media.probe_video(src)
    assert vi.n == n_src and vi.rate == rate
    dur = timeline.duration_of(n_src, rate)
    aud = media.probe_audio(src)
    n_master = media.prepare_audio(aud, vi.start, dur, os.path.join(work, "audio_master.wav"))
    s25 = timeline.infer_to_src_map(n_src, rate)
    tl = timeline.Timeline(n_src=n_src, rate_src=str(rate), duration=str(dur), n25=len(s25), src_of_25=s25,
                           video_start=str(vi.start), audio_offset="0", audio_sr=aud.sample_rate,
                           audio_samples=n_master, audio16k_samples=0, normalized=False)
    media.write_json(os.path.join(work, "timeline.json"), tl.to_dict())
    # moving head: brows/nose triangle drifting and zooming; a faceless gap and a hand pass
    t = np.arange(n_src)
    cx, cy, s = 240 + 40 * np.sin(t / 9), 150 + 15 * np.cos(t / 7), 1.0 + 0.15 * np.sin(t / 13)
    lm3 = np.stack([np.stack([cx - 45 * s, cy - 40 * s], 1), np.stack([cx + 45 * s, cy - 40 * s], 1),
                    np.stack([cx, cy + 15 * s], 1)], 1).astype(np.float32)
    valid = np.ones(n_src, bool)
    valid[gap[0]:gap[1]] = False
    hands = np.full((n_src, 2, 21, 2), np.nan, np.float32)
    ang = np.linspace(0, 2 * np.pi, 21)
    for i in range(*hand):
        hands[i, 0] = np.array([cx[i], cy[i] + 75 * s[i]]) + np.stack([70 * np.cos(ang), 45 * np.sin(ang)], 1)
    from lst4 import tracking
    v25 = valid[np.array(s25)]
    aff25 = tracking.affine_sequence(tracking.fill_invalid(lm3[np.array(s25)], v25), R)
    ovals = np.stack([ellipse_oval(cx[i], cy[i] + 30 * s[i], 85 * s[i], 120 * s[i]) for i in range(n_src)])
    np.savez(os.path.join(work, "track.npz"), lm3_src=lm3, valid_src=valid, geom_ok_src=valid, hands_src=hands,
             oval_src=ovals,
             bbox_src=np.zeros((n_src, 4), np.int32), affine25=aff25, valid25=v25, src_of_25=np.array(s25))
    media.write_json(os.path.join(work, "prepare.json"),
                     {"inputs": {"video": "x", "audio": "x"}, "sha256": {"faces25": "x"}})
    cfg = {"work": work, "ls_repo": LS_DEFAULT, "video": src, "chunk": 32, "resolution": R, "steps": 2,
           "guidance": 1.5, "seed": 1, "dtype": "fp32", "deepcache": False, "vae_slicing": True, "ref_frames": None,
           "model_sha": {"unet": "x"}, "crf": 17, "x264_preset": "ultrafast"}
    _, jobs = pipeline.chunk_jobs(cfg)
    rng = np.random.RandomState(0)
    for c, key in jobs:  # "generated" faces: a bright magenta-ish face so changes are obvious
        arr = np.clip(rng.normal([200, 60, 180], 20, (c.owned, R, R, 3)), 0, 255).astype(np.uint8)
        cache.save(os.path.join(work, "chunks"), c.name, arr, key, {})
    assert len(plan_chunks(tl.n25, 32)) == len(jobs)
    return cfg, tl, lm3


@pytest.mark.parametrize("rate", [F(30000, 1001), F(30)])
def test_compose_end_to_end_source_rate(tmp_path, keep, rate):
    from lst4 import compose as C
    from lst4 import tracking
    cfg, tl, lm3 = make_workdir(str(tmp_path), rate)
    ovals = np.load(os.path.join(cfg["work"], "track.npz"))["oval_src"]
    affine_src = tracking.affine_sequence(tracking.fill_invalid(lm3, np.load(
        os.path.join(cfg["work"], "track.npz"))["geom_ok_src"]), R)
    alpha = C.lower_face_alpha(keep)
    seen = {"n": 0, "exterior_violations": 0, "pass_changed": 0, "patched": 0, "above_nose": 0}

    def sink(i, src, out, w):
        seen["n"] += 1
        changed = (out != src).any(axis=2)
        if w == 0:
            seen["pass_changed"] += int(changed.sum())
            return
        M = C.aligned_matrix(affine_src[i], R)
        a = cv2.warpAffine(alpha, M, (src.shape[1], src.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        seen["exterior_violations"] += int((changed & (a == 0)).sum())
        seen["exterior_violations"] += int((changed & ~scaled_poly_mask(ovals[i], src.shape[:2])).sum())
        if changed.any():
            seen["patched"] += 1
            pts = np.argwhere(changed)[:, ::-1].astype(np.float64)
            q = pts @ M[:, :2].T + M[:, 2]
            seen["above_nose"] += int((q[:, 1] < 0.45 * R - 1.5).sum())

    out = str(tmp_path / f"out_{rate.numerator}.mp4")
    info = C.compose(cfg, out, frame_sink=sink)
    assert seen["n"] == tl.n_src == info["outFrames"] and info["framesMatch"]
    assert seen["exterior_violations"] == 0           # before encoding: outside the mask == source, exactly
    assert seen["pass_changed"] == 0                  # passthrough frames are the source, exactly
    assert seen["above_nose"] == 0
    assert seen["patched"] >= tl.n_src - 40
    assert info["ptsMonotonic"] and abs(info["avEndSkewFrames"]) <= 1
    assert F(info["outRate"]) == rate
    assert info["noFaceFrames"] == 6 and info["handFrames"] >= 5
    # the faceless gap and the hand pass both pass through, with ramps around them
    fr = np.load(os.path.join(cfg["work"], "compose_frames.npz"))
    assert (fr["weight"][30:36] == 0).all() and (fr["weight"][55:62] == 0).all()
    assert 0 < fr["weight"][28] < 1 and 0 < fr["weight"][37] < 1


def test_src_to_infer_map_native_is_identity():
    from lst4 import timeline as T
    r = F(30000, 1001)
    n = 300
    assert T.src_to_infer_map(n, r, n, r) == list(range(n))
    m = T.src_to_infer_map(n, r, T.n_infer_frames(n, r), 25)
    assert m[0] == 0 and all(b - a in (0, 1) for a, b in zip(m, m[1:]))
    assert T.infer_rate_for("native", r) == r and T.infer_rate_for("keep", r) == 25
