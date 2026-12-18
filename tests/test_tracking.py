import numpy as np
import pytest
import torch

from conftest import needs_ls
from lst4 import tracking
from lst4.mp_face import MPFaceDetector, landmarks3, lmk106_from_mp


def test_fill_invalid_and_intervals():
    lm = np.arange(6 * 3 * 2, dtype=np.float32).reshape(6, 3, 2)
    valid = np.array([False, True, False, False, True, False])
    f = tracking.fill_invalid(lm, valid)
    assert np.array_equal(f[0], lm[1]) and np.array_equal(f[2], lm[1]) and np.array_equal(f[3], lm[4])
    assert np.array_equal(f[5], lm[4])
    assert tracking.invalid_intervals(valid.tolist()) == [(0, 1), (2, 4), (5, 6)]
    with pytest.raises(RuntimeError):
        tracking.fill_invalid(lm, np.zeros(6, bool))


def test_detector_requires_increasing_timestamps():
    class LM:
        def detect_for_video(self, img, ts):
            self.ts = ts
            return type("R", (), {"face_landmarks": []})()

    class MP:
        class ImageFormat:
            SRGB = 0

        @staticmethod
        def Image(image_format, data):
            return data

    d = MPFaceDetector.__new__(MPFaceDetector)
    d._mp, d._lm, d._fps, d._i, d._last_ts = MP, LM(), 25.0, 0, None
    frame = np.zeros((8, 8, 3), np.uint8)
    assert d.detect(frame, 0) == (None, None)
    d.detect(frame, 33)
    d.detect(frame, 67)                             # 29.97 fps steps
    assert d._lm.ts == 67
    with pytest.raises(ValueError):
        d.detect(frame, 67)


def _fake_points(k):
    rng = np.random.RandomState(k)
    P = np.zeros((478, 2))
    P[:] = [500, 700]
    for idx in (63, 107, 300, 334, 296, 336, 129, 197, 275, 358):
        P[idx] = [500, 700] + rng.randn(2) * 3
    P[[63, 107]] += [-90, -60]
    P[[300, 334, 296, 336]] += [90, -60]
    P[[129, 197, 275, 358]] += [0, 40]
    P += [k * 2.5, k * 1.5]                         # slow head motion
    return P


@needs_ls
def test_affine_and_warp_match_upstream_image_processor():
    """Global pass (our affine_sequence + warp_face) == upstream ImageProcessor.affine_transform frame by frame,
    including the p_bias smoothing chain."""
    from latentsync.utils.affine_transform import AlignRestore
    import os
    from latentsync.utils.image_processor import ImageProcessor, load_fixed_mask
    from tiny_models import LS_DEFAULT

    rng = np.random.RandomState(0)
    frames = [rng.randint(0, 255, (1080, 1000, 3), dtype=np.uint8) for _ in range(5)]
    l106 = [lmk106_from_mp(_fake_points(k)) for k in range(5)]

    ip = ImageProcessor(256, device="cpu",
                        mask_image=load_fixed_mask(256, os.path.join(LS_DEFAULT, "latentsync/utils/mask.png")))
    ip.restorer = AlignRestore(resolution=256, device="cpu", dtype=torch.float32)
    it = iter(l106)
    ip.face_detector = lambda img: ((0, 0, 100, 100), next(it))
    up = [ip.affine_transform(f) for f in frames]  # (face c h w, box, matrix)

    lm3 = np.stack([landmarks3(l) for l in l106]).astype(np.float32)
    aff = tracking.affine_sequence(lm3, 256)
    r = tracking.make_restorer(256)
    for k, f in enumerate(frames):
        np.testing.assert_allclose(aff[k], up[k][2].squeeze(0).numpy(), rtol=0, atol=1e-5)
        ours = tracking.warp_face(r, f, aff[k], 256)
        theirs = up[k][0].permute(1, 2, 0).numpy()
        assert np.abs(ours.astype(int) - theirs.astype(int)).max() <= 1
