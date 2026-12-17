"""MediaPipe face detector for LatentSync 1.6, in place of InsightFace buffalo_l.

Why: LatentSync detects faces with InsightFace buffalo_l (det_10g + 2d106det). Those models are licensed for
non-commercial use only. MediaPipe FaceLandmarker code and model are Apache-2.0.

LatentSync's alignment reads only three points (latentsync/utils/image_processor.py, affine_transform):
  left brow center  = mean(lmk106[[43, 48, 49, 51, 50]])
  right brow center = mean(lmk106[101:106])
  nose center       = mean(lmk106[[74, 77, 83, 86]])
The box is only used to check that a face exists. This module builds those three points from MediaPipe's 478
landmarks with convex weights and returns them in the (bbox, lmk106) shape LatentSync expects.

The weights were fitted with NNLS (w >= 0, sum 1) against InsightFace on one speaker, 363 frames at 25 fps:
  median point error 2.6 / 2.5 / 3.3 px (p95 5.7 / 5.4 / 7.9); median crop corner offset 6.9 px (crop ~432 px);
  crop jitter (second difference of corners, median) InsightFace 6.48 px -> MediaPipe 2.98 px.
One speaker only. On another face, the same comparison should run again before trusting the alignment.
"""
import sys
import types

import numpy as np

# MediaPipe face mesh index -> weight
BROW_A = {63: 0.5555, 107: 0.4445}                                   # brow on the image's left (lmk106 43..51)
BROW_B = {300: 0.2445, 334: 0.2527, 296: 0.162, 336: 0.3408}         # brow on the image's right (lmk106 101..105)
NOSE = {129: 0.3465, 197: 0.0628, 275: 0.3745, 358: 0.2162}          # nose center (lmk106 74, 77, 83, 86)
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176,
             149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
IDX_BROW_A = [43, 48, 49, 50, 51]
IDX_BROW_B = [101, 102, 103, 104, 105]
IDX_NOSE = [74, 77, 83, 86]
MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"  # face_landmarker.task float16/1

# v1 path only (run_ls16.py, upstream LipsyncPipeline): frame rate of the frames the detector sees there. v2 (lst4)
# calls MPFaceDetector.detect() with each frame's real presentation timestamp instead. LipsyncPipeline reads the input with
# read_video(video_path, use_decord=False) (lipsync_pipeline.py:368 at a229c39), and read_video's default
# change_fps=True re-encodes it with `ffmpeg -r 25` first (latentsync/utils/util.py:53). So a 30 or 60 fps source
# still arrives here at 25 fps, and the VIDEO-mode timestamps must step by 40 ms. Reading the source file's fps
# would be wrong for this pipeline. Pass fps only if you feed frames that were not resampled.
LATENTSYNC_FPS = 25


def combine(P, w):
    """P: (478, 2) pixels; w: {index: weight} -> (2,)"""
    idx = list(w)
    return (P[idx] * np.array([w[i] for i in idx])[:, None]).sum(0)


def lmk106_from_mp(P):
    """(106, 2) array with the three points at the indices LatentSync reads. Unused indices hold the nose center
    (kept finite; LatentSync doesn't read them)."""
    a, b, n = combine(P, BROW_A), combine(P, BROW_B), combine(P, NOSE)
    L = np.repeat(n[None], 106, 0).astype(np.float32)
    L[IDX_BROW_A] = a
    L[IDX_BROW_B] = b
    L[IDX_NOSE] = n
    return L


def bbox_from_mp(P, w, h):
    """(x1, y1, x2, y2) from the face oval, clipped to the frame, integers."""
    q = P[FACE_OVAL]
    x1, y1 = np.floor(q.min(0)).astype(int)
    x2, y2 = np.ceil(q.max(0)).astype(int)
    return max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))


class MPFaceDetector:
    """Replaces latentsync.utils.face_detector.FaceDetector. Frames arrive in order (affine_transform_video);
    MediaPipe runs in VIDEO mode with timestamps from the frame index and the rate of the frames it receives
    (fps, default LATENTSYNC_FPS). Input is RGB uint8 (read_video)."""

    def __init__(self, device="cuda", model_path=None, fps=LATENTSYNC_FPS):
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision

        if model_path is None:
            raise ValueError("model_path is required (face_landmarker.task)")
        self._mp = mp
        opts = vision.FaceLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_path=str(model_path),
                                                                         delegate=mpp.BaseOptions.Delegate.CPU),
                                            running_mode=vision.RunningMode.VIDEO, num_faces=1)
        self._lm = vision.FaceLandmarker.create_from_options(opts)
        fps = float(fps)
        if not fps > 0:
            raise ValueError(f"fps must be > 0, got {fps}")
        self._fps = fps
        self._i = 0
        self._last_ts = None

    def __call__(self, frame, threshold=0.5):
        """LatentSync's FaceDetector interface. Timestamps step by 1/fps per call (the v1 path, 25 fps frames)."""
        t = int(round(self._i * 1000.0 / self._fps))
        self._i += 1
        return self.detect(frame, t)

    def detect(self, frame, timestamp_ms):
        """One frame at an explicit timestamp (ms, strictly increasing). v2 passes each frame's real
        presentation time, so 29.97, 30, 60 fps and normalized VFR sources all get correct VIDEO-mode tracking."""
        timestamp_ms = int(timestamp_ms)
        if self._last_ts is not None and timestamp_ms <= self._last_ts:
            raise ValueError(f"timestamps must increase: {timestamp_ms} after {self._last_ts}")
        self._last_ts = timestamp_ms
        h, w = frame.shape[:2]
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame))
        r = self._lm.detect_for_video(img, timestamp_ms)
        self.last_points = None
        if not r.face_landmarks:
            return None, None
        P = np.array([[q.x * w, q.y * h] for q in r.face_landmarks[0]], np.float64)
        self.last_points = P  # all 478 points (pixels) of the last detection, for callers that need more
        bbox = bbox_from_mp(P, w, h)
        if bbox[2] - bbox[0] < 50 or bbox[3] - bbox[1] < 80:  # LatentSync's small-face threshold
            return None, None
        return bbox, lmk106_from_mp(P)


def landmarks3(lmk106):
    """The three alignment points, exactly as latentsync/utils/image_processor.py affine_transform builds them
    (including np.round)."""
    a = np.mean(lmk106[[43, 48, 49, 51, 50]], axis=0)
    b = np.mean(lmk106[101:106], axis=0)
    n = np.mean(lmk106[[74, 77, 83, 86]], axis=0)
    return np.round([a, b, n])


def install_stub_insightface():
    """latentsync/utils/face_detector.py runs `from insightface.app import FaceAnalysis` at import time. This stub
    lets LatentSync import without InsightFace installed; using it raises."""
    if "insightface" in sys.modules:
        return
    pkg, app = types.ModuleType("insightface"), types.ModuleType("insightface.app")

    class FaceAnalysis:  # noqa: D401 - stub
        def __init__(self, *a, **k):
            raise RuntimeError("InsightFace is disabled: faces are detected by ls_mp_face.MPFaceDetector")

    app.FaceAnalysis = FaceAnalysis
    pkg.app = app
    sys.modules["insightface"], sys.modules["insightface.app"] = pkg, app


def patch_latentsync(model_path, fps=LATENTSYNC_FPS):
    """LatentSync's ImageProcessor builds a FaceDetector on every pipeline call; swap the class for MediaPipe.
    install_stub_insightface() has to run first (before importing latentsync). fps is the rate of the frames the
    detector receives, which is LatentSync's resample rate, not the source file's (see LATENTSYNC_FPS)."""
    from latentsync.utils import image_processor as ip

    ip.FaceDetector = lambda device="cuda": MPFaceDetector(device=device, model_path=model_path, fps=fps)
    return ip
