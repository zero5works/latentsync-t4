"""Make LatentSync importable for the v2 path.

- InsightFace: latentsync/utils/face_detector.py imports it at module load. v2 never uses it (MediaPipe), and its
  models are non-commercial, so a stub that raises on use goes in its place.
- decord: latentsync/utils/util.py imports it at module load for read_video/read_audio, which v2 never calls.
  Stubbed only when it is not installed (no macOS arm64 wheel); Kaggle has the real package.
- Import order: cv2 is loaded here, before anything can load decord. decord's wheel bundles its own older
  libz.so.1; if it is loaded first, the dynamic loader hands that zlib to OpenCV's libpng and every PNG read fails
  with "libpng error: bad parameters to zlib" (Kaggle, v2-core stress run v1, c0000). Upstream util.py imports cv2
  before decord, which is why the v1 runner never hit it. Presence is therefore checked with find_spec, which
  does not load the module.
"""
import importlib.util
import sys
import types


def ensure_latentsync_importable(ls_repo: str) -> None:
    import cv2  # noqa: F401  (must precede decord, see above)

    if ls_repo and ls_repo not in sys.path:
        sys.path.insert(0, ls_repo)
    from .mp_face import install_stub_insightface
    install_stub_insightface()
    if "decord" not in sys.modules and importlib.util.find_spec("decord") is None:
        def _no_decord(*a, **k):
            raise RuntimeError("decord is not installed; the v2 path does not read media through LatentSync")
        sys.modules["decord"] = types.SimpleNamespace(AudioReader=_no_decord, VideoReader=_no_decord)
