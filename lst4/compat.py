"""Make LatentSync importable for the v2 path.

- InsightFace: latentsync/utils/face_detector.py imports it at module load. v2 never uses it (MediaPipe), and its
  models are non-commercial, so a stub that raises on use goes in its place.
- decord: latentsync/utils/util.py imports it at module load for read_video/read_audio, which v2 never calls.
  Stubbed only when it is not installed (no macOS arm64 wheel); Kaggle has the real package.
"""
import sys
import types


def ensure_latentsync_importable(ls_repo: str) -> None:
    if ls_repo and ls_repo not in sys.path:
        sys.path.insert(0, ls_repo)
    from .mp_face import install_stub_insightface
    install_stub_insightface()
    try:
        import decord  # noqa: F401
    except ImportError:
        def _no_decord(*a, **k):
            raise RuntimeError("decord is not installed; the v2 path does not read media through LatentSync")
        sys.modules["decord"] = types.SimpleNamespace(AudioReader=_no_decord, VideoReader=_no_decord)
