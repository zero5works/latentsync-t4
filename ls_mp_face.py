"""Compatibility shim for the v1 runner (run_ls16.py). The detector now lives in lst4/mp_face.py."""
from lst4.mp_face import *  # noqa: F401,F403
from lst4.mp_face import install_stub_insightface, patch_latentsync, MPFaceDetector, LATENTSYNC_FPS  # noqa: F401
