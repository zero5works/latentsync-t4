import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tiny_models import LS_DEFAULT  # noqa: E402

if os.path.isdir(LS_DEFAULT):
    sys.path.insert(0, LS_DEFAULT)
# latentsync/utils/util.py imports decord at module load; decord has no macOS arm64 wheel and the v2 path never
# calls read_video/read_audio. Only stub it when it's missing.
try:
    import decord  # noqa: F401
except ImportError:
    sys.modules["decord"] = types.SimpleNamespace(AudioReader=None, VideoReader=None)
from lst4.mp_face import install_stub_insightface  # noqa: E402

install_stub_insightface()

import pytest  # noqa: E402

needs_ls = pytest.mark.skipif(not os.path.isdir(LS_DEFAULT), reason="LatentSync checkout not found (LST4_LATENTSYNC)")
