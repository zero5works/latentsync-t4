"""Regression for Kaggle stress run v1 (c0000, rc=4): load_fixed_mask -> cv2 `!_src.empty()`.

Cause: lst4/compat.py imported decord before cv2. On Linux, decord's bundled libz.so.1 then served OpenCV's libpng
("libpng error: bad parameters to zlib") and every PNG read returned None. These tests run in fresh processes
with the real LatentSync checkout and real cv2, from a working directory outside both repos.

The zlib clash itself is Linux-specific (macOS two-level namespaces don't share it), so it can't be reproduced on
this machine; test_decord_is_never_loaded_before_cv2 guards the mechanism (import order) instead.
"""
import json
import os
import subprocess
import sys
import textwrap

import pytest

from conftest import ROOT, needs_ls
from tiny_models import LS_DEFAULT

pytestmark = needs_ls


def run_py(code, cwd, extra_path=()):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([*extra_path, ROOT, LS_DEFAULT])}
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=cwd, env=env, capture_output=True,
                       text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


def test_real_mask_from_config_in_foreign_cwd(tmp_path):
    out = run_py(f"""
        import json
        from lst4.compat import ensure_latentsync_importable
        ensure_latentsync_importable({LS_DEFAULT!r})
        from omegaconf import OmegaConf
        from lst4 import worker
        cfg = OmegaConf.load({LS_DEFAULT!r} + "/configs/unet/stage2_512.yaml")
        ip = worker.make_image_processor({LS_DEFAULT!r}, cfg.data.resolution, cfg.data.mask_image_path)
        m = ip.mask_image
        print(json.dumps({{"shape": list(m.shape), "min": float(m.min()), "max": float(m.max()),
                          "keep": float((m[0] >= 1).float().mean()), "rel": cfg.data.mask_image_path}}))
    """, cwd=str(tmp_path))
    assert out["rel"] == "latentsync/utils/mask.png"          # relative in upstream's config
    assert out["shape"] == [3, 512, 512]
    assert out["min"] == 0.0 and out["max"] == 1.0
    assert 0.3 < out["keep"] < 0.95                           # both regions present: a real mask, not a blank


def test_decord_is_never_loaded_before_cv2(tmp_path):
    fake = tmp_path / "fakepkgs" / "decord"
    fake.mkdir(parents=True)
    marker = tmp_path / "decord_import.json"
    (fake / "__init__.py").write_text(textwrap.dedent(f"""
        import json, sys
        json.dump({{"cv2_loaded_first": "cv2" in sys.modules}}, open({str(marker)!r}, "w"))
        class AudioReader: pass
        class VideoReader: pass
    """))
    out = run_py(f"""
        import json, os, sys
        from lst4.compat import ensure_latentsync_importable
        ensure_latentsync_importable({LS_DEFAULT!r})
        after_compat = {{"decord_loaded": "decord" in sys.modules, "marker": os.path.exists({str(marker)!r})}}
        from lst4 import worker
        ip = worker.make_image_processor({LS_DEFAULT!r}, 256)   # imports latentsync util -> decord
        print(json.dumps({{**after_compat, "decord_loaded_later": "decord" in sys.modules,
                          "mask_max": float(ip.mask_image.max())}}))
    """, cwd=str(tmp_path), extra_path=[str(tmp_path / "fakepkgs")])
    assert out["decord_loaded"] is False and out["marker"] is False   # compat checks presence without importing
    assert out["decord_loaded_later"] is True                         # the installed decord is still used upstream
    assert json.loads(marker.read_text())["cv2_loaded_first"] is True
    assert out["mask_max"] == 1.0


def test_missing_and_undecodable_mask_fail_clearly(tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)          # PNG signature, no valid data
    out = run_py(f"""
        import json
        from lst4.compat import ensure_latentsync_importable
        ensure_latentsync_importable({LS_DEFAULT!r})
        from lst4 import worker
        res = {{}}
        for name, path in (("missing", "latentsync/utils/nope.png"), ("bad", {str(bad)!r})):
            try:
                worker.make_image_processor({LS_DEFAULT!r}, 256, path)
                res[name] = "no error"
            except Exception as e:
                res[name] = type(e).__name__ + ": " + str(e)[:200]
        print(json.dumps(res))
    """, cwd=str(tmp_path))
    assert out["missing"].startswith("FileNotFoundError") and "nope.png" in out["missing"]
    assert out["bad"].startswith("RuntimeError") and "cannot decode" in out["bad"]
