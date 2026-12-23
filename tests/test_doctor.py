"""Setup and preflight layer (lst4/doctor.py): pins equal the notebook's, a bare environment gets a short message
with the fix instead of a traceback, and the checker never blocks a run by crashing. No GPU, no network."""
import ast
import hashlib
import json
import os
import subprocess
import sys

import pytest

from lst4 import doctor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = os.path.join(ROOT, "kaggle", "latentsync_t4_v2.ipynb")


def nb_src(i):
    return "".join(json.load(open(NB))["cells"][i]["source"])


def nb_consts():
    """Literal assignments in the notebook's constants cell (LS_COMMIT, HF_REV, WEIGHT_SHA, MP, ...)."""
    tree, env = ast.parse(nb_src(2)), {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                env[node.targets[0].id] = eval(compile(ast.Expression(node.value), "nb", "eval"), {}, dict(env))
            except Exception:   # noqa: BLE001  (non-literal lines, e.g. ENV built from os.environ)
                pass
    return env


def test_pins_equal_the_notebook():
    c = nb_consts()
    assert doctor.LS_COMMIT == c["LS_COMMIT"]
    assert doctor.HF_REV == c["HF_REV"]
    assert doctor.WEIGHT_SHA == c["WEIGHT_SHA"]
    assert doctor.MP_URLS == c["MP_URLS"]
    deps = nb_src(4)
    skip = [n.value for n in ast.walk(ast.parse(deps)) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "skip"]
    assert len(skip) == 1 and ast.literal_eval(skip[0]) == doctor.SKIP
    for pin in doctor.EXTRA + doctor.CONSTRAINTS + doctor.TORCH + [doctor.TORCH_INDEX]:
        assert pin in deps, pin
    for rel, rev_repo in (("checkpoints/latentsync_unet.pt", "ByteDance/LatentSync-1.6"),
                          ("checkpoints/sd-vae-ft-mse/diffusion_pytorch_model.safetensors", "stabilityai/sd-vae-ft-mse")):
        assert f"/{rev_repo}/resolve/{c['HF_REV'][rev_repo]}/" in doctor.DOWNLOADS[rel]


def test_every_checked_weight_has_a_download():
    assert set(doctor.WEIGHT_SHA) <= set(doctor.DOWNLOADS)


def test_requirements_filtered_like_the_notebook(tmp_path):
    (tmp_path / "requirements.txt").write_text(
        "torch==2.5.1\n--extra-index-url https://x\ndiffusers==0.32.2\nmediapipe==0.10.11\ninsightface==0.7.3\n"
        "Face-Alignment==1.4.1\n\nnumpy==1.26.4\n")
    assert doctor.requirements(str(tmp_path), "linux") == ["diffusers==0.32.2", "numpy==1.26.4"] + doctor.EXTRA
    (tmp_path / "requirements.txt").write_text("decord==0.6.0\nnumpy==1.26.4\n")
    assert doctor.requirements(str(tmp_path), "linux")[0] == "decord==0.6.0"     # Kaggle keeps decord
    assert doctor.requirements(str(tmp_path), "darwin") == ["numpy==1.26.4"] + doctor.EXTRA   # no arm64 wheel


def fake_ls(tmp_path, weights=True):
    ls = tmp_path / "LatentSync"
    (ls / "configs" / "unet").mkdir(parents=True)
    (ls / "configs" / "unet" / "stage2_512.yaml").write_text("x")
    (ls / "latentsync").mkdir()
    if weights:
        for rel in doctor.WEIGHT_SHA:
            (ls / rel).parent.mkdir(parents=True, exist_ok=True)
            (ls / rel).write_bytes(rel.encode())
    return ls


def cfg_for(ls, device="cpu"):
    ck = os.path.join(ls, "checkpoints")
    return {"ls_repo": str(ls), "device": device, "unet_ckpt": f"{ck}/latentsync_unet.pt",
            "vae_dir": f"{ck}/sd-vae-ft-mse", "whisper_ckpt": f"{ck}/whisper/tiny.pt",
            "face_model": f"{ck}/face_landmarker.task", "hand_model": None}


def test_preflight_passes_on_a_complete_checkout(tmp_path, capsys):
    ls = fake_ls(tmp_path)
    assert doctor.preflight(cfg_for(ls), "prepare")
    assert "not a git checkout" in capsys.readouterr().err      # a warning, not a stop


def test_preflight_missing_weights_and_packages_stops_with_the_fix(tmp_path, capsys, monkeypatch):
    ls = fake_ls(tmp_path, weights=False)
    real = doctor.importlib.util.find_spec
    monkeypatch.setattr(doctor.importlib.util, "find_spec", lambda m: None if m in ("cv2", "mediapipe") else real(m))
    assert not doctor.preflight(cfg_for(ls), "run")
    err = capsys.readouterr().err
    assert "not ready for `run`" in err and "missing: cv2 (opencv), mediapipe" in err
    assert err.count("python -m lst4 setup") == 1                      # one command covers all of it
    assert "unet" in err and f"python -m lst4 setup --latentsync {ls}" in err
    assert "Traceback" not in err


def test_preflight_compose_needs_no_weights(tmp_path):
    assert doctor.preflight(cfg_for(fake_ls(tmp_path, weights=False)), "compose")


def test_preflight_custom_weight_paths_are_checked(tmp_path, capsys):
    ls = fake_ls(tmp_path)
    cfg = cfg_for(ls)
    cfg["unet_ckpt"] = str(tmp_path / "elsewhere" / "unet.pt")
    assert not doctor.preflight(cfg, "generate")
    assert "elsewhere/unet.pt" in capsys.readouterr().err


def test_preflight_never_blocks_on_its_own_crash(monkeypatch, capsys):
    monkeypatch.setattr(doctor, "run_checks", lambda *a, **k: 1 / 0)
    assert doctor.preflight({"ls_repo": "x"}, "run")
    assert "environment check skipped" in capsys.readouterr().err


def test_skip_checks_env(monkeypatch):
    monkeypatch.setenv("LST4_SKIP_CHECKS", "1")
    assert doctor.preflight({"ls_repo": "/nonexistent"}, "run")


def test_verify_catches_a_bad_weight(tmp_path, monkeypatch):
    ls = fake_ls(tmp_path)
    good = {rel: hashlib.sha256(rel.encode()).hexdigest() for rel in doctor.WEIGHT_SHA}
    monkeypatch.setattr(doctor, "WEIGHT_SHA", good)
    assert all(c.level == "ok" for c in doctor.check_weights(str(ls), verify=True))
    (ls / "checkpoints" / "whisper" / "tiny.pt").write_bytes(b"truncated")
    bad = [c for c in doctor.check_weights(str(ls), verify=True) if c.level == "fail"]
    assert [c.name for c in bad] == ["whisper tiny"] and "sha256 mismatch" in bad[0].detail


def test_missing_hand_model_is_only_a_warning(tmp_path):
    ls = fake_ls(tmp_path)
    os.remove(ls / "checkpoints" / "hand_landmarker.task")
    levels = {c.name: c.level for c in doctor.check_weights(str(ls))}
    assert levels["hand model"] == "warn" and levels["unet"] == "ok"


def test_setup_refuses_outside_a_venv(tmp_path, monkeypatch):
    monkeypatch.setattr(doctor.sys, "prefix", doctor.sys.base_prefix)
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    with pytest.raises(SystemExit, match="not a virtual environment"):
        doctor.setup_deps(str(tmp_path), doctor.TORCH_INDEX, allow_system=False, dry=True)


def test_setup_without_venv_stops_before_cloning(tmp_path, monkeypatch):
    monkeypatch.setattr(doctor.sys, "prefix", doctor.sys.base_prefix)
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    with pytest.raises(SystemExit, match="not a virtual environment"):
        doctor.cli(["setup", "--latentsync", str(tmp_path / "LatentSync")])
    assert not (tmp_path / "LatentSync").exists()


def test_setup_leaves_an_existing_checkout_alone(tmp_path):
    ls = fake_ls(tmp_path)
    with pytest.raises(SystemExit, match="won't change an existing checkout"):
        doctor.setup_latentsync(str(ls), dry=False)


def test_setup_dry_run_changes_nothing(tmp_path, capsys):
    ls = tmp_path / "LatentSync"
    assert doctor.cli(["setup", "--latentsync", str(ls), "--dry-run", "--system"]) == 0
    out = capsys.readouterr().out
    assert not ls.exists() and "git clone" in out and "latentsync_unet.pt" in out
    assert ("torch==2.5.1 torchvision==0.20.1" if sys.platform == "darwin" else "torch==2.5.1+cu121") in out


# ---- the real CLI in a subprocess

def lst4(*args, site=True, env=None):
    cmd = [sys.executable] + ([] if site else ["-S"]) + ["-m", "lst4", *args]
    e = {k: v for k, v in os.environ.items() if k != "LST4_SKIP_CHECKS"} | (env or {})
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=e, timeout=120)


def test_bare_python_gets_guidance_not_a_traceback(tmp_path):
    """-S: no site-packages, the state of a fresh clone before any install (the old path died in compat.py: cv2)."""
    r = lst4("run", "--latentsync", str(tmp_path / "LatentSync"), "--video", "talk.mp4", "--work", str(tmp_path / "w"),
             "--out", "o.mp4", site=False)
    assert r.returncode == 3, r.stderr
    assert "Traceback" not in r.stderr and "ModuleNotFoundError" not in r.stderr
    assert "missing: numpy, cv2 (opencv)" in r.stderr and "python -m lst4 setup --latentsync" in r.stderr


def test_help_and_doctor_work_without_packages(tmp_path):
    assert lst4("-h", site=False).returncode == 0
    r = lst4("doctor", "--latentsync", str(tmp_path / "nope"), "--device", "cpu", site=False)
    assert r.returncode == 1 and "FAIL  LatentSync" in r.stdout and "To fix:" in r.stdout
    assert "Traceback" not in r.stderr


def test_download_resumes_after_a_short_read(tmp_path, monkeypatch):
    """http.client returns b"" on an early close instead of raising; the download must resume with Range."""
    import io
    data = bytes(range(256)) * 40
    calls = []

    class Resp(io.BytesIO):
        def __init__(self, body, status, length):
            super().__init__(body)
            self.status, self.headers = status, {"content-length": str(length)}

    def urlopen(req, timeout):
        rng = req.get_header("Range")
        calls.append(rng)
        if rng is None:                                  # first try: body cut 1000 bytes short
            return Resp(data[:-1000], 200, len(data))
        start = int(rng.split("=")[1].rstrip("-"))
        return Resp(data[start:], 206, len(data) - start)

    monkeypatch.setattr(doctor.urllib.request, "urlopen", urlopen)
    dest = tmp_path / "w" / "file.bin"
    doctor._download("https://example.invalid/f", str(dest))
    assert dest.read_bytes() == data and calls == [None, f"bytes={len(data) - 1000}-"]
    assert not (tmp_path / "w" / "file.bin.part").exists()


@pytest.mark.parametrize("stage", ["prepare", "run"])
@pytest.mark.parametrize("missing", ["video", "audio"])
def test_missing_input_file_is_named_without_a_traceback(tmp_path, stage, missing):
    files = {k: tmp_path / f"{k}.bin" for k in ("video", "audio")}
    for k, p in files.items():
        if k != missing:
            p.write_bytes(b"x")
    work = tmp_path / "w"
    r = subprocess.run([sys.executable, "-m", "lst4", stage, "--latentsync", str(tmp_path), "--work", str(work),
                        "--video", str(files["video"]), "--audio", str(files["audio"]), "--out", str(tmp_path / "o.mp4")],
                       cwd=ROOT, capture_output=True, text=True, env={**os.environ, "LST4_SKIP_CHECKS": "1"})
    assert r.returncode == 1
    assert f"--{missing} file not found: {files[missing]}" in r.stderr
    assert "Traceback" not in r.stderr and not work.exists()
