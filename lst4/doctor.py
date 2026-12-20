"""Local setup and preflight checks. Standard library only, so it runs before anything else is installed.

    python -m lst4 setup  --latentsync LatentSync   # LatentSync at a229c39, Python deps, 5 weights (sha256)
    python -m lst4 doctor --latentsync LatentSync   # what is missing, and the command that fixes it

The pins are the ones the Kaggle notebook (kaggle/latentsync_t4_v2.ipynb) uses; tests/test_doctor.py keeps them
equal. The pipeline stages run `preflight()` first, so a missing package or weight file gives a short message
instead of a traceback from deep inside a worker.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from typing import List, NamedTuple, Optional

LS_URL = "https://github.com/bytedance/LatentSync.git"
LS_COMMIT = "a229c3948406bc2cf6eaf4873e662e70c6a04746"
HF_REV = {"ByteDance/LatentSync-1.6": "c42c7e6c8e9c213626389fa7d9a3c444b8536353",
          "stabilityai/sd-vae-ft-mse": "31f26fdeee1355a5c34592e401dd41e45d25a493"}
WEIGHT_SHA = {
    "checkpoints/latentsync_unet.pt": "0a478e89eb660f82da4c35dbdde8a5adfb27f99d1b4e50edd03729e1e98316d3",
    "checkpoints/whisper/tiny.pt": "65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a650c0ce22b9",
    "checkpoints/sd-vae-ft-mse/diffusion_pytorch_model.safetensors":
        "a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815",
    "checkpoints/face_landmarker.task": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    "checkpoints/hand_landmarker.task": "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
}
MP = "https://storage.googleapis.com/mediapipe-models"
MP_URLS = {"face_landmarker.task": f"{MP}/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
           "hand_landmarker.task": f"{MP}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"}
HF = "https://huggingface.co"
# path under the LatentSync checkout -> download URL (Hugging Face files at a fixed revision, MediaPipe models)
DOWNLOADS = {
    "checkpoints/latentsync_unet.pt":
        f"{HF}/ByteDance/LatentSync-1.6/resolve/{HF_REV['ByteDance/LatentSync-1.6']}/latentsync_unet.pt",
    "checkpoints/whisper/tiny.pt":
        f"{HF}/ByteDance/LatentSync-1.6/resolve/{HF_REV['ByteDance/LatentSync-1.6']}/whisper/tiny.pt",
    "checkpoints/sd-vae-ft-mse/config.json":
        f"{HF}/stabilityai/sd-vae-ft-mse/resolve/{HF_REV['stabilityai/sd-vae-ft-mse']}/config.json",
    "checkpoints/sd-vae-ft-mse/diffusion_pytorch_model.safetensors":
        f"{HF}/stabilityai/sd-vae-ft-mse/resolve/{HF_REV['stabilityai/sd-vae-ft-mse']}/"
        "diffusion_pytorch_model.safetensors",
    **{f"checkpoints/{k}": v for k, v in MP_URLS.items()},
}
# LatentSync's requirements.txt minus what the v2 inference path doesn't use (same list as the notebook)
SKIP = ("torch", "torchvision", "gradio", "mediapipe", "lpips", "scenedetect", "python_speech_features",
        "face-alignment", "insightface", "onnxruntime-gpu")
EXTRA = ["mediapipe==0.10.21", "psutil"]
CONSTRAINTS = ["numpy==1.26.4", "opencv-contrib-python==4.9.0.80"]
TORCH = ["torch==2.5.1+cu121", "torchvision==0.20.1+cu121"]
TORCH_INDEX = "https://download.pytorch.org/whl/cu121"
# macOS: no CUDA wheels and no decord wheel (arm64). CPU torch from PyPI, decord left out (compat.py stubs it):
# enough for setup, doctor and the CPU tests; generation needs an NVIDIA GPU.
MAC_TORCH = ["torch==2.5.1", "torchvision==0.20.1"]
MAC_SKIP = ("decord",)
# import name -> what to install; every module lst4 itself imports
MODULES = {"numpy": "numpy", "cv2": "opencv", "torch": "torch", "torchvision": "torchvision",
           "diffusers": "diffusers", "omegaconf": "omegaconf", "einops": "einops", "kornia": "kornia",
           "DeepCache": "DeepCache", "mediapipe": "mediapipe", "psutil": "psutil", "soundfile": "soundfile"}
SETUP_HINT = "python -m lst4 setup --latentsync {ls}"
NAMES = {"checkpoints/latentsync_unet.pt": "unet", "checkpoints/whisper/tiny.pt": "whisper tiny",
         "checkpoints/sd-vae-ft-mse/diffusion_pytorch_model.safetensors": "vae",
         "checkpoints/face_landmarker.task": "face model", "checkpoints/hand_landmarker.task": "hand model"}


def shown(path: str) -> str:
    """A path as the user would type it: relative when it's under the current directory."""
    rel = os.path.relpath(os.path.realpath(path), os.path.realpath(os.getcwd()))   # /tmp vs /private/tmp
    return path if rel.startswith("..") else rel


class Check(NamedTuple):
    level: str      # "ok" | "warn" | "fail"
    name: str
    detail: str
    fix: str = ""


# ---------------------------------------------------------------- checks

def check_python() -> Check:
    v = sys.version_info[:2]
    if v == (3, 10):
        return Check("ok", "python", f"{sys.version.split()[0]} ({sys.executable})")
    return Check("warn", "python", f"{sys.version.split()[0]}: tested on 3.10 only (the pins come from LatentSync)",
                 "uv venv --python 3.10 .venv && source .venv/bin/activate")


def check_tools() -> List[Check]:
    out = []
    for t in ("ffmpeg", "ffprobe"):
        p = shutil.which(t)
        out.append(Check("ok", t, p) if p else
                   Check("fail", t, "not on PATH", "install ffmpeg (apt install ffmpeg / brew install ffmpeg)"))
    return out


def check_modules(ls: str) -> Check:
    missing = [f"{m} ({pkg})" if pkg != m else m for m, pkg in MODULES.items() if importlib.util.find_spec(m) is None]
    if not missing:
        return Check("ok", "python packages", f"{len(MODULES)} found")
    return Check("fail", "python packages", "missing: " + ", ".join(missing),
                 SETUP_HINT.format(ls=shown(ls)) + " --skip-weights")


def check_cuda(device: str) -> Check:
    if not device.startswith("cuda"):
        return Check("ok", "gpu", f"--device {device}: no CUDA check")
    if importlib.util.find_spec("torch") is None:
        return Check("fail", "gpu", "torch is not installed, so CUDA can't be checked")
    # a separate process: importing torch here would add to the orchestrator's RAM for the whole run
    code = ("import torch;ok=torch.cuda.is_available();"
            "print(ok, torch.cuda.get_device_name(0) if ok else '', torch.version.cuda)")
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        return Check("warn", "gpu", f"CUDA check did not finish: {e}")
    line = (r.stdout.strip().splitlines() or [""])[-1]
    if r.returncode == 0 and line.startswith("True"):
        name = line.split(" ", 1)[1].rsplit(" ", 1)[0]
        level = "ok" if "T4" in name else "warn"
        note = "" if level == "ok" else " (the README numbers were measured on a T4; other GPUs will differ)"
        return Check(level, "gpu", name + note)
    return Check("fail", "gpu", "torch sees no CUDA GPU" + (f" (torch CUDA {line.split()[-1]})" if line else ""),
                 "use a machine with an NVIDIA GPU and driver, or the Kaggle notebook (free T4)")


def check_latentsync(ls: str) -> List[Check]:
    if not os.path.isdir(ls):
        return [Check("fail", "LatentSync", f"no checkout at {shown(ls)}", SETUP_HINT.format(ls=shown(ls)))]
    if not os.path.isfile(os.path.join(ls, "configs", "unet", "stage2_512.yaml")) or \
            not os.path.isdir(os.path.join(ls, "latentsync")):
        return [Check("fail", "LatentSync", f"{ls} is not a LatentSync checkout (configs/unet/stage2_512.yaml missing)",
                      SETUP_HINT.format(ls=shown(ls)))]
    head = _git_head(ls)
    if head is None:
        return [Check("warn", "LatentSync", f"{ls}: not a git checkout, commit unknown (tested: {LS_COMMIT[:7]})")]
    if head != LS_COMMIT:
        return [Check("warn", "LatentSync", f"at {head[:7]}, tested at {LS_COMMIT[:7]}",
                      f"git -C {ls} checkout --detach {LS_COMMIT}")]
    return [Check("ok", "LatentSync", f"{shown(ls)} at {LS_COMMIT[:7]}")]


def check_weights(ls: str, paths: Optional[dict] = None, verify: bool = False) -> List[Check]:
    """paths: name -> file actually used (the CLI's --unet/--vae/... overrides); default: the checkout's files."""
    out = []
    for rel, want in WEIGHT_SHA.items():
        p = (paths or {}).get(rel) or os.path.join(ls, rel)
        optional, name = rel.endswith("hand_landmarker.task"), NAMES[rel]
        if not os.path.isfile(p):
            out.append(Check("warn" if optional else "fail", name,
                             f"missing: {shown(p)}" + (" (hands over the mouth won't be detected)" if optional else ""),
                             SETUP_HINT.format(ls=shown(ls)) + " --skip-deps"))
        elif verify and _sha256(p) != want:
            out.append(Check("fail", name, f"sha256 mismatch: {shown(p)}",
                             f"rm {shown(p)} && " + SETUP_HINT.format(ls=shown(ls)) + " --skip-deps"))
        else:
            out.append(Check("ok", name, shown(p) + (" (sha256 ok)" if verify else "")))
    return out


def run_checks(ls: str, device: str = "cuda", verify: bool = False, paths: Optional[dict] = None,
               cuda: bool = True) -> List[Check]:
    ls = os.path.abspath(ls)
    checks = [check_python(), *check_tools(), check_modules(ls)]
    if cuda:
        checks.append(check_cuda(device))
    return checks + check_latentsync(ls) + check_weights(ls, paths, verify)


def report(checks: List[Check], stream=sys.stdout) -> int:
    for c in checks:
        print(f"  {c.level.upper():4}  {c.name:16} {c.detail}", file=stream)
    fails = [c for c in checks if c.level == "fail"]
    fixes = list(dict.fromkeys(c.fix for c in checks if c.level != "ok" and c.fix))
    setups = [f for f in fixes if f.startswith("python -m lst4 setup ")]
    base = setups[0].split(" --skip")[0] if setups else ""
    if base and (base in fixes or {base + " --skip-deps", base + " --skip-weights"} <= set(fixes)):
        # one plain setup covers the --skip-deps / --skip-weights variants
        fixes = [base if f in setups else f for f in fixes]
        fixes = list(dict.fromkeys(fixes))
    if fixes:
        print("\nTo fix:", *[f"  {f}" for f in fixes], sep="\n", file=stream)
    return len(fails)


def preflight(cfg: dict, stage: str) -> bool:
    """Short check before a pipeline stage. Returns False (after printing why) only on a certain failure.
    A crash inside the checker itself never blocks a run."""
    if os.environ.get("LST4_SKIP_CHECKS") == "1":
        return True
    try:
        paths = {"checkpoints/latentsync_unet.pt": cfg["unet_ckpt"],
                 "checkpoints/sd-vae-ft-mse/diffusion_pytorch_model.safetensors":
                     os.path.join(cfg["vae_dir"], "diffusion_pytorch_model.safetensors"),
                 "checkpoints/whisper/tiny.pt": cfg["whisper_ckpt"],
                 "checkpoints/face_landmarker.task": cfg["face_model"]}
        if cfg.get("hand_model"):
            paths["checkpoints/hand_landmarker.task"] = cfg["hand_model"]
        checks = run_checks(cfg["ls_repo"], cfg.get("device", "cuda"), paths=paths,
                            cuda=stage in ("generate", "run"))
        if stage == "compose":   # compose reads only the work dir: no weights, no LatentSync, no GPU
            checks = [c for c in checks if c.name in ("python", "ffmpeg", "ffprobe", "python packages")]
        fails = [c for c in checks if c.level == "fail"]
        if not fails:
            for c in checks:
                if c.level == "warn":
                    print(f"lst4: warning: {c.name}: {c.detail}", file=sys.stderr)
            return True
        print(f"lst4: this environment is not ready for `{stage}` ({len(fails)} problem"
              f"{'s' if len(fails) > 1 else ''}):\n", file=sys.stderr)
        report([c for c in checks if c.level != "ok"], stream=sys.stderr)
        print(f"\nFull check: python -m lst4 doctor --latentsync {shown(cfg['ls_repo'])}"
              "\n(LST4_SKIP_CHECKS=1 skips this check.)", file=sys.stderr)
        return False
    except Exception as e:  # noqa: BLE001
        print(f"lst4: warning: environment check skipped ({type(e).__name__}: {e})", file=sys.stderr)
        return True


# ---------------------------------------------------------------- setup

def _git_head(ls: str) -> Optional[str]:
    if not os.path.exists(os.path.join(ls, ".git")) or not shutil.which("git"):
        return None
    r = subprocess.run(["git", "-C", ls, "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def requirements(ls: str, platform: str = sys.platform) -> List[str]:
    """The Python packages to install, derived from LatentSync's own requirements.txt like the notebook does."""
    skip = SKIP + (MAC_SKIP if platform == "darwin" else ())
    req = open(os.path.join(ls, "requirements.txt")).read().splitlines()
    keep = [r for r in req if r.strip() and not r.startswith("--") and r.split("==")[0].strip().lower() not in skip]
    return keep + EXTRA


def _run(cmd: List[str], dry: bool) -> None:
    print("  $", " ".join(cmd), flush=True)
    if not dry:
        subprocess.run(cmd, check=True)


def setup_latentsync(ls: str, dry: bool) -> None:
    if os.path.isdir(ls):
        head = _git_head(ls)
        if head == LS_COMMIT:
            print(f"LatentSync: {ls} already at {LS_COMMIT[:7]}")
            return
        raise SystemExit(f"lst4 setup: {ls} exists but is at {head and head[:7]}, not {LS_COMMIT[:7]}. "
                         f"I won't change an existing checkout; run: git -C {ls} checkout --detach {LS_COMMIT}")
    if not shutil.which("git"):
        raise SystemExit("lst4 setup: git is not on PATH")
    print(f"LatentSync: cloning {LS_URL} at {LS_COMMIT[:7]} into {ls}")
    _run(["git", "clone", "-q", "--filter=blob:none", LS_URL, ls], dry)
    _run(["git", "-C", ls, "checkout", "-q", "--detach", LS_COMMIT], dry)


def check_venv(allow_system: bool) -> None:
    if sys.prefix == sys.base_prefix and not allow_system and not os.environ.get("CONDA_PREFIX"):
        raise SystemExit(
            "lst4 setup: this Python is not a virtual environment. Setup installs pinned packages, so it needs its own env.\n"
            "Create one first (Python 3.10):\n"
            "  uv venv --python 3.10 .venv && source .venv/bin/activate   # or: python3.10 -m venv .venv\n"
            "then run setup again with that Python. (--system installs here anyway.)")


def setup_deps(ls: str, torch_index: str, allow_system: bool, dry: bool) -> None:
    check_venv(allow_system)
    if sys.version_info[:2] != (3, 10):
        print(f"warning: Python {sys.version.split()[0]}; the pins were tested on 3.10", file=sys.stderr)
    uv = shutil.which("uv")
    pip = [uv, "pip", "install", "--python", sys.executable] if uv else [sys.executable, "-m", "pip", "install"]
    tmp = tempfile.gettempdir() if dry else tempfile.mkdtemp(prefix="lst4-setup-")   # outside the checkout
    req, con = os.path.join(tmp, "requirements.txt"), os.path.join(tmp, "constraints.txt")
    if os.path.isfile(os.path.join(ls, "requirements.txt")) and not dry:
        open(req, "w").write("\n".join(requirements(ls)) + "\n")
    elif not dry:
        raise SystemExit(f"lst4 setup: {ls}/requirements.txt not found")
    else:
        req, con = f"{shown(ls)}/requirements.txt (filtered)", "constraints.txt"
    if not dry:
        open(con, "w").write("\n".join(CONSTRAINTS) + "\n")
    print("Python packages:", "uv" if uv else "pip", "->", sys.executable)
    if torch_index != "none":
        if sys.platform == "darwin" and torch_index == TORCH_INDEX:
            print("macOS: no CUDA here, installing CPU PyTorch (setup, doctor and tests work; `run` needs an NVIDIA GPU)")
            _run(pip + MAC_TORCH, dry)
        else:
            _run(pip + TORCH + ["--index-url", torch_index], dry)
    _run(pip + ["-r", req, "-c", con] + (["--index-url", "https://pypi.org/simple"] if uv else []), dry)


def _download(url: str, dest: str, tries: int = 5) -> None:
    """Stream to dest.part, resuming with a Range request when the connection closes early (http.client returns
    b"" instead of raising on a short body), then rename. The caller checks the sha256."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part, total, last = dest + ".part", 0, -1
    if os.path.exists(part):
        os.remove(part)
    for i in range(tries):
        done = os.path.getsize(part) if os.path.exists(part) else 0
        headers = {"user-agent": "latentsync-t4-setup", **({"range": f"bytes={done}-"} if done else {})}
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                if done and r.status != 206:      # server ignored the range: start over
                    done = 0
                total = total or done + int(r.headers.get("content-length") or 0)
                with open(part, "ab" if done else "wb") as f:
                    for b in iter(lambda: r.read(1 << 20), b""):
                        f.write(b)
                        done += len(b)
                        pct = done * 100 // total if total else -1
                        if total and pct // 10 != last:
                            last = pct // 10
                            print(f"    {os.path.basename(dest)}: {pct}% of {total / 2**30:.2f} GiB", flush=True)
        except OSError as e:                       # URLError, timeouts, resets: resume on the next try
            print(f"    {os.path.basename(dest)}: {e}; resuming", flush=True)
            continue
        if not total or done >= total:
            os.replace(part, dest)
            return
        print(f"    {os.path.basename(dest)}: connection closed at {done} of {total} bytes; resuming", flush=True)
    raise SystemExit(f"lst4 setup: download did not complete after {tries} tries: {url} "
                     f"(partial file kept at {part}; run setup again)")


def setup_weights(ls: str, only: Optional[List[str]], dry: bool) -> None:
    for rel, url in DOWNLOADS.items():
        if only and os.path.basename(rel) not in only:
            continue
        dest = os.path.join(ls, rel)
        want = WEIGHT_SHA.get(rel)
        if os.path.isfile(dest) and (want is None or _sha256(dest) == want):
            print(f"  ok    {rel}")
            continue
        print(f"  get   {rel}  <- {url}", flush=True)
        if dry:
            continue
        _download(url, dest)
        if want and _sha256(dest) != want:
            os.remove(dest)
            raise SystemExit(f"lst4 setup: sha256 mismatch for {rel} (file removed). Run setup again.")
        print(f"  ok    {rel}" + (" (sha256)" if want else ""))


def cli(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(prog=f"lst4 {argv[0]}", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--latentsync", default="LatentSync",
                    help="LatentSync checkout (default: ./LatentSync; setup clones it there)")
    if argv[0] == "setup":
        ap.add_argument("--skip-deps", action="store_true", help="don't install Python packages")
        ap.add_argument("--skip-weights", action="store_true", help="don't download the weights")
        ap.add_argument("--only", nargs="+", metavar="FILE",
                        help="download only these weight files, e.g. tiny.pt face_landmarker.task")
        ap.add_argument("--torch-index", default=TORCH_INDEX,
                        help=f"PyTorch wheel index (default: {TORCH_INDEX}); 'none' keeps the installed torch")
        ap.add_argument("--system", action="store_true", help="allow installing outside a virtual environment")
        ap.add_argument("--dry-run", action="store_true", help="print what would happen, change nothing")
    else:
        ap.add_argument("--device", default="cuda", help="cuda (default) or cpu: cpu skips the GPU check")
        ap.add_argument("--verify", action="store_true", help="also check the sha256 of every weight (reads every file: slow)")
    a = ap.parse_args(argv[1:])
    ls = os.path.abspath(a.latentsync)
    if argv[0] == "setup" and not a.skip_deps:
        check_venv(a.system)   # before cloning anything
    if argv[0] == "doctor":
        print(f"lst4 doctor ({shown(ls)})")
        n = report(run_checks(ls, a.device, verify=a.verify))
        print("\nReady." if not n else f"\n{n} problem{'s' if n > 1 else ''}.")
        return 1 if n else 0
    setup_latentsync(ls, a.dry_run)
    if not a.skip_deps:
        setup_deps(ls, a.torch_index, a.system, a.dry_run)
    if not a.skip_weights:
        print("Weights (pinned revisions, sha256-checked):")
        setup_weights(ls, a.only, a.dry_run)
    if a.dry_run:
        print("\nDry run: nothing was changed.")
        return 0
    print("\nChecking the result:")
    checks = run_checks(ls, verify=False)
    skipped = ({"python packages", "gpu"} if a.skip_deps else set()) | \
        (set(NAMES.values()) if a.skip_weights or a.only else set())
    n = report([c for c in checks if c.name not in skipped])
    if not n:
        print("\nReady. Next:\n  python -m lst4 run --latentsync", a.latentsync,
              "--video talk.mp4 --audio dub.wav --work work --out talk_synced.mp4")
    return 1 if n else 0
