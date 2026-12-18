"""latentsync-t4 v2 core on one Kaggle T4: the day-2 gate run.

Paste into a Kaggle notebook cell (Accelerator: GPU T4 x1 or x2, Internet: on) and run, or `!python v2_core_t4.py`.
Only GPU 0 is used: v2 runs one worker at a time.

Default input is a STRESS clip, not a quality test: LatentSync's own demo1 (10 s) played forward and backward
until 75 s, resampled to 30000/1001, with demo1's audio looped. The mouth will not match the looped audio. It
measures memory over many chunks, resume, frame counts and A/V length. For your own clip set VIDEO / AUDIO
(footage you own or have consent for).

Outputs in /kaggle/working: v2_core_result.json (gate table), generate.json, memlog.csv, timeline.json,
prepare.json, v2_preview_25fps.mp4, freeze.txt.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

# ---------------------------------------------------------------------------------------------------- config
REPO = "https://github.com/zero5works/latentsync-t4.git"
BRANCH = "v2-core"
LS_COMMIT = "a229c3948406bc2cf6eaf4873e662e70c6a04746"
HF_REV = {"ByteDance/LatentSync-1.6": "c42c7e6c8e9c213626389fa7d9a3c444b8536353",
          "stabilityai/sd-vae-ft-mse": "31f26fdeee1355a5c34592e401dd41e45d25a493"}
WEIGHT_SHA = {
    "checkpoints/latentsync_unet.pt": "0a478e89eb660f82da4c35dbdde8a5adfb27f99d1b4e50edd03729e1e98316d3",
    "checkpoints/whisper/tiny.pt": "65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a650c0ce22b9",
    "checkpoints/sd-vae-ft-mse/diffusion_pytorch_model.safetensors":
        "a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815",
    "checkpoints/face_landmarker.task": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
}
MP_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
VIDEO = None          # e.g. "/kaggle/input/my-clip/video.mp4"; None -> stress clip
AUDIO = None          # None -> the video's own audio
STRESS_SECONDS = 75
FIRST_PASS_CHUNKS = 2  # stop after 2 chunks, then resume: exercises the cache on a real GPU
STEPS, GUIDANCE, SEED = 10, 1.5, 1247

WORK_LS, PY, OUT = "/tmp/LatentSync", "/tmp/py310/bin/python", "/kaggle/working"
CODE = "/tmp/latentsync-t4"
WORK = f"{OUT}/lst4_work"

LEAKS = ("MPLBACKEND", "PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONUSERBASE")
ENV = {**{k: v for k, v in os.environ.items() if k not in LEAKS}, "MPLBACKEND": "Agg", "PYTHONNOUSERSITE": "1",
       "CUDA_VISIBLE_DEVICES": "0"}
T = {}


def sh(cmd, timeout=None, cwd=None, env=None):
    p = subprocess.run(cmd, shell=True, cwd=cwd, timeout=timeout, capture_output=True, text=True, env=env or ENV)
    if p.returncode != 0:
        raise RuntimeError(f"rc={p.returncode}: {cmd[:160]}\n{p.stderr[-2000:]}")
    return p.stdout.strip()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def step(name):
    def deco(fn):
        t = time.time()
        fn()
        T[name] = round(time.time() - t, 1)
        print(f"[{name}] {T[name]} s", flush=True)
    return deco


GPUS = sh("nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader")
print(GPUS)
# The claim is about a free T4. Stop before spending quota on any other card (e.g. a P100 default).
if "T4" not in GPUS.splitlines()[0]:
    json.dump({"aborted": f"GPU 0 is not a T4: {GPUS}"}, open(f"{OUT}/v2_core_result.json", "w"), indent=2)
    raise SystemExit(f"GPU 0 is not a T4: {GPUS}")


@step("clone")
def _():
    sh(f"rm -rf {WORK_LS} {CODE} && git clone -q --filter=blob:none https://github.com/bytedance/LatentSync.git "
       f"{WORK_LS} && git -C {WORK_LS} checkout -q --detach {LS_COMMIT}", timeout=600)
    sh(f"git clone -q --depth 1 -b {BRANCH} {REPO} {CODE}", timeout=600)


@step("deps")
def _():
    skip = ("torch", "torchvision", "gradio", "mediapipe", "lpips", "scenedetect", "python_speech_features",
            "face-alignment", "insightface", "onnxruntime-gpu")
    req = open(f"{WORK_LS}/requirements.txt").read().splitlines()
    keep = [r for r in req if r.strip() and not r.startswith("--") and r.split("==")[0].strip().lower() not in skip]
    open("/tmp/req.txt", "w").write("\n".join(keep + ["mediapipe==0.10.21", "psutil"]) + "\n")
    open("/tmp/constraints.txt", "w").write("numpy==1.26.4\nopencv-contrib-python==4.9.0.80\n")
    sh("pip install -q uv", timeout=600)
    sh("uv venv --python 3.10 /tmp/py310", timeout=600)
    sh(f"uv pip install --python {PY} torch==2.5.1+cu121 torchvision==0.20.1+cu121 "
       "--index-url https://download.pytorch.org/whl/cu121", timeout=2400)
    sh(f"uv pip install --python {PY} -r /tmp/req.txt -c /tmp/constraints.txt --index-url https://pypi.org/simple",
       timeout=2400)
    open(f"{OUT}/freeze.txt", "w").write(sh(f"uv pip freeze --python {PY}") + "\n")


@step("weights")
def _():
    ck = f"{WORK_LS}/checkpoints"
    os.makedirs(ck, exist_ok=True)
    dl = (f"from huggingface_hub import hf_hub_download\n"
          f"for f in ['latentsync_unet.pt', 'whisper/tiny.pt']:\n"
          f"    hf_hub_download('ByteDance/LatentSync-1.6', f, revision='{HF_REV['ByteDance/LatentSync-1.6']}', "
          f"local_dir='{ck}')\n"
          f"for f in ['config.json', 'diffusion_pytorch_model.safetensors']:\n"
          f"    hf_hub_download('stabilityai/sd-vae-ft-mse', f, revision='{HF_REV['stabilityai/sd-vae-ft-mse']}', "
          f"local_dir='{ck}/sd-vae-ft-mse')\n")
    open("/tmp/dl.py", "w").write(dl)
    sh(f"{PY} /tmp/dl.py", timeout=1800)
    sh(f"curl -fsSL -o {ck}/face_landmarker.task {MP_URL}", timeout=300)
    for rel, want in WEIGHT_SHA.items():
        got = sha256(f"{WORK_LS}/{rel}")
        assert got == want, f"sha256 mismatch: {rel} {got}"


@step("canary")
def _():
    # The failure of stress run v1 (libpng/zlib clash -> mask unreadable in the worker) in seconds, on this env.
    code = ("import json, sys; from lst4.compat import ensure_latentsync_importable; "
            f"ensure_latentsync_importable('{WORK_LS}'); "
            "from omegaconf import OmegaConf; from lst4 import worker; "
            f"cfg = OmegaConf.load('{WORK_LS}/configs/unet/stage2_512.yaml'); "
            f"ip = worker.make_image_processor('{WORK_LS}', 512, cfg.data.mask_image_path); "
            "import decord; m = ip.mask_image; "
            "print(json.dumps({'mask': list(m.shape), 'max': float(m.max()), 'decord': decord.__file__}))")
    print(sh(f"cd /tmp && PYTHONPATH={CODE} {PY} -c \"{code}\"", timeout=600))


@step("input")
def _():
    global VIDEO
    if VIDEO:
        return
    a = f"{WORK_LS}/assets"
    sh(f"ffmpeg -v error -y -i {a}/demo1_video.mp4 -filter_complex "
       f"\"[0:v]split[f][b];[b]reverse[r];[f][r]concat=n=2:v=1[v]\" -map \"[v]\" -c:v libx264 -crf 16 "
       f"-pix_fmt yuv420p /tmp/boomerang.mp4", timeout=900)
    VIDEO = "/tmp/stress_2997.mp4"
    sh(f"ffmpeg -v error -y -stream_loop -1 -i /tmp/boomerang.mp4 -stream_loop -1 -i {a}/demo1_audio.wav "
       f"-t {STRESS_SECONDS} -r 30000/1001 -map 0:v -map 1:a -c:v libx264 -crf 16 -pix_fmt yuv420p "
       f"-c:a aac -b:a 192k {VIDEO}", timeout=1800)


base = (f"cd {CODE} && PYTHONPATH={CODE} {PY} -m lst4 {{stage}} --latentsync {WORK_LS} --video {VIDEO} "
        + (f"--audio {AUDIO} " if AUDIO else "") + f"--work {WORK} --steps {STEPS} --guidance {GUIDANCE} "
        f"--seed {SEED}")


@step("prepare")
def _():
    print(sh(base.format(stage="prepare"), timeout=7200)[-3000:])


@step("generate_first_pass")
def _():
    p = subprocess.run(base.format(stage="generate") + f" --max-chunks {FIRST_PASS_CHUNKS}", shell=True, env=ENV,
                       capture_output=True, text=True, timeout=7200)
    print(p.stdout[-2000:], p.stderr[-1000:])
    assert p.returncode in (0, 2), p.returncode   # 2 = incomplete (expected after --max-chunks)
    g = json.load(open(f"{WORK}/generate.json"))
    bad = [c for c in g["chunks"] if c.get("status") not in ("ok", "cached") and
           not str(c.get("status", "")).startswith("skipped")]
    if bad:   # stop now instead of burning quota on a resume that hits the same error
        print(json.dumps(bad, indent=2, default=str)[-4000:])
        raise SystemExit(f"first pass failed: {bad[0]['chunk']} {bad[0].get('status')} {bad[0].get('error', '')}")


@step("generate_resume")
def _():
    print(sh(base.format(stage="generate"), timeout=6 * 3600)[-3000:])


@step("preview")
def _():
    print(sh(base.format(stage="preview") + f" --out {OUT}/v2_preview_25fps.mp4", timeout=7200)[-2000:])


# --------------------------------------------------------------------------------------------------- gate
gen = json.load(open(f"{WORK}/generate.json"))
prev = json.load(open(f"{WORK}/preview.json"))
tl = json.load(open(f"{WORK}/timeline.json"))
mem = gen["memory"]
ok_chunks = [c for c in gen["chunks"] if c.get("status") == "ok"]
cached = [c for c in gen["chunks"] if c.get("status") == "cached"]
gates = {
    "complete": gen["complete"],
    "no_killed_or_oom": not any(c.get("status") in ("killed", "oom", "error") for c in gen["chunks"]),
    "resume_used_cache": len(cached) == FIRST_PASS_CHUNKS,
    "torch_peak_reserved_le_14GiB": max(mem.get("torchPeakReservedGiB") or [99]) <= 14.0,
    "worker_rss_bounded": (mem.get("rssSpreadGiB", 0) <= 0.5 and abs(mem.get("rssSlopeGiBPerChunk", 0)) <= 0.1),
    "frames_match": prev["framesMatch"],
    "pts_monotonic": prev["ptsMonotonic"],
    "av_end_skew_le_1_frame": abs(prev["avEndSkewFrames"]) <= 1,
}
result = {"gates": gates, "pass": f"{sum(gates.values())}/{len(gates)}", "times": T,
          "timeline": {k: v for k, v in tl.items() if k != "src_of_25"}, "memory": mem,
          "framesPerSec": [c.get("framesPerSec") for c in ok_chunks],
          "loadSec": [c.get("loadSec") for c in ok_chunks], "preview": prev,
          "stress_clip": VIDEO == "/tmp/stress_2997.mp4", "gpu": GPUS,
          "code": sh(f"git -C {CODE} rev-parse --short HEAD")}
json.dump(result, open(f"{OUT}/v2_core_result.json", "w"), indent=2)
for f in ("generate.json", "prepare.json", "timeline.json", "memlog.csv"):
    shutil.copy(f"{WORK}/{f}", f"{OUT}/{f}")
shutil.rmtree(f"{WORK}/chunks", ignore_errors=True)   # 0.25 GB per chunk; keep /kaggle/working small
for f in ("faces25.npy", "video_cfr.mp4"):
    if os.path.exists(f"{WORK}/{f}"):
        os.remove(f"{WORK}/{f}")
print(json.dumps({"pass": result["pass"], "gates": gates, "times": T}, indent=2))
