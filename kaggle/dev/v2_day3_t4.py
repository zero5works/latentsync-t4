"""latentsync-t4 v2 day 3 on one Kaggle T4: source-rate delivery (M+), lower-face mask, passthrough, A/B.

Paste into a Kaggle notebook cell (Accelerator: GPU T4 x1 or x2, Internet: on) and run, or `!python v2_day3_t4.py`.
Only GPU 0 is used.

Input is a STRESS clip, not a quality test: LatentSync's own demo1 (10 s) played forward and backward until 75 s,
at 30000/1001, with synthetic head motion (zoom 1.2x-2.6x on the face, roll +-6.9 deg, horizontal pan) so that
close and tilted frames exist, and demo1's audio looped (the mouth will not match it).

Runs:
  full   75 s, --fps-mode keep (M+): frame count, pts, A/V, pre-encode exterior diff, lateral spill, sheet
  A/B    the first 20 s, keep vs native (inference at 29.97): time, memory, mouth difference, cadence, sheet

Outputs in /kaggle/working: day3_result.json (gates + numbers), full_keep.json, ab.json, keep20.json,
native20.json, sheet_full_keep.png, sheet_ab.png, full_keep_2997.mp4, keep20.mp4, native20.mp4, generate logs.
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
BRANCH = "v2-day3"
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
MP_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
HAND_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
STRESS_SECONDS = 75
AB_SECONDS = 20
MOTION = ("fps=30000/1001,rotate=a='0.12*sin(2*PI*t/5)':c=gray,"
          "zoompan=z='1.9+0.7*sin(2*PI*in/210)':x='590-(iw/zoom/2)+50*sin(2*PI*in/90)':y='800-(ih/zoom/2)'"
          ":d=1:s=1080x1920:fps=30000/1001")
STEPS, GUIDANCE, SEED = 10, 1.5, 1247

WORK_LS, PY, OUT = "/tmp/LatentSync", "/tmp/py310/bin/python", "/kaggle/working"
CODE = "/tmp/latentsync-t4"
WORKS = "/tmp/lst4"   # caches stay out of /kaggle/working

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
    sh(f"curl -fsSL -o {ck}/hand_landmarker.task {HAND_URL}", timeout=300)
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
    a = f"{WORK_LS}/assets"
    sh(f"ffmpeg -v error -y -i {a}/demo1_video.mp4 -filter_complex "
       f"\"[0:v]split[f][b];[b]reverse[r];[f][r]concat=n=2:v=1[v]\" -map \"[v]\" -c:v libx264 -crf 16 "
       f"-pix_fmt yuv420p /tmp/boomerang.mp4", timeout=900)
    sh(f"ffmpeg -v error -y -stream_loop -1 -i /tmp/boomerang.mp4 -stream_loop -1 -i {a}/demo1_audio.wav "
       f"-t {STRESS_SECONDS} -vf \"{MOTION}\" -map 0:v -map 1:a -c:v libx264 -crf 16 -pix_fmt yuv420p "
       f"-c:a aac -b:a 192k /tmp/motion_2997.mp4", timeout=3600)
    sh(f"ffmpeg -v error -y -i /tmp/motion_2997.mp4 -t {AB_SECONDS} -c:v libx264 -crf 16 -pix_fmt yuv420p "
       f"-c:a aac -b:a 192k /tmp/motion_20s.mp4", timeout=1800)


def lst4(stage, video, work, mode, extra=""):
    return sh(f"cd {CODE} && PYTHONPATH={CODE} {PY} -m lst4 {stage} --latentsync {WORK_LS} --video {video} "
              f"--work {work} --fps-mode {mode} --steps {STEPS} --guidance {GUIDANCE} --seed {SEED} {extra}",
              timeout=6 * 3600)


def verify(work, name):
    out = f"{OUT}/{name}.mp4"
    print(sh(f"cd {CODE} && PYTHONPATH={CODE} {PY} tools/t4_verify.py compose --work {work} --out {out} "
             f"--report {OUT}/{name}.json --sheet {OUT}/sheet_{name}.png", timeout=4 * 3600)[-2500:])
    return json.load(open(f"{OUT}/{name}.json"))


def run(name, video, mode):
    work = f"{WORKS}/{name}"
    t0 = time.time()
    print(lst4("prepare", video, work, mode)[-1500:])
    T[f"{name}_prepare"] = round(time.time() - t0, 1)
    t0 = time.time()
    print(lst4("generate", video, work, mode)[-1500:])
    T[f"{name}_generate"] = round(time.time() - t0, 1)
    t0 = time.time()
    rep = verify(work, name)
    T[f"{name}_compose"] = round(time.time() - t0, 1)
    for f in ("generate.json", "prepare.json", "timeline.json", "memlog.csv", "compose.json"):
        if os.path.exists(f"{work}/{f}"):
            shutil.copy(f"{work}/{f}", f"{OUT}/{name}_{f}")
    return work, rep


def gates(rep, expected=None):
    g = {"frames_match": rep["framesMatch"], "pts_monotonic": rep["ptsMonotonic"],
         "av_end_skew_le_1_frame": abs(rep["avEndSkewFrames"]) <= 1,
         "pre_encode_exterior_diff_0": rep["preEncodeChangedOutsideMask"] == 0,
         "passthrough_unchanged": rep["passthroughChangedPixels"] == 0}
    if expected is not None:
        g["frame_count_expected"] = rep["outFrames"] == expected
    return g


R = {"gpu": GPUS, "code": sh(f"git -C {CODE} rev-parse --short HEAD"), "stress_clip": True}
work_full, full = run("full_keep", "/tmp/motion_2997.mp4", "keep")
n_src = json.load(open(f"{work_full}/timeline.json"))["n_src"]
R["full_keep"] = {"gates": gates(full, 2248), "nSrc": n_src,
                  **{k: full.get(k) for k in ("outFrames", "outRate", "avEndSkewMs", "patched", "passthrough",
                                               "ramped", "badIntervalsSec", "handFrames", "geometryFrames",
                                               "lateralSpillShare", "zoomPx", "rollDeg", "colorShiftLabMeanAbs",
                                               "sheetFrames")}}
shutil.rmtree(f"{work_full}/chunks", ignore_errors=True)

work_k, k20 = run("keep20", "/tmp/motion_20s.mp4", "keep")
work_n, n20 = run("native20", "/tmp/motion_20s.mp4", "native")
R["keep20"] = {"gates": gates(k20), **{k: k20.get(k) for k in ("outFrames", "avEndSkewMs", "lateralSpillShare")}}
R["native20"] = {"gates": gates(n20), **{k: n20.get(k) for k in ("outFrames", "avEndSkewMs", "lateralSpillShare")}}
t0 = time.time()
print(sh(f"cd {CODE} && PYTHONPATH={CODE} {PY} tools/t4_verify.py ab --work-a {work_k} --out-a {OUT}/keep20.mp4 "
         f"--work-b {work_n} --out-b {OUT}/native20.mp4 --report {OUT}/ab.json --sheet {OUT}/sheet_ab.png",
         timeout=3600)[-3000:])
T["ab"] = round(time.time() - t0, 1)
R["ab"] = json.load(open(f"{OUT}/ab.json"))
R["times"] = T
all_g = {f"{run_}.{k}": v for run_ in ("full_keep", "keep20", "native20") for k, v in R[run_]["gates"].items()}
R["pass"] = f"{sum(all_g.values())}/{len(all_g)}"
R["failed"] = [k for k, v in all_g.items() if not v]
json.dump(R, open(f"{OUT}/day3_result.json", "w"), indent=2, default=str)
for w in (work_k, work_n):
    shutil.rmtree(f"{w}/chunks", ignore_errors=True)
print(json.dumps({"pass": R["pass"], "failed": R["failed"], "times": T}, indent=2))
