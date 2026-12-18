"""Generation diagnostic on one Kaggle T4: does v2's generation differ from upstream beyond seed variance?

Inputs come from a PRIVATE dataset (DATA): clip.mov (the recording), v1_code (git archive of main), v2_code
(git archive of the v2 branch); Kaggle unpacks uploaded .tar.gz files into directories. Nothing is cloned from the
public repo.

Order (safest first, so a host OOM late in the run can't cost the earlier results):
  1. v2 full clip, --fps-mode keep: prepare, generate, compose with pre-encode checks + jaw/spill sheet
  2. v2 on a 20 s window (WINDOW, contains both hand passes), keep and native, + cadence A/B
  3. v1 on the same 20 s window (run_ls16.py, fp16 + VAE slicing, upstream pipeline)
  4. v1 on the full clip, under a guard: killed when host free RAM < GUARD_GIB (reported as a guard stop)
  5. bench_compare on the window: v1 vs v2 keep vs v2 native vs encode-only control (self-reconstruction)
Same settings everywhere: 10 steps, guidance 1.5, DeepCache, seed 1247, fp16.

Outputs in /kaggle/working (they contain the face: delete the kernel output on the web after downloading).
"""
import glob
import hashlib
import json
import os
import shutil
import signal
import subprocess
import time

DATA = sorted(glob.glob("/kaggle/input/**/clip25.mp4", recursive=True))[0].rsplit("/", 1)[0]  # mount layout varies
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
URLS = {"face_landmarker.task": f"{MP}/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "hand_landmarker.task": f"{MP}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"}
WINDOW = (36.0, 20.0)  # start, duration (s): both hand passes of the recording
GUARD_GIB = 1.5
STEPS, GUIDANCE, SEED = 10, 1.5, 1247
LS, PY, OUT = "/tmp/LatentSync", "/tmp/py310/bin/python", "/kaggle/working"
V1, V2, W = "/tmp/v1code", "/tmp/v2code", "/tmp/bench"
LEAKS = ("MPLBACKEND", "PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONUSERBASE")
ENV = {**{k: v for k, v in os.environ.items() if k not in LEAKS}, "MPLBACKEND": "Agg", "PYTHONNOUSERSITE": "1",
       "CUDA_VISIBLE_DEVICES": "0", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
T, R = {}, {}


def sh(cmd, timeout=None, cwd=None):
    p = subprocess.run(cmd, shell=True, cwd=cwd, timeout=timeout, capture_output=True, text=True, env=ENV)
    if p.returncode != 0:
        raise RuntimeError(f"rc={p.returncode}: {cmd[:200]}\n{p.stderr[-2500:]}")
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


def monitored(cmd, cwd, log_path, guard_gib=None, timeout=8 * 3600):
    """Run cmd, sample process-tree RSS, host free RAM, cgroup usage and GPU memory every 2 s; optionally kill
    the tree when host free RAM drops below guard_gib (a guard stop, reported as such)."""
    import psutil
    t0 = time.time()
    with open(log_path, "w") as lf:
        p = subprocess.Popen(cmd, shell=True, cwd=cwd, env=ENV, stdout=lf, stderr=subprocess.STDOUT,
                             start_new_session=True)
        peak_rss, min_avail, peak_gpu, guard = 0.0, float("inf"), 0, None
        samples = []
        while p.poll() is None:
            try:
                pr = psutil.Process(p.pid)
                rss = sum(c.memory_info().rss for c in [pr, *pr.children(recursive=True)]) / 2 ** 30
            except psutil.Error:
                rss = 0.0
            avail = psutil.virtual_memory().available / 2 ** 30
            try:
                gpu = int(subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0",
                                         shell=True, capture_output=True, text=True, timeout=5).stdout.split()[0])
            except Exception:  # noqa: BLE001
                gpu = 0
            peak_rss, min_avail, peak_gpu = max(peak_rss, rss), min(min_avail, avail), max(peak_gpu, gpu)
            samples.append((round(time.time() - t0, 1), round(rss, 2), round(avail, 2), gpu))
            if guard_gib is not None and avail < guard_gib and guard is None:
                guard = {"atSec": round(time.time() - t0, 1), "rssGiB": round(rss, 2), "availGiB": round(avail, 2)}
                os.killpg(p.pid, signal.SIGKILL)
            if time.time() - t0 > timeout:
                os.killpg(p.pid, signal.SIGKILL)
            time.sleep(2)
    with open(log_path + ".mem.csv", "w") as f:
        f.write("t,rss_gib,host_avail_gib,gpu_mib\n" + "\n".join(",".join(map(str, s)) for s in samples) + "\n")
    return {"rc": p.returncode, "wallSec": round(time.time() - t0, 1), "rssPeakGiB": round(peak_rss, 2),
            "hostAvailMinGiB": round(min_avail, 2), "gpuPeakMiB": peak_gpu, "guardStop": guard}


GPUS = sh("nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader")
print(GPUS)
if "T4" not in GPUS.splitlines()[0]:
    json.dump({"aborted": f"GPU 0 is not a T4: {GPUS}"}, open(f"{OUT}/bench_result.json", "w"))
    raise SystemExit("not a T4")
R["gpu"] = GPUS


@step("setup")
def _():
    sh(f"rm -rf {LS} {V1} {V2} {W} && mkdir -p {V1} {V2} {W}")
    sh(f"git clone -q --filter=blob:none https://github.com/bytedance/LatentSync.git {LS} && "
       f"git -C {LS} checkout -q --detach {LS_COMMIT}", timeout=600)
    for name, dst in (("v1_code", V1), ("v2_code", V2)):   # Kaggle unpacks .tar.gz uploads into directories
        if os.path.isdir(f"{DATA}/{name}"):
            sh(f"cp -r {DATA}/{name}/. {dst}/")
        else:
            sh(f"tar xzf {DATA}/{name}.tar.gz -C {dst}")
        sh(f"find {dst} -name '._*' -delete")  # macOS AppleDouble files from the archive
    R["code"] = {"v1": open(f"{V1}/COMMIT").read().strip(), "v2": open(f"{V2}/COMMIT").read().strip()}
    skip = ("torch", "torchvision", "gradio", "mediapipe", "lpips", "scenedetect", "python_speech_features",
            "face-alignment", "insightface", "onnxruntime-gpu")
    req = open(f"{LS}/requirements.txt").read().splitlines()
    keep = [r for r in req if r.strip() and not r.startswith("--") and r.split("==")[0].strip().lower() not in skip]
    open("/tmp/req.txt", "w").write("\n".join(keep + ["mediapipe==0.10.21", "psutil"]) + "\n")
    open("/tmp/constraints.txt", "w").write("numpy==1.26.4\nopencv-contrib-python==4.9.0.80\n")
    sh("pip install -q uv psutil", timeout=600)
    sh("uv venv --python 3.10 /tmp/py310", timeout=600)
    sh(f"uv pip install --python {PY} torch==2.5.1+cu121 torchvision==0.20.1+cu121 "
       "--index-url https://download.pytorch.org/whl/cu121", timeout=2400)
    sh(f"uv pip install --python {PY} -r /tmp/req.txt -c /tmp/constraints.txt --index-url https://pypi.org/simple",
       timeout=2400)
    open(f"{OUT}/freeze.txt", "w").write(sh(f"uv pip freeze --python {PY}") + "\n")
    ck = f"{LS}/checkpoints"
    os.makedirs(ck, exist_ok=True)
    open("/tmp/dl.py", "w").write(
        "from huggingface_hub import hf_hub_download\n"
        f"for f in ['latentsync_unet.pt', 'whisper/tiny.pt']:\n"
        f"    hf_hub_download('ByteDance/LatentSync-1.6', f, revision='{HF_REV['ByteDance/LatentSync-1.6']}', "
        f"local_dir='{ck}')\n"
        f"for f in ['config.json', 'diffusion_pytorch_model.safetensors']:\n"
        f"    hf_hub_download('stabilityai/sd-vae-ft-mse', f, revision='{HF_REV['stabilityai/sd-vae-ft-mse']}', "
        f"local_dir='{ck}/sd-vae-ft-mse')\n")
    sh(f"{PY} /tmp/dl.py", timeout=1800)
    for f, u in URLS.items():
        sh(f"curl -fsSL -o {ck}/{f} {u}", timeout=300)
    for rel, want in WEIGHT_SHA.items():
        assert sha256(f"{LS}/{rel}") == want, f"sha256 mismatch: {rel}"
    R["ffmpeg"] = sh("ffmpeg -version | head -1")



@step("diag")
def _():
    sh(f"cp {DATA}/clip25.mp4 {DATA}/clip25.wav {W}/")
    work = f"{W}/diag"
    r = monitored(f"cd {V2} && PYTHONPATH={V2} {PY} -m lst4 prepare --latentsync {LS} --video {W}/clip25.mp4 "
                  f"--work {work} --steps {STEPS} --guidance {GUIDANCE} --seed {SEED}", V2, f"{OUT}/prepare.log")
    assert r["rc"] == 0, open(f"{OUT}/prepare.log").read()[-2000:]
    r = monitored(f"{PY} {V1}/run_ls16.py --repo . --video {W}/clip25.mp4 --audio {W}/clip25.wav --out {W}/up.mp4 "
                  f"--stats {OUT}/upstream_stats.json --dtype fp16 --vae-slicing --deepcache --steps {STEPS} "
                  f"--guidance {GUIDANCE} --seed {SEED}", LS, f"{OUT}/upstream.log")
    assert r["rc"] == 0, open(f"{OUT}/upstream.log").read()[-2000:]
    r = monitored(f"cd {V2} && PYTHONPATH={V2} {PY} tools/gen_diag.py --work {work} --frames 64 "
                  f"--seeds 1247,1,2,3,4 --upstream-video {W}/up.mp4 --report {OUT}/gen_diag.json", V2,
                  f"{OUT}/gen_diag.log")
    assert r["rc"] == 0, open(f"{OUT}/gen_diag.log").read()[-2000:]
    R["timeline"] = json.load(open(f"{work}/timeline.json"))
    R["timeline"].pop("src_of_25", None)


R["times"] = T
R["gen_diag"] = json.load(open(f"{OUT}/gen_diag.json"))
json.dump(R, open(f"{OUT}/diag_result.json", "w"), indent=2, default=str)
print(json.dumps(R["gen_diag"], indent=2))
