"""Before (v1 runner, main) vs after (v2) on one Kaggle T4, on a private self-recorded clip.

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

DATA = sorted(glob.glob("/kaggle/input/**/clip.mov", recursive=True))[0].rsplit("/", 1)[0]  # mount layout varies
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


@step("inputs")
def _():
    s, d = WINDOW
    sh(f"cp {DATA}/clip.mov {W}/clip.mov")
    sh(f"ffmpeg -v error -y -ss {s} -i {W}/clip.mov -t {d} -c:v libx264 -crf 16 -pix_fmt yuv420p "
       f"-c:a aac -b:a 192k {W}/w20.mp4", timeout=1800)
    sh(f"ffmpeg -v error -y -i {W}/w20.mp4 -vn -c:a pcm_s16le {W}/w20.wav")
    sh(f"ffmpeg -v error -y -i {W}/clip.mov -vn -c:a pcm_s16le {W}/clip.wav")
    sh(f"ffmpeg -v error -y -i {W}/w20.mp4 -c:v libx264 -crf 17 -preset medium -pix_fmt yuv420p "
       f"-colorspace bt709 -color_primaries bt709 -color_trc bt709 -an {W}/control20.mp4", timeout=1800)


def v2_run(name, video, mode):
    work = f"{W}/{name}"
    base = (f"cd {V2} && PYTHONPATH={V2} {PY} -m lst4 {{st}} --latentsync {LS} --video {video} --work {work} "
            f"--fps-mode {mode} --steps {STEPS} --guidance {GUIDANCE} --seed {SEED}")
    res = {}
    for st in ("prepare", "generate"):
        res[st] = monitored(base.format(st=st), V2, f"{OUT}/{name}_{st}.log")
        if res[st]["rc"] != 0:
            raise RuntimeError(f"{name} {st} failed: {open(f'{OUT}/{name}_{st}.log').read()[-2000:]}")
    res["compose"] = monitored(f"cd {V2} && PYTHONPATH={V2} {PY} tools/t4_verify.py compose --work {work} "
                               f"--out {OUT}/{name}.mp4 --report {OUT}/{name}_verify.json "
                               f"--sheet {OUT}/sheet_{name}_jaw.png", V2, f"{OUT}/{name}_compose.log")
    if res["compose"]["rc"] != 0:
        raise RuntimeError(f"{name} compose failed: {open(f'{OUT}/{name}_compose.log').read()[-2000:]}")
    for f in ("prepare.json", "generate.json", "timeline.json", "compose.json", "memlog.csv"):
        if os.path.exists(f"{work}/{f}"):
            shutil.copy(f"{work}/{f}", f"{OUT}/{name}_{f}")
    res["verify"] = json.load(open(f"{OUT}/{name}_verify.json"))
    res["generateSummary"] = json.load(open(f"{work}/generate.json"))["memory"]
    res["totalSec"] = round(sum(res[k]["wallSec"] for k in ("prepare", "generate", "compose")), 1)
    shutil.rmtree(f"{work}/chunks", ignore_errors=True) if name == "v2_full" else None
    return work, res


def v1_run(name, video, audio, guard):
    out = f"{OUT}/{name}.mp4"
    res = monitored(f"{PY} {V1}/run_ls16.py --repo . --video {video} --audio {audio} --out {out} "
                    f"--stats {OUT}/{name}_stats.json --dtype fp16 --vae-slicing --deepcache --steps {STEPS} "
                    f"--guidance {GUIDANCE} --seed {SEED}", LS, f"{OUT}/{name}.log", GUARD_GIB if guard else None)
    if os.path.exists(f"{OUT}/{name}_stats.json"):
        res["stats"] = json.load(open(f"{OUT}/{name}_stats.json"))
    res["completed"] = res["rc"] == 0 and os.path.exists(out)
    if res["completed"]:
        res["check"] = json.loads(sh(f"cd {V2} && PYTHONPATH={V2} {PY} -c \"import json; from lst4 import pipeline, "
                                     f"media; v = media.probe_video('{out}'); "
                                     f"print(json.dumps(pipeline.check_output('{out}', v.n, 25)))\""))
    return res


@step("v2_full")
def _():
    R["v2_full_work"], R["v2_full"] = v2_run("v2_full", f"{W}/clip.mov", "keep")


@step("v2_window")
def _():
    R["v2_keep20_work"], R["v2_keep20"] = v2_run("v2_keep20", f"{W}/w20.mp4", "keep")
    R["v2_native20_work"], R["v2_native20"] = v2_run("v2_native20", f"{W}/w20.mp4", "native")
    sh(f"cd {V2} && PYTHONPATH={V2} {PY} tools/t4_verify.py ab --work-a {R['v2_keep20_work']} "
       f"--out-a {OUT}/v2_keep20.mp4 --work-b {R['v2_native20_work']} --out-b {OUT}/v2_native20.mp4 "
       f"--report {OUT}/ab_keep_native.json --sheet {OUT}/sheet_keep_vs_native.png", timeout=3600)
    R["ab"] = json.load(open(f"{OUT}/ab_keep_native.json"))


REUSE_V1 = os.path.exists(f"{DATA}/v1_w20.mp4")  # v1 is unchanged: reuse a previous run's output + stats


@step("v1_window")
def _():
    if REUSE_V1:
        shutil.copy(f"{DATA}/v1_w20.mp4", f"{OUT}/v1_w20.mp4")
        R["v1_w20"] = {**json.load(open(f"{DATA}/v1_prev.json"))["v1_w20"], "reused": True}
    else:
        R["v1_w20"] = v1_run("v1_w20", f"{W}/w20.mp4", f"{W}/w20.wav", guard=True)


@step("bench_window")
def _():
    c = [f"--cand v1={OUT}/v1_w20.mp4:25"] if R["v1_w20"]["completed"] else []
    c += [f"--cand v2_keep={OUT}/v2_keep20.mp4:src", f"--cand v2_native={OUT}/v2_native20.mp4:src",
          f"--cand control={W}/control20.mp4:src"]
    cols = "v1,v2_keep" if R["v1_w20"]["completed"] else "v2_keep"
    print(sh(f"cd {V2} && PYTHONPATH={V2} {PY} tools/bench_compare.py --work {R['v2_keep20_work']} "
             f"--src {W}/w20.mp4 {' '.join(c)} --report {OUT}/bench_window.json "
             f"--sheet {OUT}/sheet_v1_vs_v2.png --sheet-cols {cols}", timeout=4 * 3600)[-3000:])
    R["bench_window"] = json.load(open(f"{OUT}/bench_window.json"))


@step("v1_full")
def _():
    if REUSE_V1:
        R["v1_full"] = {**json.load(open(f"{DATA}/v1_prev.json"))["v1_full"], "reused": True}
    else:
        R["v1_full"] = v1_run("v1_full", f"{W}/clip.mov", f"{W}/clip.wav", guard=True)


R["times"] = T
for k in [k for k in R if k.endswith("_work")]:
    R.pop(k)
json.dump(R, open(f"{OUT}/bench_result.json", "w"), indent=2, default=str)
for d in glob.glob(f"{W}/*/"):
    shutil.rmtree(f"{d}chunks", ignore_errors=True)
print(json.dumps({"times": T, "v1_full": {k: R["v1_full"].get(k) for k in ("rc", "completed", "guardStop",
                                                                            "rssPeakGiB", "wallSec")}}, indent=2))
