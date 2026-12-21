"""Export the anonymised v2 measurement records into results/v2/ from a private bench directory.

The private directory holds the Kaggle outputs of kaggle/dev/bench_obs_t4.py (bench_result.json, *_verify.json,
*.log.mem.csv, plus videos and contact sheets that show a face). Only an allowlist of numeric fields is copied:
no paths, no dataset names, no images or videos, no head-pose or face geometry statistics.

  python tools/export_results_v2.py --v1-run PRIVATE/run1_v2_before_fix --v2-run PRIVATE/run2_v2_after_fix \
      --out results/v2

v1 numbers come from the run that executed v1 (later runs reuse them); v2 numbers from the run the README quotes.
"""
from __future__ import annotations

import argparse
import csv
import json
import os

MONITOR = ("rc", "wallSec", "rssPeakGiB", "hostAvailMinGiB", "gpuPeakMiB", "guardStop")
VERIFY = ("frames", "patched", "passthrough", "ramped", "fpsMode", "inferRate", "rate", "badIntervalsSec",
          "noFaceFrames", "geometryFrames", "handFrames", "outFrames", "expectedFrames", "framesMatch",
          "ptsMonotonic", "outRate", "videoEndSec", "audioEndSec", "avEndSkewMs", "avEndSkewFrames",
          "preEncodeChangedOutsideMask", "passthroughChangedPixels")
GEN_SUMMARY = ("workerRssPeakGiB", "sampledChildRssPeakMiB", "nvidiaSmiPeakMiB", "torchPeakReservedGiB",
               "rssSpreadGiB", "rssSlopeGiBPerChunk")
V1_STATS = ("dtype", "loadSec", "weightsGiB", "callSec", "peakReservedGiB", "peakAllocatedGiB", "rssPeakGiB",
            "status", "device")
V1_ARGS = ("dtype", "vae_slicing", "steps", "guidance", "deepcache", "seed")
CHECK = ("outFrames", "expectedFrames", "framesMatch", "ptsMonotonic", "outRate", "videoEndSec", "audioEndSec",
         "avEndSkewMs", "avEndSkewFrames")
METRICS = ("eyePsnr", "outsidePsnr", "mouthPsnr", "mouthSsim", "handDiff", "contentOffsetMs")

KERNEL = {"kernel": "kaggle/dev/bench_obs_t4.py", "monitor": "process-tree RSS, free host RAM and nvidia-smi every 2 s",
          "guardGiB": 1.5, "guardRule": "kill the run when free host RAM drops below guardGiB",
          "steps": 10, "guidance": 1.5, "seed": 1247, "deepcache": True, "dtype": "fp16",
          "latentsyncCommit": "a229c39", "window": {"startSec": 36.0, "durationSec": 20.0}}


def pick(d, keys):
    return {k: d[k] for k in keys if k in d}


def gpu_name(s):
    first = s.splitlines()[0].split(",")
    return {"name": first[1].strip(), "memoryTotal": first[2].strip(), "gpusVisible": len(s.splitlines()),
            "gpusUsed": 1}


def v2_run(r):
    return {"prepare": pick(r["prepare"], MONITOR), "generate": pick(r["generate"], MONITOR),
            "compose": pick(r["compose"], MONITOR), "totalSec": r["totalSec"],
            "generateSummary": pick(r["generateSummary"], GEN_SUMMARY), "verify": pick(r["verify"], VERIFY)}


def v1_run(r):
    out = pick(r, MONITOR + ("completed",))
    if "stats" in r:
        out["stats"] = pick(r["stats"], V1_STATS)
        out["args"] = pick(r["stats"].get("args", {}), V1_ARGS)
    if "check" in r:
        out["check"] = pick(r["check"], CHECK)
    return out


def copy_mem_csv(src, dst):
    with open(src) as f, open(dst, "w", newline="") as g:
        rows = list(csv.reader(f))
        assert rows[0] == ["t", "rss_gib", "host_avail_gib", "gpu_mib"], rows[0]
        w = csv.writer(g, lineterminator="\n")
        w.writerow(rows[0])
        for row in rows[1:]:
            w.writerow([float(row[0]), float(row[1]), float(row[2]), int(row[3])])


def write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=False)
        f.write("\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v1-run", required=True)
    ap.add_argument("--v2-run", required=True)
    ap.add_argument("--out", default="results/v2")
    a = ap.parse_args(argv)
    r1 = json.load(open(os.path.join(a.v1_run, "bench_result.json")))
    r2 = json.load(open(os.path.join(a.v2_run, "bench_result.json")))
    common = {**KERNEL, "gpu": gpu_name(r2["gpu"]), "ffmpeg": r2["ffmpeg"].split(" Copyright")[0]}

    write(os.path.join(a.out, "full", "run.json"), {
        "test": "FULL CLIP: 67.7 s self-recorded clip, memory and completion",
        **common,
        "code": {"v1": r1["code"]["v1"], "v2": r2["code"]["v2"]},
        "v1": v1_run(r1["v1_full"]),
        "v2": v2_run(r2["v2_full"]),
    })
    copy_mem_csv(os.path.join(a.v1_run, "v1_full.log.mem.csv"), os.path.join(a.out, "full", "v1_mem.csv"))

    bw = r2["bench_window"]
    write(os.path.join(a.out, "matched", "run.json"), {
        "test": "MATCHED TEST: 20 s window (36-56 s) of the same clip, own voice (self-reconstruction), quality",
        **common,
        "code": {"v1": r1["code"]["v1"], "v2": r2["code"]["v2"]},
        "v1": v1_run(r1["v1_w20"]),
        "v2_keep": v2_run(r2["v2_keep20"]),
        "v2_native": v2_run(r2["v2_native20"]),
        "compare": {"tool": "tools/bench_compare.py",
                    "sourceFrames": bw["sourceFrames"], "rate": bw["rate"], "mouthFrames": bw["mouthFrames"],
                    "handFrames": bw["handFrames"],
                    "candidates": {name: {"frames": c["frames"], "rate": c["rate"],
                                          "matchedSourceFrames": c["matchedSourceFrames"], **pick(c, METRICS)}
                                   for name, c in bw["candidates"].items()}},
        "keepVsNative": {"generationSec": {"keep": r2["ab"]["keep"]["genSec"], "native": r2["ab"]["native"]["genSec"]},
                         "inferenceFrames": {"keep": r2["ab"]["keep"]["inferenceFrames"],
                                             "native": r2["ab"]["native"]["inferenceFrames"]}},
    })
    copy_mem_csv(os.path.join(a.v1_run, "v1_w20.log.mem.csv"), os.path.join(a.out, "matched", "v1_mem.csv"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
