"""Rebuild every v2 number in README.md from the raw records in results/v2/ and check the README says the same.

  python tools/check_results_v2.py          # exit 0: every derived value is in the README, records are clean

Each check derives a value from results/v2/{full,matched,demo}/ and formats it the way the README writes it; the
formatted text must appear in README.md. The records are also scanned for local paths, dataset names, images
and face geometry. The mouth-opening correlation has no raw record in results/v2/ and is listed as such.
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "v2")
M = "−"  # the README writes negative numbers with a minus sign
NO_RAW_RECORD = ("mouth-opening correlation 0.74 / 0.91",)
FORBIDDEN = (r"/Users/", r"/home/", r"/kaggle/input", r"/kaggle/working", r"/tmp/", r"\.mov\b", r"\bobs_",
             r"zoomPx", r"rollDeg", r"landmark", r"sheetFrames", r"\bbbox\b")


def gib(mib):
    return mib / 1024


def f1(x):
    """One decimal, halves rounded up (32.25 -> 32.3), minus sign as in the README."""
    from decimal import ROUND_HALF_UP, Decimal
    return str(Decimal(repr(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)).replace("-", M)


def climb(csv_path):
    rows = [tuple(map(float, r)) for r in list(csv.reader(open(csv_path)))[1:]]
    ipk = max(range(len(rows)), key=lambda i: rows[i][1])
    j = ipk
    while j > 0 and rows[j - 1][1] < rows[j][1]:
        j -= 1
    return rows[j][1], rows[ipk][1], rows[ipk][0] - rows[j][0], rows


def expected():
    full = json.load(open(os.path.join(RES, "full", "run.json")))
    mt = json.load(open(os.path.join(RES, "matched", "run.json")))
    v1, v2 = full["v1"], full["v2"]
    dr, dc, dg = (json.load(open(os.path.join(RES, "demo", f + ".json"))) for f in ("run", "compose", "generate"))
    dw = [f1(x) for x in dg["memory"]["workerRssPeakGiB"]]
    assert len(dw) == 2 and len(set(dw)) == 1 and dg["complete"], "demo: two chunks with the same rounded peak expected"
    assert dc["passthrough"] == dc["geometryFrames"] == 1 and dc["handFrames"] == 0, "demo: pass-through record changed"
    start, peak, dt, rows = climb(os.path.join(RES, "full", "v1_mem.csv"))
    assert abs(peak - v1["rssPeakGiB"]) < 1e-9, "CSV peak and run.json peak differ"
    workers = v2["generateSummary"]["workerRssPeakGiB"]
    iv = v2["verify"]["badIntervalsSec"]
    c = mt["compare"]["candidates"]
    med = lambda k, m: f1(c[k][m]["median"])
    out = {
        # FULL CLIP
        "v1 stop time": f"{f1(v1['wallSec'] / 60)} min",
        "v1 stopped by the guard": "guard stop" if v1["guardStop"] and not v1["completed"] else "?",
        "guard threshold": f"below {full['guardGiB']} GiB",
        "v2 total time": f"{f1(v2['totalSec'] / 60)} min",
        "v1 process-tree RSS": f"{f1(v1['rssPeakGiB'])} GiB",
        "v2 process-tree RSS": f"{v2['generate']['rssPeakGiB']:.2f} GiB",
        "v2 lowest free host RAM": f"{f1(v2['generate']['hostAvailMinGiB'])} GiB",
        "v2 worker peak RSS": f"{f1(max(workers))} GiB per worker",
        "chunks": f"flat across {len(workers)} chunks",
        "v1 GPU": f"{f1(gib(v1['gpuPeakMiB']))} GiB",
        "v2 GPU": f"{f1(gib(v2['generate']['gpuPeakMiB']))} GiB",
        "v2 frames": f"{v2['verify']['outFrames']} of {v2['verify']['expectedFrames']}",
        "v2 A/V end": f"{f1(v2['verify']['avEndSkewMs'])} ms",
        "pass-through intervals": ", ".join(f"{f1(a)}–{f1(b)} s" for a, b in iv),
        "v1 RSS climb": f"RSS {f1(start)} → {f1(peak)} GiB in ~{dt:.0f} s",
        # MATCHED TEST
        "v1 frames": f"{mt['v1']['check']['outFrames']} frames at {mt['v1']['check']['outRate']} fps",
        "v2 frames 20 s": f"{mt['v2_keep']['verify']['outFrames']} frames at {mt['v2_keep']['verify']['outRate']} fps",
        "v1 wall": f"{f1(mt['v1']['wallSec'] / 60)} min",
        "v2 wall": f"{f1(mt['v2_keep']['totalSec'] / 60)} min",
        "v1 content offset": f"{f1(c['v1']['contentOffsetMs']['mean'])} ms mean, "
                             f"{M}{round(abs(c['v1']['contentOffsetMs']['min']))} ms worst",
        "v2 content offset": f"| {f1(c['v2_keep']['contentOffsetMs']['max']).replace('.0', '')} ms |",
        "v1 A/V end": f"{M}{abs(mt['v1']['check']['avEndSkewMs']):.0f} ms ({abs(mt['v1']['check']['avEndSkewFrames']):.1f} frames)",
        "v2 A/V end 20 s": f"| {mt['v2_keep']['verify']['avEndSkewMs']:.1f} ms |",
        "eye PSNR": f"{med('v1', 'eyePsnr')} dB | **{med('v2_keep', 'eyePsnr')} dB** | {med('control', 'eyePsnr')} dB",
        "outside PSNR": f"{med('v1', 'outsidePsnr')} dB | **{med('v2_keep', 'outsidePsnr')} dB** | {med('control', 'outsidePsnr')} dB",
        "mouth PSNR/SSIM": f"{med('v1', 'mouthPsnr')} dB / {med('v1', 'mouthSsim')} | **{med('v2_keep', 'mouthPsnr')} dB / "
                           f"{med('v2_keep', 'mouthSsim')}** | {med('control', 'mouthPsnr')} / {med('control', 'mouthSsim')}",
        "hand diff": f"{f1(c['v1']['handDiff']['mean'])}: lips drawn over the fingers | **{c['v2_keep']['handDiff']['mean']:.2f}**",
        "native mouth PSNR": f"+{c['v2_native']['mouthPsnr']['median'] - c['v2_keep']['mouthPsnr']['median']:.1f} dB mouth PSNR",
        "native generation time": "+{:.0f} % generation time".format(
            100 * (mt["keepVsNative"]["generationSec"]["native"] / mt["keepVsNative"]["generationSec"]["keep"] - 1)),
        # PUBLIC DEMO
        "demo total time": f"| Total time, Run All including setup | {f1(dr['runAllSec'] / 60)} min |",
        "demo chunks": "two chunks ({} + {} frames at 25 fps)".format(*(c["owned"] for c in dg["chunks"])),
        "demo worker RSS": f"{dw[0]} GiB in both chunks",
        "demo GPU": f"| GPU memory peak (nvidia-smi) | {f1(gib(max(dg['memory']['nvidiaSmiPeakMiB'])))} GiB |",
        "demo frames": f"| Output frames | {dc['outFrames']} of {dc['expectedFrames']}, {dc['outRate']} fps |",
        "demo passed through": f"{dc['passthrough']} (landmark jump at {dc['badIntervalsSec'][0][0]:.2f} s)",
        "demo A/V end": f"| A/V end difference (stream ends, not lip sync) | {f1(dc['avEndSkewMs'])} ms |",
        "demo code": f"code `{dr['codeCommit'][:7]}`",
    }
    return out


def scan_records():
    bad = []
    for dp, _, fs in os.walk(RES):
        for f in fs:
            p = os.path.join(dp, f)
            if not f.endswith((".json", ".csv", ".md")):
                bad.append((p, "file type not allowed (no images or videos)"))
                continue
            t = open(p).read()
            for pat in FORBIDDEN:
                if f.endswith(".md") and pat in (r"/kaggle/working",):
                    continue
                if re.search(pat, t):
                    bad.append((p, pat))
    return bad


def main() -> int:
    readme = open(os.path.join(ROOT, "README.md")).read()
    exp = expected()
    missing = [(k, v) for k, v in exp.items() if v not in readme]
    for k, v in exp.items():
        print(("OK      " if (k, v) not in missing else "MISSING ") + f"{k}: {v}")
    for k in NO_RAW_RECORD:
        print(f"NO RAW  {k}")
    bad = scan_records()
    for p, why in bad:
        print(f"PRIVATE {os.path.relpath(p, ROOT)}: {why}")
    ok = not missing and not bad
    print(f"results/v2 check: {'PASS' if ok else 'FAIL'} {len(exp) - len(missing)}/{len(exp)} README values rebuilt "
          f"from raw records, {len(bad)} privacy hits, {len(NO_RAW_RECORD)} items without a raw record")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
