"""results/v2/ holds the raw records behind the README's v2 tables, and holds nothing private."""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_readme_numbers_rebuild_from_raw_records():
    p = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "check_results_v2.py")],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "MISSING" not in p.stdout and "PRIVATE" not in p.stdout


def test_records_have_no_private_content():
    for dp, _, fs in os.walk(os.path.join(ROOT, "results", "v2")):
        for f in fs:
            assert f.endswith((".json", ".csv", ".md")), f
            t = open(os.path.join(dp, f)).read()
            for bad in ("/Users/", "/home/", "/kaggle/input", "/tmp/", ".mov", "zoomPx", "rollDeg"):
                assert bad not in t, (f, bad)
            assert not re.search(r"\bobs_", t), f   # recording file names (bench_obs_t4.py is the public kernel)
