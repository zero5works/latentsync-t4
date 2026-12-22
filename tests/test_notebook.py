"""The Kaggle notebook stays valid and in sync with the CLI (no GPU, no network)."""
import ast
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = os.path.join(ROOT, "kaggle", "latentsync_t4_v2.ipynb")


def cells():
    nb = json.load(open(NB))
    assert nb["nbformat"] == 4
    return nb["cells"]


def test_code_cells_compile_and_have_ids():
    cs = cells()
    assert len({c["id"] for c in cs}) == len(cs)
    for c in cs:
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]))
            assert c["outputs"] == [] and c["execution_count"] is None   # committed without outputs


def test_cli_flags_used_by_the_notebook_exist():
    src = "".join("".join(c["source"]) for c in cells() if c["cell_type"] == "code")
    cli = open(os.path.join(ROOT, "lst4", "__main__.py")).read()
    body = src[src.index("def lst4("):]                       # the lst4 command line and its calls
    body = body[:body.index("\n\n\n")] + src[src.index('lst4("prepare")'):src.index('lst4("prepare")') + 200]
    flags = set(re.findall(r"(--[a-z][a-z0-9-]+)", body))
    assert flags, "no lst4 flags found"
    for f in flags:
        assert f'"{f}"' in cli, f"notebook uses {f}, which lst4 does not define"
    for stage in re.findall(r'lst4\("(\w+)"', src):
        assert f'"{stage}"' in cli


def test_no_private_paths():
    src = json.dumps(cells())
    for bad in ("/Users/", "ardab", ".mov", "obs_", "kaggle/input/lst4"):
        assert bad not in src


def test_repo_ref_is_a_pinned_tag():
    """The public notebook runs a fixed release, so a later push to main can't change what Run All does."""
    src = "".join("".join(c["source"]) for c in cells() if c["cell_type"] == "code")
    ref = re.search(r'^REPO_REF = "([^"]+)"', src, re.M).group(1)
    assert re.fullmatch(r"v\d+\.\d+\.\d+", ref), f"REPO_REF={ref!r}: pin a release tag, not a branch"


def test_demo_runs_two_chunks_and_says_what_it_does_not_test():
    """The demo's fixed frame count gives 320 + 144 frames at 25 fps, and the notebook says there is no hand pass."""
    from fractions import Fraction
    from lst4 import plan, timeline
    src = _code()
    frames, chunks = map(int, re.search(r"DEMO_FRAMES, DEMO_CHUNKS = (\d+), (\d+)", src).groups())
    owned = [c.owned for c in plan.plan_chunks(timeline.n_infer_frames(frames, Fraction(30)))]
    assert owned == [320, 144] and len(owned) == chunks
    assert "demo3_video.mp4" in src and "demo3_audio.wav" in src
    assert "No hand covers the mouth" in "".join(cells()[0]["source"])


def _code():
    return "".join("".join(c["source"]) for c in cells() if c["cell_type"] == "code")


def test_repo_ref_matches_package_version():
    import lst4
    ref = re.search(r'^REPO_REF = "([^"]+)"', _code(), re.M).group(1)
    assert ref == "v" + lst4.__version__


def test_audio_stamp_uses_content_hash(tmp_path):
    """Two WAVs with the same name and size but different samples must give different stamps."""
    src = _code()
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "file_sha256")
    ns = {}
    exec("import hashlib\n" + ast.get_source_segment(src, fn), ns)
    assert "file_sha256(AUDIO)" in src and "getsize(AUDIO)" not in src
    p = tmp_path / "dub.wav"
    p.write_bytes(b"RIFF" + b"\x00" * 100)
    a = ns["file_sha256"](str(p))
    p.write_bytes(b"RIFF" + b"\x01" * 100)
    assert ns["file_sha256"](str(p)) != a


def test_changed_repo_ref_is_applied_to_an_existing_checkout(tmp_path):
    """Run the notebook's latentsync-t4 checkout code twice against a local repo: tag, other tag, then a branch."""
    import subprocess

    def git(*a, cwd=None):
        return subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()

    up = tmp_path / "up"
    up.mkdir()
    git("init", "-q", "-b", "main", cwd=up)
    shas = {}
    for name in ("v0.0.1", "v0.0.2", "tip"):
        (up / "f").write_text(name)
        git("add", "f", cwd=up)
        git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", name, cwd=up)
        shas[name] = git("rev-parse", "HEAD", cwd=up)
        if name != "tip":
            git("tag", name, cwd=up)
    cell = next("".join(c["source"]) for c in cells() if "latentsync-t4 at REPO_REF" in "".join(c["source"]))
    block = cell[cell.index('if not os.path.isdir(f"{CODE}/.git"):'):cell.index("print(")]
    block = block.replace("https://github.com/zero5works/latentsync-t4.git", str(up))
    code = tmp_path / "code"

    def sh(cmd, timeout=None, cwd=None):
        return subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True).stdout.strip()

    for ref, want in (("v0.0.1", "v0.0.1"), ("v0.0.2", "v0.0.2"), ("main", "tip")):
        exec(block, {"os": os, "subprocess": subprocess, "sh": sh, "CODE": str(code), "REPO_REF": ref})
        assert git("rev-parse", "HEAD", cwd=code) == shas[want], ref
