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
