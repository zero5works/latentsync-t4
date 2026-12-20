# Setting up latentsync-t4 (for AI coding agents)

Goal: a working local install that `python -m lst4 doctor` reports as `Ready.`

Requirements the agent can't install for the user: an NVIDIA GPU with a CUDA driver (for `run`), and ffmpeg and git
on PATH. Without a GPU, setup and the CPU tests still work; tell the user that `run` needs a GPU or the
[Kaggle notebook](https://www.kaggle.com/code/ardaboyac/latentsync-1-6-long-video-lip-sync-on-a-free-t4).

## Steps (from the repo root)

```bash
uv venv --python 3.10 .venv && source .venv/bin/activate   # or: python3.10 -m venv .venv
python -m lst4 setup --latentsync LatentSync --dry-run      # show the plan first
python -m lst4 setup --latentsync LatentSync
python -m lst4 doctor --latentsync LatentSync               # exit code 0 = ready
```

- `setup` clones LatentSync at commit `a229c39`, installs pinned packages into the active venv and downloads 5
  weight files, checking each sha256. Re-running it is safe: finished parts are skipped.
- If `doctor` reports a problem, run the command it prints under `To fix:`. Don't patch around it.
- CPU-only check of the install: `LST4_LATENTSYNC=$PWD/LatentSync pytest tests` (needs `pip install -r requirements-dev.txt`).

## Don'ts

- Don't install into the system Python. `setup` refuses without a venv; `--system` exists, use it only if the user asks.
- Don't edit the LatentSync checkout or move it to another commit. The numbers in the README were measured at `a229c39`.
- Don't set `LST4_SKIP_CHECKS=1` to get past a failing check.
- Use only footage the user owns or has consent for. LatentSync's weights are OpenRAIL++: check the model card before
  commercial use.

## Run

```bash
python -m lst4 run --latentsync LatentSync --video talk.mp4 --audio dub.wav --work work --out talk_synced.mp4
```

About 1 hour per minute of video on a T4. If it stops, the same command continues from the last finished chunk.
