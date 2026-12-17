"""Real LatentSync pipeline helpers + tiny random UNet3D/VAE on CPU (resolution 256, 2 DDIM steps)."""
import os

import numpy as np
import pytest
import torch

from conftest import needs_ls

pytestmark = needs_ls
RES = 256


@pytest.fixture(scope="module")
def setup():
    import tiny_models as T
    from lst4 import worker
    rng = np.random.RandomState(0)
    faces = rng.randint(0, 255, (60, RES, RES, 3), dtype=np.uint8)
    feats = torch.from_numpy(rng.randn(130, 5, 384).astype(np.float32))
    ip = worker.make_image_processor(T.LS_DEFAULT, RES)
    return T, worker, faces, feats, ip


def run(worker, pipe, ip, faces, feats, frames, first_group, **kw):
    return worker.generate_frames(pipe, ip, faces, feats, frames, first_group, steps=2, dtype=torch.float32,
                                  device="cpu", resolution=RES, **kw)


def test_tiny_unet_is_not_degenerate(setup):
    T = setup[0]
    u = T.tiny_unet()
    x = torch.randn(1, 13, 16, 32, 32, generator=torch.Generator().manual_seed(0))
    a = torch.randn(16, 50, 384, generator=torch.Generator().manual_seed(1))
    y1 = u(x, torch.tensor(500), encoder_hidden_states=a).sample
    y2 = u(x, torch.tensor(500), encoder_hidden_states=a * 2).sample
    x2 = x.clone()
    x2[:, 9:13] += 1                                          # reference latent channels
    y3 = u(x2, torch.tensor(500), encoder_hidden_states=a).sample
    assert y1.abs().mean() > 1e-3
    assert (y1 - y2).abs().mean() > 1e-5                      # audio reaches the output
    assert (y1 - y3).abs().mean() > 1e-5                      # reference channels reach the output


@pytest.mark.parametrize("deepcache", [False, True])
def test_split_equals_unsplit(setup, deepcache):
    T, worker, faces, feats, ip = setup
    pipe = T.tiny_pipe(deepcache=deepcache)
    whole = run(worker, pipe, ip, faces, feats, list(range(48)), 0)
    a = run(worker, pipe, ip, faces, feats, list(range(16)), 0)
    b = run(worker, pipe, ip, faces, feats, list(range(16, 48)), 1)
    assert np.array_equal(whole, np.concatenate([a, b]))
    # a different split position gives the same frames too, and order of chunk execution doesn't matter
    b2 = run(worker, pipe, ip, faces, feats, list(range(32, 48)), 2)
    assert np.array_equal(whole[32:], b2)


def test_groups_differ_and_padding_is_harmless(setup):
    T, worker, faces, feats, ip = setup
    pipe = T.tiny_pipe()
    tail = run(worker, pipe, ip, faces, feats, [56, 57, 58, 59] + [59] * 12, 3)     # 4 owned + 12 padding
    assert tail.shape == (16, RES, RES, 3)
    # padding frames are copies of frame 59's input; owned frames are what we keep
    assert not np.array_equal(tail[0], tail[1])


def test_fixed_reference_conditions_but_does_not_freeze(setup):
    """Outside the mouth mask, output pixels must come from each frame's own face, not from the reference."""
    T, worker, faces, feats, ip = setup
    pipe = T.tiny_pipe()
    frames = list(range(16, 32))
    own = run(worker, pipe, ip, faces, feats, frames, 1)
    ref = run(worker, pipe, ip, faces, feats, frames, 1, ref_frames=list(range(40, 56)))
    keep = (ip.mask_image[0].numpy() >= 1.0)                  # 1 = keep (outside the mouth), 0 = generate
    assert keep.mean() > 0.3 and (~keep).mean() > 0.05
    for k, j in enumerate(frames):
        d = np.abs(ref[k].astype(int) - faces[j].astype(int))[keep]
        assert d.max() <= 1                                   # own pixels outside the mask
    assert not np.array_equal(own, ref)                       # but the reference did change the mouth
    inside = ~keep
    assert np.abs(own.astype(int) - ref.astype(int))[:, inside].mean() > 0


def test_initial_noise_matches_upstream_seed(setup):
    """The shared initial noise must be upstream's: set_seed(seed) then prepare_latents(generator=None)."""
    T, worker, faces, feats, ip = setup
    pipe = T.tiny_pipe()
    for seed in (1247, 7):
        mine = pipe.prepare_latents(16, 4, RES, RES, torch.float32, torch.device("cpu"),
                                    torch.Generator(device="cpu").manual_seed(seed))
        torch.manual_seed(seed)
        theirs = pipe.prepare_latents(16, 4, RES, RES, torch.float32, torch.device("cpu"), None)
        assert torch.equal(mine, theirs)


def test_chin_delta_l(setup):
    _, worker, faces, _, _ = setup
    f = faces[:4].copy()
    assert worker.chin_delta_l(f, f) == 0.0
    brighter = np.clip(f.astype(int) + 40, 0, 255).astype(np.uint8)
    assert worker.chin_delta_l(brighter, f) > 10
