import numpy as np
import pytest
import torch

from conftest import needs_ls
from lst4 import whisper_feats as W


def test_window_starts():
    assert W.window_starts(2999) == [0]
    assert W.window_starts(3000) == [0]
    assert W.window_starts(3001) == [0, 2400]
    assert W.window_starts(7500) == [0, 2400, 4800]          # 75 s
    assert W.window_starts(9000) == [0, 2400, 4800, 7200]    # 90 s
    for n in range(3001, 20000, 37):
        s = W.window_starts(n)
        assert s[-1] + 3000 >= n and s[-2] + 3000 < n


def test_assign_rows_max_context():
    n_rows = 4500  # 90 s
    starts = W.window_starts(9000)
    rows = W.assign_rows(n_rows, starts)
    assert len(rows) == n_rows
    for r, (w, k) in enumerate(rows):
        a = starts[w] // 2
        assert a + k == r and 0 <= k < 1500
        b = min(a + 1500, n_rows)
        left = np.inf if a == 0 else r - a
        right = np.inf if b == n_rows else b - 1 - r
        # (30 s - 24 s) / 2 = 3 s (150 rows) of context on each side, except at the real track edges
        assert min(left, right) >= 150
    # upstream's back-to-back edge at 30 s (row 1500) now sits mid-window
    w, k = rows[1500]
    assert 300 <= k <= 1200
    worst = min(min(np.inf if starts[w] == 0 else r - starts[w] // 2,
                    np.inf if starts[w] // 2 + 1500 >= n_rows else starts[w] // 2 + 1499 - r)
                for r, (w, _) in enumerate(rows))
    assert worst == 150


@needs_ls
@pytest.mark.parametrize("fps,n_rows,upstream_n", [(25, 700, 352), (30, 700, 422), (25, 4500, 2252)])
def test_upstream_feature2chunks_overshoots_by_two(fps, n_rows, upstream_n):
    from latentsync.whisper.audio2feature import Audio2Feature
    sl = W._slicer(embedding_dim=4)
    feats = torch.zeros(n_rows, 2, 4)
    got = sl.feature2chunks(feats, fps)                       # the real upstream method
    assert len(got) == upstream_n == W.upstream_feature2chunks_count(n_rows, fps)
    intended = n_rows * fps // 50
    assert upstream_n - intended == 2


@needs_ls
def test_frame_windows_exact_count_and_equal_to_upstream():
    from latentsync.whisper.audio2feature import Audio2Feature
    feats = torch.randn(700, 5, 8)
    idx = list(range(350))
    ours = W.frame_windows(feats, idx)
    assert ours.shape == (350, 50, 8)
    up = W._slicer(8).feature2chunks(feats, 25)
    for j in idx:
        assert torch.equal(ours[j], up[j])


class FakeWhisper(torch.nn.Module):
    """Encoder output depends on the window's content and position, like a real encoder: row k of a window gets
    the mean of mel frames [2k, 2k+2) of that window, plus a per-layer offset and a small dependence on the
    whole-window mean (context)."""

    def __init__(self, layers=3, state=4):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))
        self.layers, self.state = layers, state
        self.encoder = self._enc

    def _enc(self, seg, include_embeddings=True):
        x = seg[0].float()                                     # (80, 3000)
        rows = x.reshape(80, 1500, 2).mean(-1).mean(0)        # (1500,)
        ctx = x.mean()
        emb = np.stack([np.stack([(rows + l + 0.1 * ctx).numpy()] * self.state, -1) for l in range(self.layers)])
        return None, emb[None]                                 # (1, L, 1500, C)


@needs_ls
@pytest.mark.parametrize("secs", [7.3, 29.9, 75.0, 90.0])
def test_extract_global_vs_upstream(tmp_path, secs):
    import soundfile as sf
    from latentsync.whisper.whisper.audio import log_mel_spectrogram, pad_or_trim

    sr = 16000
    t = np.arange(int(secs * sr)) / sr
    audio = (0.3 * np.sin(2 * np.pi * 220 * t) * (1 + np.sin(2 * np.pi * 0.37 * t))).astype(np.float32)
    path = str(tmp_path / "a.wav")
    sf.write(path, audio, sr)
    model = FakeWhisper()
    feats, info = W.extract_global(model, path)
    mel = log_mel_spectrogram(path)
    n_mel = mel.shape[-1]
    assert feats.shape == (n_mel // 2, 3, 4) and info["n_rows"] == n_mel // 2

    # upstream: back-to-back windows (transcribe.py sample_skip = 3000)
    up_starts = list(range(0, n_mel, 3000))
    up_w = [model.encoder(pad_or_trim(mel[:, s:s + 3000], 3000).unsqueeze(0))[1].transpose(0, 2, 1, 3).squeeze(0)
            for s in up_starts]
    up = W.upstream_concat(up_w, up_starts, n_mel)
    assert up.shape[0] == feats.shape[0]
    if n_mel <= 3000:
        assert np.array_equal(up, feats.numpy())                # one window: identical to upstream
    else:
        same = np.all(up == feats.numpy(), axis=(1, 2))
        assert same[:1200].all()                                 # first window's core is unchanged
        assert not same.all()                                    # rows near 30 s edges now get context
