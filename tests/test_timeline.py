from fractions import Fraction as F

import pytest

from lst4 import timeline as T


def test_ntsc_counts_exact():
    r = F(30000, 1001)
    n_src = 2248                       # 75 s at 29.97 is 2247.75 frames; the file has 2248
    d = T.duration_of(n_src, r)
    assert d == F(2248 * 1001, 30000)  # 75.0083... s, exact
    n25 = T.n_infer_frames(n_src, r)
    assert n25 == 1876                 # ceil(75.0083 * 25)
    assert (n25 - 1) / F(25) < d <= n25 / F(25)


def test_treating_2997_as_30_drifts():
    # the error this module exists to avoid: 90 s at 30000/1001 vs 30 differs by 0.09 s = 2.7 frames
    n = 2697
    drift = T.duration_of(n, F(30000, 1001)) - T.duration_of(n, F(30))
    assert abs(float(drift) - 0.09) < 1e-3


@pytest.mark.parametrize("rate", [F(24000, 1001), F(24), F(25), F(30000, 1001), F(30), F(60000, 1001), F(60)])
def test_infer_map_nearest_and_monotonic(rate):
    n_src = int(rate * 12) + 1
    m = T.infer_to_src_map(n_src, rate)
    assert len(m) == T.n_infer_frames(n_src, rate)
    assert all(b >= a for a, b in zip(m, m[1:]))
    assert m[0] == 0 and m[-1] <= n_src - 1
    for j, i in enumerate(m):
        t = F(j, 25)
        # nearest source frame (ties up), unless clipped at the end
        if i < n_src - 1:
            assert abs(i / rate - t) <= 1 / (2 * rate)


def test_25_to_25_is_identity():
    assert T.infer_to_src_map(250, F(25)) == list(range(250))


def test_30_to_25_drops_one_in_six():
    m = T.infer_to_src_map(300, F(30))
    assert len(m) == 250
    assert len(set(m)) == 250  # no source frame used twice
    assert m[:6] == [0, 1, 2, 4, 5, 6]  # t=0.12 s -> 3.6 -> 4 (nearest)


def test_duration_check():
    assert T.check_durations(F(10), F("10.2"), F(1, 4), False) == F(1, 5)
    with pytest.raises(T.DurationMismatch):
        T.check_durations(F(10), F("9.6"), F(1, 4), False)
    assert T.check_durations(F(10), F("9.6"), F(1, 4), True) == F(-2, 5)
