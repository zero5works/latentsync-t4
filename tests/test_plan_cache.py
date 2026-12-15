import json
import os

import numpy as np
import pytest

from lst4 import cache, plan


@pytest.mark.parametrize("n25,chunk", [(1, 320), (16, 320), (320, 320), (321, 320), (2250, 320), (1876, 320),
                                       (150, 64)])
def test_plan_covers_each_frame_once(n25, chunk):
    cs = plan.plan_chunks(n25, chunk)
    owned = [f for c in cs for f in range(c.start, c.end)]
    assert owned == list(range(n25))
    for c in cs:
        assert len(c.frames) % 16 == 0
        assert c.frames[: c.owned] == list(range(c.start, c.end))
        assert set(c.frames[c.owned:]) <= {n25 - 1}          # padding repeats the last frame
        assert c.start % 16 == 0 and c.first_group == c.start // 16
    assert all(c.owned == chunk for c in cs[:-1])


def test_plan_rejects_unaligned_chunk():
    with pytest.raises(ValueError):
        plan.plan_chunks(100, 300)


def test_cache_key_is_order_independent_and_sensitive():
    a = plan.cache_key(x=1, y={"b": 2, "a": 1})
    assert a == plan.cache_key(y={"a": 1, "b": 2}, x=1)
    assert a != plan.cache_key(x=1, y={"a": 1, "b": 3})


def test_cache_atomic_verify_and_corruption(tmp_path):
    d = str(tmp_path)
    arr = np.arange(2 * 4 * 4 * 3, dtype=np.uint8).reshape(2, 4, 4, 3)
    assert not cache.is_complete(d, "c0000", "k1")
    cache.save(d, "c0000", arr, "k1", {"start": 0})
    assert cache.is_complete(d, "c0000", "k1")
    assert not cache.is_complete(d, "c0000", "k2")          # settings changed -> recompute
    np.testing.assert_array_equal(cache.load(d, "c0000"), arr)
    assert not [f for f in os.listdir(d) if ".tmp" in f]    # no temp files left
    npy, js = cache.paths(d, "c0000")
    with open(npy, "r+b") as f:                              # flip one byte
        f.seek(-1, 2)
        b = f.read(1)
        f.seek(-1, 2)
        f.write(bytes([b[0] ^ 1]))
    assert cache.is_complete(d, "c0000", "k1", verify=False)
    assert not cache.is_complete(d, "c0000", "k1", verify=True)
    os.remove(js)                                            # crash before the commit marker
    assert not cache.is_complete(d, "c0000", "k1", verify=False)
