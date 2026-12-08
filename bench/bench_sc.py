"""Benchmark sc/vl decode performance.

Scenarios:
  * dense : 8 MB bitarray, fully populated (raw blocks), ~8.4 MB blob
  * sparse: 8 MB bitarray, ~1% populated, ~890 KB sparse (type-2) blob
  * vl    : variable-length encoding of the dense 8 MB bitarray
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bitarray import bitarray
from bitarray.util import sc_encode, sc_decode, vl_encode, vl_decode


def timed(func, arg, repeat=20):
    best = float("inf")
    r = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        r = func(arg)
        t1 = time.perf_counter()
        best = min(best, t1 - t0)
    return best, r


def timed_iter(func, blob, repeat=15):
    best = float("inf")
    r = None
    for _ in range(repeat):
        it = iter(blob)
        t0 = time.perf_counter()
        r = func(it)
        t1 = time.perf_counter()
        best = min(best, t1 - t0)
    return best, r


def report(name, t):
    print("  %-22s %9.3f ms" % (name, t * 1e3))


def main():
    n = 8 * 1024 * 1024 * 8  # 8 MB bitarray (64 Mbit)

    # ---- dense sc data ----
    a_dense = bitarray(n, "little")
    a_dense.setall(1)
    blob_dense = sc_encode(a_dense)
    print("dense: blob %.2f MB" % (len(blob_dense) / 1e6))
    t_enc, _ = timed(sc_encode, a_dense)
    t_dec, b = timed(sc_decode, blob_dense)
    assert b == a_dense
    t_it, b = timed_iter(sc_decode, blob_dense)
    assert b == a_dense
    report("sc_encode", t_enc)
    report("sc_decode bytes", t_dec)
    report("sc_decode iter", t_it)

    # ---- sparse sc data: ~890 KB blob backed by an 8 MB bitarray ----
    a_sparse = bitarray(n, "little")
    a_sparse[::100] = 1
    blob_sparse = sc_encode(a_sparse)
    print("\nsparse: pop=%d blob %.1f KB" %
          (a_sparse.count(1), len(blob_sparse) / 1e3))
    t_enc, _ = timed(sc_encode, a_sparse)
    t_dec, b = timed(sc_decode, blob_sparse)
    assert b == a_sparse
    t_it, b = timed_iter(sc_decode, blob_sparse)
    assert b == a_sparse
    report("sc_encode", t_enc)
    report("sc_decode bytes", t_dec)
    report("sc_decode iter", t_it)

    # ---- vl on dense 8 MB ----
    t_enc, blob_vl = timed(vl_encode, a_dense)
    t_dec, b = timed(vl_decode, blob_vl)
    assert b == a_dense
    t_it, b = timed_iter(vl_decode, blob_vl)
    assert b == a_dense
    print("\nvl: blob %.2f MB" % (len(blob_vl) / 1e6))
    report("vl_encode", t_enc)
    report("vl_decode bytes", t_dec)
    report("vl_decode iter", t_it)


if __name__ == "__main__":
    main()
