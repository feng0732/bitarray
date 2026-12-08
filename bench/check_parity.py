"""Verify bytes-like and iterator inputs produce identical results and
raise identical exception types/messages across sc_decode and vl_decode."""
import array
import itertools
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bitarray import bitarray
from bitarray.util import sc_decode, vl_decode


def call(fn, source, *extra):
    try:
        return ("ok", fn(source, *extra))
    except Exception as e:
        return (type(e).__name__, str(e))


def check(fn, data, *extra):
    r_bytes = call(fn, bytes(data), *extra)
    r_iter = call(fn, iter(list(data)), *extra)
    r_ba = call(fn, bytearray(data), *extra)
    r_mv = call(fn, memoryview(bytes(data)), *extra)

    # compare only type + message (results are bitarrays; compare values)
    def norm(r):
        tag, val = r
        if tag == "ok":
            return ("ok", val.endian, len(val), val.to01())
        return (tag, val)

    nb, ni, nba, nmv = norm(r_bytes), norm(r_iter), norm(r_ba), norm(r_mv)
    assert nb == ni == nba == nmv, (fn.__name__, data.hex(), nb, ni, nba, nmv)


# ---------- sc_decode error vectors (mirrors test_util expectations) ------
sc_vectors = [
    b"",                          # empty -> StopIteration
    b"\x09",                      # header overflow
    b"\x20",                      # invalid header
    b"\xc0",                      # invalid header (high bits)
    b"\x01\x10\xc0",             # invalid block head
    b"\x01\x05\x02\xff\xff\x00", # raw overrun
    b"\x01\x80\xa1\x80\x00",     # sparse index too high (n=1)
    b"\x02\x00\x02\xc2\x01\x00\x02\x00",          # n=2 too high
    b"\x02\x00\x80\xc3\x01\x00\x80\x00\x00",      # n=3 too high
    b"\x01\x10\xc4\x01\x00\x00\x00\x80\x00",      # n=4
    b"\x01\x10\xc4\x01\xff\xff\xff\xff\x00",      # n=4 large
    b"\x01\x04\x01",             # truncated raw
    b"\x01\x04\xa1",             # truncated sparse (missing index)
    b"\x01\x04\xa0",             # truncated (stop missing)
    b"\x02\x77",                 # truncated header nbits
]
for v in sc_vectors:
    check(sc_decode, v)

# value-range errors must match too (256 and -1 are ValueErrors); these
# cannot live in a bytes object, so compare list vs. iterator directly
for bad in (256, -1):
    r1 = call(sc_decode, [17, 3, 1, 32, bad])
    r2 = call(sc_decode, iter([17, 3, 1, 32, bad]))
    assert r1[0] == r2[0] == "ValueError", (bad, r1, r2)
    assert r1[1] == r2[1], (bad, r1, r2)

# type errors (non-integer items); use a valid header (0x01 0x10) followed
# by a block byte so the offending item is actually read as a stream byte
for item in (None, 3.2, Ellipsis, "foo"):
    r1 = call(sc_decode, iter([0x01, 0x10, item]))
    r2 = call(sc_decode, [0x01, 0x10, item])  # list -> iterator path
    assert r1[0] == r2[0] == "TypeError", (item, r1, r2)
    assert r1[1] == r2[1], (item, r1, r2)

# ---------- vl_decode error vectors ----------
vl_vectors = [
    b"",                # StopIteration
    b"\x70",            # invalid head (padding 7)
    b"\xf0",
    b"\x50",            # padding > 4, single byte
    b"\x80",            # continuation but no terminator
    b"\x80\x80",
]
for v in vl_vectors:
    for endian in (None, "big", "little"):
        check(vl_decode, v, endian)

# non-integer items
for item in (None, 2.34, Ellipsis, "foo"):
    r1 = call(vl_decode, iter([0x95, item]))
    r2 = call(vl_decode, [0x95, item])
    assert r1[0] == r2[0] == "TypeError", (item, r1, r2)

# ---------- valid round trips through every supported container ---------
rnd = bitarray([i % 3 == 0 for i in range(1000)])
from bitarray.util import sc_encode, vl_encode
for a in (bitarray(""), bitarray("1"), rnd,
          bitarray(5000, "little"), bitarray(5000, "big")):
    for enc, dec in ((sc_encode, sc_decode), (vl_encode, vl_decode)):
        blob = enc(a)
        for src in (blob, bytearray(blob), memoryview(blob),
                    array.array("B", blob), list(blob), iter(blob)):
            out = dec(src) if dec is sc_decode else dec(src, a.endian)
            assert out == a, (enc.__name__, type(src).__name__)

print("all error/result parity checks passed")
