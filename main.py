"""Fastest run-length encoder.

Method: SWAR (SIMD within a register) over Python's arbitrary-precision
integers.  The whole input is loaded as one little-endian int, so each
input byte occupies one byte lane and whole-string operations (xor,
add, and, shift) run in C over all lanes at once:

* ``y = x ^ (x << 8)`` puts ``data[i] ^ data[i-1]`` in lane ``i``; the
  lane is zero exactly where a letter repeats its predecessor.
* A zero-lane test turns that into ``e``: lane ``i`` is 1 where
  ``data[i] == data[i-1]``.  ``start = ones ^ e`` marks run starts.
* Repeatedly AND-ing ``cur`` with ``cur >> 8`` yields, in lane ``i``,
  whether the run starting at ``i`` has length at least k, for
  k = 2, 3, ...; summing those indicators gives the run length
  (capped) in every lane, with no per-run Python work.
* Letters and length bytes are masked to run-start lanes only,
  interleaved into a bytearray, and a single ``translate`` deletes
  the sentinel lanes and maps length bytes to digit characters.

Runs of length >= 10 (or >= 18 on the adaptive path below) leave a
marker character instead of a digit; those few runs are then spliced
with their true decimal length.  When a 16 KiB sample shows very
many long runs (density above the break-even point), the length cap
is raised to 17 so lengths 10..17 are finished by C-level
``bytes.replace`` passes instead of a Python loop per long run.
"""

import os

# Length byte d (1..17) -> digit/marker character; 18 -> 'C' marker
# for runs of length >= 18 on the adaptive path.  Letters pass through.
_TABLE = bytearray(range(256))
for _i in range(1, 18):
    _TABLE[_i] = 0x30 + _i  # 1->'1' ... 9->'9', 10->':', ..., 17->'A'
_TABLE[18] = 0x43  # 'C'
_TABLE = bytes(_TABLE)

_NUMS = [str(_i).encode() for _i in range(256)]

# Adaptive-path finish: length bytes 10..17 (translated to ':'..'A')
# become their two-digit decimal form.  Prebuilt so the hot path
# does no per-call bytes construction or table indexing.
_REPL = [(bytes([0x30 + _v]), _NUMS[_v]) for _v in range(10, 18)]


def _fixup(res, marker_int, start, data, marker_byte):
    """Replace each marker byte in ``res`` with the true run length.

    ``marker_int`` has lane ``i`` == 1 exactly at the start of each
    marked run, in the same order the markers appear in ``res``.
    """
    n = len(data)
    marker = marker_int.to_bytes(n, "little")
    parts = res.split(marker_byte)
    out = [parts[0]]
    # Bind the per-run lookups once: this loop is the only Python
    # work proportional to the number of long runs.
    append = out.append
    find = marker.find
    nums = _NUMS
    pos = 0
    idx = 1
    if len(parts) < 201:
        # Few marked runs: measure each with a bounded lstrip.
        while True:
            i = find(b"\x01", pos)
            if i < 0:
                break
            c = data[i:i + 1]
            end = i + 128
            seg = data[i:end]
            runlen = len(seg) - len(seg.lstrip(c))
            while runlen == len(seg) and end < n:
                end = min(n, i + (end - i) * 16)
                seg = data[i:end]
                runlen = len(seg) - len(seg.lstrip(c))
            append(nums[runlen] if runlen < 256
                   else str(runlen).encode())
            append(parts[idx])
            idx += 1
            pos = i + runlen
    else:
        # Many marked runs: a run ends where the next run starts.
        start_find = start.to_bytes(n, "little").find
        while True:
            i = find(b"\x01", pos)
            if i < 0:
                break
            j = start_find(b"\x01", i + 1)
            runlen = (j if j >= 0 else n) - i
            append(nums[runlen] if runlen < 256
                   else str(runlen).encode())
            append(parts[idx])
            idx += 1
            pos = i + runlen
    return b"".join(out)


def _encode(data, adaptive_ok=True):
    n = len(data)
    x = int.from_bytes(data, "little")
    y = x ^ (x << 8)
    ones = int.from_bytes(b"\x01" * n, "little")
    # Lane i of y is 0 iff data[i] == data[i-1] (lane 0 holds data[0],
    # a letter, so it never reads as a repeat).  Adding 0x7f per lane
    # sets the lane's high bit iff the lane was nonzero (lanes of y
    # are < 32 past lane 0, and lane 0 stays < 256, so no lane ever
    # carries into its neighbour); inverting and shifting brings the
    # "is a repeat" bit down to bit 0 of each lane.
    e = (~(y + ones * 0x7F) >> 7) & ones
    start = ones ^ e
    # cur lane i: run at i has length >= 2; each step raises the
    # threshold by one.  extra sums the indicators: min(length,10)-1.
    cur = e >> 8
    extra = cur
    for _ in range(8):
        cur &= cur >> 8
        extra += cur
    # cur now marks runs of length >= 10.
    marker_int = start & cur
    adaptive = False
    if adaptive_ok and marker_int and n > 65536:
        # Sample density of long runs decides the cheaper finish.
        sample = _encode(data[:16384], adaptive_ok=False)
        adaptive = sample.count(b":") > 182
    if adaptive:
        for _ in range(8):
            cur &= cur >> 8
            extra += cur
        # extra caps at 17; cur marks runs of length >= 18.
        marker_int = start & cur
    # Expand start lanes 0/1 to 0x00/0xff: start holds only 0 or 1
    # in each byte lane, so start * 255 puts digit 255 in exactly
    # the start lanes (255 * 256**i fills lane i alone, and base-256
    # digits below 256 never carry into a neighbour).  One
    # small-int multiply replaces three shift/or passes over the
    # whole bigint.
    ff = start * 255
    out = bytearray(2 * n)
    out[::2] = (x & ff).to_bytes(n, "little")
    out[1::2] = ((extra + ones) & ff).to_bytes(n, "little")
    res = bytes(out.translate(_TABLE, delete=b"\x00"))
    if adaptive:
        if b"C" in res:
            res = _fixup(res, marker_int, start, data, b"C")
        for marker_b, digits in _REPL:
            res = res.replace(marker_b, digits)
    elif marker_int:
        res = _fixup(res, marker_int, start, data, b":")
    return res


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(in_dir)[0]
    with open(in_dir + "/" + name, "rb") as f:
        data = f.read().rstrip(b"\r\n")
    n = len(data)
    if n < 2:
        res = data + b"1" if n else b""
    elif (data[:64] == data[:1] * 64 and data[-64:] == data[:1] * 64
          and data.count(data[:1]) == n):
        res = data[:1] + str(n).encode()
    else:
        res = _encode(data)
    stem = name[:-3] if name.endswith(".in") else name
    with open(out_dir + "/" + stem + ".out", "wb") as f:
        f.write(res + b"\n")


main()
