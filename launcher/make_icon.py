"""Write the N0A icon (#B0C4DE -> #BECCFF gradient tile with three white pixels)."""
import struct
import sys

import numpy as np


def tile(n):
    y, x = np.mgrid[0:n, 0:n] / (n - 1)
    t = (x + y) / 2
    c1, c2 = np.array([0xB0, 0xC4, 0xDE]), np.array([0xBE, 0xCC, 0xFF])
    rgb = c1 + (c2 - c1) * t[..., None]
    a = np.full((n, n), 255.0)
    r = n * 0.22                                   # rounded corners
    for cy, cx in ((r, r), (r, n - 1 - r), (n - 1 - r, r), (n - 1 - r, n - 1 - r)):
        yy, xx = np.mgrid[0:n, 0:n]
        corner = ((yy < r) if cy == r else (yy > n - 1 - r)) & ((xx < r) if cx == r else (xx > n - 1 - r))
        d = np.hypot(yy - cy, xx - cx)
        a[corner] = np.clip((r - d[corner] + 0.5) * 255, 0, 255)
    w, h = n * 0.16, n * 0.26                      # three white "pixels"
    for i, op in enumerate((1.0, 0.8, 0.6)):
        x0 = n * 0.2 + i * n * 0.21
        y0 = (n - h) / 2
        m = (np.mgrid[0:n, 0:n][1] >= x0) & (np.mgrid[0:n, 0:n][1] < x0 + w) & \
            (np.mgrid[0:n, 0:n][0] >= y0) & (np.mgrid[0:n, 0:n][0] < y0 + h)
        rgb[m] = rgb[m] * (1 - op) + 255 * op
    img = np.dstack([rgb, a]).astype(np.uint8)
    bgra = img[::-1, :, [2, 1, 0, 3]].tobytes()    # bottom-up BGRA
    header = struct.pack("<IiiHHIIiiII", 40, n, n * 2, 1, 32, 0, len(bgra), 0, 0, 0, 0)
    mask = b"\x00" * (((n + 31) // 32) * 4 * n)
    return header + bgra + mask


sizes = [16, 32, 48, 64, 256]
blobs = [tile(s) for s in sizes]
out = struct.pack("<HHH", 0, 1, len(sizes))
off = 6 + 16 * len(sizes)
for s, b in zip(sizes, blobs):
    out += struct.pack("<BBBBHHII", s % 256, s % 256, 0, 0, 1, 32, len(b), off)
    off += len(b)
open(sys.argv[1], "wb").write(out + b"".join(blobs))
