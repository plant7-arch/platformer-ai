#!/usr/bin/env python3
"""Inject weights from params.msgpack into a built HTML file (Python 3 stdlib only, zero deps)."""
import base64
import math
import re
import struct
import sys
from pathlib import Path


class MsgpackDecoder:
    def __init__(self, data: bytes):
        self.data, self.pos = data, 0

    def read(self, n: int) -> bytes:
        out = self.data[self.pos:self.pos + n]
        self.pos += n
        return out

    def decode(self):
        b = self.read(1)[0]
        if b <= 0x7f: return b
        if 0x80 <= b <= 0x8f: return {self.decode(): self.decode() for _ in range(b & 0x0f)}
        if 0x90 <= b <= 0x9f: return [self.decode() for _ in range(b & 0x0f)]
        if 0xa0 <= b <= 0xbf: return self.read(b & 0x1f).decode("utf-8", "replace")
        if b == 0xc0: return None
        if b == 0xc2: return False
        if b == 0xc3: return True
        if b == 0xc4: return self.read(self.read(1)[0])
        if b == 0xc5: return self.read(struct.unpack(">H", self.read(2))[0])
        if b == 0xc6: return self.read(struct.unpack(">I", self.read(4))[0])
        if b == 0xc7: n = self.read(1)[0]; t = struct.unpack(">b", self.read(1))[0]; return ("ext", t, self.read(n))
        if b == 0xc8: n = struct.unpack(">H", self.read(2))[0]; t = struct.unpack(">b", self.read(1))[0]; return ("ext", t, self.read(n))
        if b == 0xc9: n = struct.unpack(">I", self.read(4))[0]; t = struct.unpack(">b", self.read(1))[0]; return ("ext", t, self.read(n))
        if b == 0xca: return struct.unpack(">f", self.read(4))[0]
        if b == 0xcb: return struct.unpack(">d", self.read(8))[0]
        if b == 0xcc: return self.read(1)[0]
        if b == 0xcd: return struct.unpack(">H", self.read(2))[0]
        if b == 0xce: return struct.unpack(">I", self.read(4))[0]
        if b == 0xcf: return struct.unpack(">Q", self.read(8))[0]
        if b == 0xd0: return struct.unpack(">b", self.read(1))[0]
        if b == 0xd1: return struct.unpack(">h", self.read(2))[0]
        if b == 0xd2: return struct.unpack(">i", self.read(4))[0]
        if b == 0xd3: return struct.unpack(">q", self.read(8))[0]
        if b == 0xd9: return self.read(self.read(1)[0]).decode("utf-8", "replace")
        if b == 0xda: return self.read(struct.unpack(">H", self.read(2))[0]).decode("utf-8", "replace")
        if b == 0xdb: return self.read(struct.unpack(">I", self.read(4))[0]).decode("utf-8", "replace")
        if b == 0xdc: return [self.decode() for _ in range(struct.unpack(">H", self.read(2))[0])]
        if b == 0xdd: return [self.decode() for _ in range(struct.unpack(">I", self.read(4))[0])]
        if b == 0xde: return {self.decode(): self.decode() for _ in range(struct.unpack(">H", self.read(2))[0])}
        if b == 0xdf: return {self.decode(): self.decode() for _ in range(struct.unpack(">I", self.read(4))[0])}
        if b >= 0xe0: return b - 256
        raise ValueError(f"Unknown msgpack byte {hex(b)}")


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/pretrained/params.msgpack")
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("web/index.html")
    obj = MsgpackDecoder(src.read_bytes()).decode()["params"]
    order = [
        ("Dense_0", "kernel"), ("Dense_0", "bias"),
        ("Dense_1", "kernel"), ("Dense_1", "bias"),
        ("Dense_2", "kernel"), ("Dense_2", "bias"),
        ("Dense_3", "kernel"), ("Dense_3", "bias"),
        ("Dense_4", "kernel"), ("Dense_4", "bias"),
        ("Dense_5", "kernel"), ("Dense_5", "bias"),
    ]
    parts = []
    for layer, key in order:
        shape, dtype, buf = MsgpackDecoder(obj[layer][key][2]).decode()
        n = math.prod(shape)
        fmt = "<" + str(n) + ("f" if "32" in dtype else "d")
        vals = struct.unpack(fmt, buf)
        parts.append(struct.pack(f"<{n}e", *vals))
    b64 = base64.b64encode(b"".join(parts)).decode("ascii")
    html = dst.read_text()
    new_html, n = re.subn(r'const POLICY_F16_B64 = "[^"]+";', f'const POLICY_F16_B64 = "{b64}";', html, count=1)
    assert n == 1, f"Could not find POLICY_F16_B64 in {dst}"
    dst.write_text(new_html)
    print(f"Updated {dst} with weights from {src} ({len(b64) // 1024} KB base64)")


if __name__ == "__main__":
    main()
