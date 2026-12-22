"""Generate independent masks and six-neighbour flood fills from the median inputs."""

import struct
from collections import deque
from pathlib import Path

D, H, W = 32, 128, 128
N = D * H * W


def reference(name, level):
    a = Path(name + ".raw").read_bytes()
    mask = bytes(v > level for (v,) in struct.iter_unpack("<f", a))
    assert len(mask) == N
    Path(name + ".mask").write_bytes(mask)
    labels = [0] * N
    count = 0
    queue = deque()
    for i, active in enumerate(mask):
        if not active or labels[i]:
            continue
        count += 1
        labels[i] = count
        queue.append(i)
        while queue:
            p = queue.popleft()
            for stride, length in [(1, W), (W, H), (W * H, D)]:
                q = p // stride % length
                for j, inside in [(p - stride, q > 0), (p + stride, q + 1 < length)]:
                    if inside and mask[j] and not labels[j]:
                        labels[j] = count
                        queue.append(j)
    Path(name + ".labels").write_bytes(struct.pack(f"<{N}i", *labels))
    print(name, sum(mask), count)


reference("ramp", 127.0)
reference("uniform", 0.125)
