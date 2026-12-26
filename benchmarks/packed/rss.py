"""Measure one live stream per child, separate from the resident timing fixtures."""
import os
import sys

binary = "benchmarks/target/release/cp-packed"
print("filter,radius,repeat,route,peak_bytes")
for op, radius in [("Dilate", 1), ("Open", 3), ("Close", 5)]:
    for rep in range(5):
        expected = None
        for route in ["bytes", "convert"][::(-1)**rep]:
            read, write = os.pipe()
            pid = os.posix_spawn(binary, [binary, "--rss", op, route], os.environ,
                                 file_actions=[(os.POSIX_SPAWN_DUP2, write, 1)])
            os.close(write)
            with os.fdopen(read, "rb") as f:
                result = f.read()
            _, status, usage = os.wait4(pid, 0)
            assert status == 0 and len(result) == 32 * 1024**2
            assert expected is None or expected == result
            expected = result
            peak = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
            print(op, radius, rep, route, peak, sep=",")
