"""Run in this directory. Darwin wait4 reports bytes, Linux KiB."""

import os
import sys

print("depth,route,repeat,active_bytes,peak_bytes")
for d in (16, 128, 1024):
    for rep in range(5):
        for route in ("volume", "stream")[:: (-1) ** rep]:
            pid = os.posix_spawn(
                "./residency", ["residency", route, str(d)], os.environ
            )
            _, status, usage = os.wait4(pid, 0)
            assert status == 0
            peak = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
            active = (2 * d if route == "volume" else 4) * 256**2 * 4
            print(d, route, rep, active, peak, sep=",", flush=True)
