"""Run one fresh process per layout and size on macOS or Linux."""

import argparse
import os
import subprocess
import sys


def run(dll, mode, n):
    with subprocess.Popen(
        ["dotnet", dll, mode, str(n)], stdout=subprocess.PIPE, text=True,
        env=dict(os.environ, DOTNET_TieredCompilation=os.getenv("DOTNET_TieredCompilation", "0")),
    ) as process:
        lines = list(process.stdout)
        _, status, usage = os.wait4(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)
        if process.returncode or len(lines) != 5:
            raise RuntimeError(f"Failed {mode} at {n}")
    rss = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    for line in lines[1:]:
        print(f"{line.strip()},{rss}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("dll")
    parser.add_argument("sizes", type=int, nargs="+")
    args = parser.parse_args()
    print(
        "side,batch,round,forward_ms,inverse_ms,managed_bytes,scratch_bytes,table_bytes,peak_rss_bytes"
    )
    for size in args.sizes:
        for layout in ("batch", "planes") if args.reverse else ("planes", "batch"):
            run(args.dll, layout, size)
