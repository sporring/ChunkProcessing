"""Run one .NET configuration and record child peak RSS on Unix."""

import json
import os
import resource
import subprocess
import sys

env = os.environ.copy()
env.setdefault("DOTNET_TieredCompilation", "0")
lines = subprocess.check_output(["dotnet", *sys.argv[1:]], text=True, env=env)
peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
for line in lines.splitlines():
    row = json.loads(line)
    row["peak"] = peak * (1 if sys.platform == "darwin" else 1024)
    print(json.dumps(row))
