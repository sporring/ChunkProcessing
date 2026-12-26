"""Run from the repository root after build.sh on Apple Silicon."""
import datetime
import os
from pathlib import Path
import subprocess as sp
import sys

work = Path("target/stack-regressions").resolve()
dest = work / sys.argv[1]
dest.mkdir()
env = dict(os.environ, DOTNET_CLI_TELEMETRY_OPTOUT="1")
if "--tiered" in sys.argv:
    sys.argv.remove("--tiered")
    env.pop("DOTNET_TieredCompilation", None)
else:
    env["DOTNET_TieredCompilation"] = "0"
log = (dest / "host.txt").open("w")


def capture(*args):
    return sp.check_output(args, text=True).strip()


def power():
    battery = capture("pmset", "-g", "batt").splitlines()[0]
    mode = [s.strip() for s in capture("pmset", "-g", "custom").split("AC Power")[-1].splitlines()
            if "lowpowermode" in s]
    print(datetime.datetime.now().astimezone().isoformat(), battery, mode, file=log, flush=True)
    if "AC Power" not in battery or not mode or not mode[-1].endswith("0"):
        raise RuntimeError("AC and Low Power Mode off required")


print("TieredCompilation", env.get("DOTNET_TieredCompilation", "default"), file=log)
print(capture("sw_vers"), capture("uname", "-m"), capture("rustc", "-Vv"),
      capture("dotnet", "--version"), sep="\n", file=log)
for rev in ("v0.1.0", "HEAD"):
    print(rev, (work/rev/"revision").read_text().strip(), file=log)
power()
three = "--three" in sys.argv
if three:
    sys.argv.remove("--three")
versions = sys.argv[2:] or ["v0.1.0", "HEAD"]
with (dest / "observations.csv").open("w") as out:
    if versions[0] in ("components", "binding"):
        print("pair,version,width,case,visit,stage,ns,allocated", file=out)
    else:
        print("pair,version,bytes,k,access,visit,ticks,frequency,managed_bytes", file=out)
    for pair in range(6):
        for v in (versions[::-1] if pair % 2 else versions):
            if v == "components":
                cmd = [work / "slabs", str(pair)]
            elif v == "binding":
                cmd = ["dotnet", work/"managed/bin/Binding/release/Binding.dll", str(pair)]
            elif v == "fsharp":
                cmd = ["dotnet", work/"fsharp/bin/Release/net10.0/Local.dll", str(pair)]
            else:
                cmd = ["dotnet", work/v/"bin/probe/Probe.dll", str(pair)]
            if three:
                cmd.append("three")
            print(pair, v, flush=True)
            result = sp.run(cmd, capture_output=True, text=True, env=env)
            print(pair, v, result.stderr.replace(str(work), "."), file=log, flush=True)
            result.check_returncode()
            lines = result.stdout.splitlines()
            if len(lines) != {"components": 90, "fsharp": 72, "binding": 72}.get(v, 27 if three else 198):
                raise ValueError(f"incomplete {pair} {v}")
            for line in lines:
                print(pair, v, line, sep=",", file=out)
            out.flush()
            power()
