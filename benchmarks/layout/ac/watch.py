"""Log only power source and battery percentage during the serial campaign."""

import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

here = Path(__file__).resolve().parent
log = here / "power.csv"
with log.open("a") as f:
    if not f.tell():
        print("utc,source,charge_pct", file=f)
    while True:
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        status = subprocess.check_output(["pmset", "-g", "batt"], text=True)
        source = re.search("drawing from '([^']+)'", status)
        charge = re.search(r"(\d+)%", status)
        print(
            stamp,
            source[1] if source else "unknown",
            charge[1] if charge else "",
            sep=",",
            file=f,
            flush=True,
        )
        if (here / "stop").exists():
            break
        time.sleep(30)
