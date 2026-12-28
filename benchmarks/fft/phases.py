"""Single-worker FFT stage comparison with the pinned pre-change gather."""

import subprocess
import sys
from pathlib import Path

from axes import compile_probe
from controls import power


def slabs(out, integrated):
    import os

    cases = [
        (256, 256 * 129, 1),
        (512, 512 * 257, 1),
        (512, 4099, 17),
        (1024, 4099, 1),
        (65, 1031, 7),
    ]
    checks = [
        (128, 65, 128),
        (256, 129, 256),
        (512, 257, 512),
        (1024, 513, 1024),
        (2048, 1025, 2048),
    ]
    if integrated:
        cases += [(64, 4099, 1), (128, 4099, 1), (512, 4099, 512)]
        checks = []
    with (out / "slabs.csv").open("x") as f:
        print(
            "launch,order,peak_bytes,method,length,width,block_depth,visit,forward_ns,inverse_ns,scratch_bytes,roundtrip_l2",
            file=f,
        )
        for rep in range(3):
            for case in cases + checks:
                methods = (
                    ["original", "grouped"] if case in cases else ["copy", "fused"]
                )
                if integrated:
                    methods = ["grouped", "integrated"]
                if rep % 2:
                    methods.reverse()
                for order, method in enumerate(methods):
                    power(out)
                    with subprocess.Popen(
                        [out / "slabs", method, *map(str, case)],
                        stdout=subprocess.PIPE,
                        text=True,
                    ) as proc:
                        lines = proc.stdout.readlines()
                        _, status, rusage = os.wait4(proc.pid, 0)
                        proc.returncode = os.waitstatus_to_exitcode(status)
                        if proc.returncode or len(lines) != 5:
                            raise RuntimeError(f"Slab failure {case} {method}")
                    for row in lines:
                        print(
                            rep, order, rusage.ru_maxrss, row.strip(), sep=",", file=f
                        )
                    f.flush()
                    power(out)
            print("Verified slab launch", rep, flush=True)


def run(build, out, *sizes):
    out.mkdir()
    engine = Path("crates/chunkprocessing-fft/src")
    for src in (
        Path(__file__).with_name("lanes.rs"),
        engine / "radix4.rs",
        engine / "portable.rs",
    ):
        (out / src.name).write_text(src.read_text())
    if sizes in (("slabs",), ("integrated",)):
        compile_probe(build, out, "slabs")
        slabs(out, sizes == ("integrated",))
        return
    portable = sizes[:1] == ("--portable",)
    if portable:
        sizes = sizes[1:]
    compile_probe(build, out, "phases", portable=portable)
    with (out / "phases.csv").open("x") as f, (out / "dft.log").open("x") as checks:
        print(
            "side,launch,visit,order,method,x_ns,y_ns,z_ns,forward_ns,copy_ns,iz_ns,iy_ns,ix_ns,inverse_ns,scratch_bytes,extra_plan_bytes,forward_l2,roundtrip_l2",
            file=f,
            flush=True,
        )
        for rep in range(1 if sizes else 3):
            power(out)
            subprocess.run(
                [
                    out / "phases",
                    str(rep),
                    "2" if sizes else "5",
                    *(sizes or ["256", "512"]),
                ],
                check=True,
                stdout=f,
                stderr=checks,
            )
            power(out)
            print("Verified launch", rep, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
