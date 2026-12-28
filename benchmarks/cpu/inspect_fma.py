"""Read existing CPU probe executables without rebuilding or running them."""

import hashlib
import json
import re
import subprocess
import sys


def axis_symbol(line):
    return "with_fma" in line and "fused" in line and "axis" in line


def disassemble(exe):
    def run(*cmd):
        print(f"Running {cmd[0]} on {exe}", file=sys.stderr, flush=True)
        try:
            return subprocess.check_output([*cmd, exe], text=True, timeout=30)
        except subprocess.TimeoutExpired as error:
            raise ValueError(
                f"{cmd[0]} timed out after {error.timeout} seconds"
            ) from error

    if sys.platform == "darwin":
        # Older otool-classic may spend minutes symbolizing the entire executable.
        symbols = [
            line.split()[-1] for line in run("nm").splitlines() if axis_symbol(line)
        ]
        if len(symbols) != 1:
            raise ValueError(f"Expected one fused axis symbol, found {len(symbols)}")
        return run("objdump", "-d", f"--disassemble-symbols={symbols[0]}")
    return run("objdump", "-d")


def vector_loops(lines):
    """Infer taps and pixels from straight-line AVX Float32 FMA/store blocks."""
    active = False
    fmas = stores = 0
    for line in lines:
        if line.rstrip().endswith(":"):
            active = axis_symbol(line)
            fmas = stores = 0
        elif active:
            if re.search(r"\bvfmadd\d+ps\s+.*%ymm", line):
                fmas += 1
            # LLVM uses either a scaled index or a moving output pointer.
            if re.search(r"\bvmov[ua]ps\s+%ymm\d+,\s*[^()]*\(%r(?!sp\)|bp\))", line):
                stores += 1
            if re.search(r"\bj\w+\s+", line):
                # Exclude straight-line group setup and forward exits.
                jump = re.match(
                    r"\s*([0-9a-f]+):?.*?\bj\w+\s+(?:0x)?([0-9a-f]+)\b", line
                )
                if (
                    jump
                    and int(jump[2], 16) < int(jump[1], 16)
                    and stores
                    and fmas in (3 * stores, 5 * stores)
                ):
                    yield fmas // stores, 8 * stores
                fmas = stores = 0


def loop_widths(loops):
    """Keep distinct ordinary and grouped five-tap loops in width-selected builds."""
    if sorted(taps for taps, _ in loops) == [3, 5]:
        return dict(loops)
    if sorted(loops) == [(3, 32), (5, 16), (5, 32)]:
        return {3: 32, 5: [16, 32]}
    raise ValueError(f"Unrecognized or ambiguous loops {loops}")


def inspect_binary(exe, expected):
    if hashlib.sha256(exe.read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"{exe} differs from the measured executable")
    loops = list(vector_loops(disassemble(exe).splitlines()))
    return loop_widths(loops)


def inspect_pair(directory, target):
    host = json.loads((directory / "host.json").read_text(encoding="utf-8"))
    results = {}
    for profile in ("shipping", "image_trial"):
        exe = target / profile / host["triple"] / "release" / "cp-cpu"
        results[profile] = inspect_binary(
            exe, host["profiles"][profile]["binary_sha256"]
        )
    return results


if __name__ == "__main__":
    from probe import ROOT, TARGET

    os_name = {"darwin": "macos", "linux": "linux"}.get(sys.platform)
    if not os_name:
        sys.exit("Use the Intel Mac or Linux EPYC host.")
    runs = list(
        (ROOT / "benchmarks/results/cpu").glob(f"{os_name}-*-afa8734/*/host.json")
    )
    if len(runs) != 1:
        sys.exit("Expected one archived afa8734 run for this OS.")
    try:
        results = inspect_pair(runs[0].parent, TARGET)
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Inspection inconclusive. {error}")
    print(
        f"Both binaries match {runs[0].parent.parent.name}. Inferred pixels per iteration"
    )
    for profile, loops in results.items():
        print(f"{profile:12}  three taps {loops[3]}  five taps {loops[5]}")
