"""Load-order control for the 3fc118f native axis comparison."""

import csv
import itertools
import json
import re
import struct
import subprocess
import sys
from pathlib import Path

import inspect_fma
import isolate
import native
import probe


def load_order(launch):
    block, rotation = divmod(launch - 1, 4)
    return tuple(native.order(block + 1, rotation))


def cases(quick):
    return {
        k
        for k in native.cases(quick)
        if k[0].startswith("axis") and (quick or k[2] >= 512)
    }


def matches(paths, profiles):
    return len(paths) == len(native.PROFILES) and all(
        path.is_file() and isolate.digest(path) == profiles[name]["binary_sha256"]
        for name, path in zip(native.PROFILES, paths)
    )


def libraries(info, target):
    """Only reuse a complete set matching an archived run on this OS."""
    suffix = {"darwin": ".dylib", "win32": ".dll", "linux": ".so"}[sys.platform]
    paths = [target / (p + suffix) for p in native.PROFILES]
    info["placement"] = {"source": "fresh build"}
    for record in (probe.ROOT / "benchmarks/results/cpu").glob(
        "*-native-3fc118f/*/host.json"
    ):
        original = json.loads(record.read_text(encoding="utf-8"))
        if original["triple"] != info["triple"] or not matches(
            paths, original["profiles"]
        ):
            continue
        info["profiles"] = original["profiles"]
        info["placement"].update(
            source="archived binaries",
            reference=record.relative_to(probe.ROOT).as_posix(),
        )
        return paths
    print(
        "No matching archived set. Building a separate comparison and preserving the cache.",
        flush=True,
    )
    directory = target.parent / "axis-placement"
    return [native.build(name, info, directory) for name in native.PROFILES]


def candidates(text, base):
    """Recognize the adjacent three/five-tap LLVM loops in the two ordinary builds.

    PE release images usually lack private symbols. Report all candidates,
    never infer the invoked specialization from their order.
    """
    loops = []
    # LLVM increments the pixel index, compares and branches back (short or near).
    tail = rb"[\x48-\x4f]\x83[\xc0-\xc7]([\x10\x20])[\x48-\x4f][\x39\x3b].(?:\x75(.)|\x0f\x85(.{4}))"
    for branch in re.finditer(tail, text, re.DOTALL):
        displacement = int.from_bytes(branch[2] or branch[3], "little", signed=True)
        start = branch.end() + displacement
        if start < 0 or not 64 <= -displacement <= 320:
            continue
        code = text[start : branch.end()]
        # VEX.256.66.0F38.W0 vfmadd132/213/231ps and packed YMM stores.
        fmas = sum(
            code[i] == 0xC4
            and code[i + 1] & 31 == 2
            and code[i + 2] & 0x87 == 5
            and code[i + 3] in (0x98, 0xA8, 0xB8)
            for i in range(len(code) - 3)
        )
        stores = len(
            re.findall(rb"(?:\xc5[\x7c\xfc]|\xc4.\x7c)[\x11\x29]", code, re.DOTALL)
        )
        if stores * 8 != branch[1][0] or fmas not in (3 * stores, 5 * stores):
            continue
        address = base + start
        loops.append(
            (
                fmas // stores,
                {
                    "address": address,
                    "mod64": address % 64,
                    "pixels": 8 * stores,
                    "bytes": code.hex(),
                },
            )
        )
    return [
        {"3": a, "5": b}
        for (t, a), (u, b) in itertools.pairwise(loops)
        if (t, u) == (3, 5) and 0 < b["address"] - a["address"] < 2048
    ]


def pe_text(data):
    pe = struct.unpack_from("<I", data, 60)[0]
    if data[pe : pe + 4] != b"PE\0\0":
        raise ValueError("Invalid PE image")
    sections = struct.unpack_from("<H", data, pe + 6)[0]
    table = pe + 24 + struct.unpack_from("<H", data, pe + 20)[0]
    for i in range(sections):
        pos = table + i * 40
        if data[pos : pos + 8] == b".text\0\0\0":
            address, size, offset = struct.unpack_from("<III", data, pos + 12)
            return data[offset : offset + size], address
    raise ValueError("Missing .text section")


def inspect(path):
    if path.suffix == ".dll":
        return {
            "source": "PE .text candidates, image-relative",
            "pairs": candidates(*pe_text(path.read_bytes())),
        }

    def run(*cmd):
        return subprocess.check_output([*cmd, path], text=True, timeout=30)

    symbols = [s.split() for s in run("nm").splitlines() if s.split()]
    (symbol,) = [
        s[-1]
        for s in symbols
        if inspect_fma.axis_symbol(s[-1]) and "CheckedPlane" in s[-1]
    ]
    (export,) = [
        int(s[0], 16) for s in symbols if s[-1].lstrip("_") == "cp_v1_convolve_axis_f32"
    ]
    option = "--disassemble-symbols=" if sys.platform == "darwin" else "--disassemble="
    asm = run("objdump", "-d", option + symbol)
    parts = re.findall(r"^\s*([0-9a-f]+):\s+((?:[a-f0-9]{2}[ \t])+)", asm, re.MULTILINE)
    if not parts:
        raise ValueError("No instruction bytes")
    base = int(parts[0][0], 16)
    code = bytearray()
    for addr, raw in parts:
        if int(addr, 16) != base + len(code):
            raise ValueError("Incomplete disassembly")
        code.extend(bytes.fromhex(raw))
    return {
        "source": "CheckedPlane fused symbol",
        "export": export,
        "pairs": candidates(code, base),
    }


def inspect_builds(paths, info):
    diagnostics = {}
    for name in ("shipping", "maximum"):
        try:
            result = inspect(paths[native.PROFILES.index(name)])
            if not result["pairs"]:
                raise ValueError("No paired loop signature")
            diagnostics[name] = result
        except (ValueError, OSError, subprocess.SubprocessError, struct.error) as error:
            diagnostics[name] = {"error": str(error)}
            print(f"{name} placement inspection inconclusive. {error}", file=sys.stderr)
    info["placement"]["loops"] = diagnostics


def read_loads(stream, launch, diagnostics):
    loaded = {}
    for expected in load_order(launch):
        tag, index, offset = stream.readline().strip().split(",")
        if (
            tag != "loaded"
            or int(index) != native.PROFILES.index(expected)
            or not 0 <= int(offset) < 2**21
        ):
            raise ValueError("Unexpected library order or address")
        loaded[expected] = int(offset)
    # PE uses the DLL base. On Unix subtract the file's export address
    # from the mapped function address to recover the relocation.
    mapped = {}
    for name, result in diagnostics.items():
        slide = loaded[name] - result.get("export", 0)
        mapped[name] = [
            {tap: (slide + loop["address"]) % (2**21) for tap, loop in pair.items()}
            for pair in result.get("pairs", [])
        ]
    return {
        "load_order": list(loaded),
        "anchor_mod_2MiB": loaded,
        "loops_mod_2MiB": mapped,
    }


def check_reference(info, summary):
    source = info["placement"].get("reference")
    if not source:
        return
    with (probe.ROOT / Path(source).with_name("summary.csv")).open(
        encoding="utf-8"
    ) as file:
        hashes = {
            tuple(row[k] for k in native.KEY): row["fingerprint"]
            for row in csv.DictReader(file)
        }
    for row in summary:
        if hashes[tuple(str(row[k]) for k in native.KEY)] != row["fingerprint"]:
            raise ValueError("Output differs from archived native comparison")


def by_order(rows, launches, samples, required):
    # Remap each quartet to the original timing rotation for native.summarize.
    for index in range(4):
        order = load_order(index + 1)
        subset = [
            dict(row, launch=1 + (row["launch"] - 1) % 4)
            for row in rows
            if load_order(row["launch"]) == order
        ]
        for row in native.summarize(subset, launches // 4, samples, required):
            yield dict(row, load_order="-".join(order))
