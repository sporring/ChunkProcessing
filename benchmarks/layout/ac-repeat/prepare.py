"""Stage published packages and driver copies in the ignored working directory."""

import hashlib
import shutil
import sys
import zipfile
from pathlib import Path

from run import RAW, B, L

WHEEL = "a88278eb5fac412ebf0e93f0b845252a8dd3f503d211f9f92ee1e29ad19d2eab"
NUGET = "6323b1febc0e3ca83085e11c21d30c1a269ee42f7070c68fc9f685ddd3a9a433"
DYLIB = "libchunkprocessing_ffi.dylib"
PYPROBE = """
# Untimed verification of the loaded image.
import ctypes as c
from pathlib import Path
import hashlib, os
lib=c.CDLL(None)
lib._dyld_get_image_name.restype=c.c_char_p
loaded=[Path(lib._dyld_get_image_name(i).decode()).resolve() for i in range(lib._dyld_image_count()) if b'libchunkprocessing_ffi' in lib._dyld_get_image_name(i)]
base=Path(os.environ["PYTHONPATH"]).resolve()/"chunkprocessing"
assert loaded==[base/"libchunkprocessing_ffi.dylib"] and Path(cp.__file__).resolve()==base/"__init__.py"
with open("images.txt","a") as log:
    print(Path(__file__).name,"python/"+str(loaded[0].relative_to(base.parent)),hashlib.sha256(loaded[0].read_bytes()).hexdigest(),file=log)
"""
NETPROBE = """
// Untimed verification of the loaded image and managed reference.
[<DllImport("libSystem.B.dylib")>]
extern uint32 _dyld_image_count()
[<DllImport("libSystem.B.dylib")>]
extern nativeint _dyld_get_image_name(uint32 i)
let loaded = [for i in 0u .. _dyld_image_count()-1u do
                  let path = Marshal.PtrToStringUTF8(_dyld_get_image_name(i))
                  if path.Contains("libchunkprocessing_ffi") then yield Path.GetFullPath(path)]
let managed = Environment.GetEnvironmentVariable("MANAGED")
if loaded <> [Path.Combine(managed,"libchunkprocessing_ffi.dylib")] ||
   typeof<Shape3>.Assembly.Location <> Path.Combine(managed,"ChunkProcessing.dll") then failwithf "unexpected assembly %A %A" loaded typeof<Shape3>.Assembly.Location
let digest = System.Security.Cryptography.SHA256.HashData(File.ReadAllBytes(loaded.Head))
File.AppendAllText("images.txt",__SOURCE_FILE__ + " managed/libchunkprocessing_ffi.dylib " + Convert.ToHexString(digest).ToLowerInvariant() + Environment.NewLine)
"""


def main():
    data = B / "bindings"
    data.mkdir(exist_ok=True)
    wheel, package = map(Path, sys.argv[1:3])
    hashes = []
    for src, expected in [(wheel, WHEEL), (package, NUGET)]:
        assert hashlib.sha256(src.read_bytes()).hexdigest() == expected
        hashes.append(f"{expected}  {src.name}")
    with zipfile.ZipFile(wheel) as z:
        z.extractall(data / "python")
    with zipfile.ZipFile(package) as z:
        (data / "managed").mkdir(exist_ok=True)
        for name in (
            "lib/net10.0/ChunkProcessing.dll",
            "runtimes/osx-arm64/native/" + DYLIB,
        ):
            (data / "managed" / Path(name).name).write_bytes(z.read(name))
    for file in (
        "managed/ChunkProcessing.dll",
        "managed/" + DYLIB,
        "python/chunkprocessing/" + DYLIB,
    ):
        hashes.append(
            f"{hashlib.sha256((data / file).read_bytes()).hexdigest()}  {file}"
        )
    (RAW / "packages.sha256").write_text("\n".join(hashes) + "\n")
    for name in ("arrays.py", "compare_masks.py", "planes.fsx", "compare_masks.fsx"):
        (data / name).write_text(
            (L / name).read_text() + (PYPROBE if name.endswith(".py") else NETPROBE)
        )
    for name in ("masks.py", "compare_matlab.m"):
        shutil.copyfile(L / name, data / name)
    # Keep run_masks.sh order and commands. The wrapper samples power and captures stdout.
    text = (L / "run_masks.sh").read_text()
    lines = []
    for line in text.splitlines():
        if line.startswith(("export DYLD_", "export LD_")):
            continue
        if ' > "mask-' in line:
            case, command = line.split(") ", 1)
            line = (
                case
                + ') python3 -B "$DRIVER" child "mask-$program-$run" '
                + command.split(" > ")[0]
                + " ;;"
            )
        lines.append(line)
    (data / "run_masks.sh").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
