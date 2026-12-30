"""Render .NET XML documentation with matching declarations from binding sources."""

import argparse
import re
import textwrap
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALIASES = {
    "Byte": "byte",
    "SByte": "sbyte",
    "Int16": "short",
    "UInt16": "ushort",
    "Int32": "int",
    "UInt32": "uint",
    "UIntPtr": "nuint",
    "IntPtr": "nint",
    "Int64": "long",
    "UInt64": "ulong",
    "Single": "float",
    "Double": "double",
    "Boolean": "bool",
    "String": "string",
}
INTRO = """# .NET API reference

Import the `ChunkProcessing` namespace and use `Native` for synchronous
numerical operations. The [API guide](../API.md) introduces the design and
provides examples. This reference describes v0.2.0 in development, including
the separate TIFF, Zarr and HDF5 packages.

For pooled buffers, pass a span over the active elements. Keep inputs unchanged
and keep output and scratch spans disjoint until the call returns. `Shape3`
uses depth, height, width order, with X contiguous. Plane descriptors refer to
managed byte arrays, so their offsets and lengths are measured in bytes. Typed
span lengths are measured in elements. The [binding contract](../../spec/bindings.md)
describes supported types, required coverage and error handling.

Overloads that share a contract are documented together. Check each declaration
for its return type and optional arguments. Generic constraints describe the
managed representation, and each operation specifies its supported numeric types.

If `Native.IsAvailable` is false, inspect `Native.UnavailableReason` before
calling a numerical method. Invalid spans, kernels and overlapping buffers can
raise `ArgumentException`. Discard partial results after an execution failure,
including accumulators after overflow. Dispose readers, writers and FFT plans
when they are no longer needed.
"""


def prose(node):
    return " ".join("".join(node.itertext()).split())


def describe(member):
    lines = []
    for tag in ("summary", "remarks", "typeparam", "param", "returns", "exception"):
        for node in member.findall(tag):
            name = node.get("name") or node.get("cref")
            if name:
                lines.append(f"- `{name}` — {prose(node)}")
            else:
                lines.extend(
                    [("**Returns** " if tag == "returns" else "") + prose(node), ""]
                )
        if lines and lines[-1]:
            lines.append("")
    for example in member.findall("example/code"):
        code = textwrap.dedent(example.text).strip()
        lines += ["```csharp", code, "```", ""]
    return tuple(lines)


def cs_type(value):
    value = (
        value.replace("System.", "")
        .replace("ChunkProcessing.", "")
        .replace("``0", "T")
        .replace("``1", "K")
    )
    value = value.replace("{", "<").replace("}", ">").rstrip("@")
    value = re.sub(r"\b\w+\b", lambda m: ALIASES.get(m[0], m[0]), value)
    return re.sub(r"Nullable<(\w+)>", r"\1?", value)


def declarations():
    # Keep C# defaults, parameter modifiers, return types and generic constraints.
    result = defaultdict(set)
    pattern = re.compile(
        r"^ {0,4}public (?:static )?(?:(?:readonly )?record struct |(?:\([^\n()]+\)|[\w?<>\[\].]+) )?(\w+)(?:<[\w, ]+>)?\(([^()]*)\)((?:\s+where \w+ : unmanaged)*)",
        re.MULTILINE,
    )
    for path in sorted((ROOT / "bindings/dotnet").glob("*.cs")):
        text = path.read_text(encoding="utf-8")
        for alias, span in re.findall(
            r"^using (\w+) = System\.(.+);$", text, re.MULTILINE
        ):
            text = re.sub(r"\b" + alias + r"\b", span, text)
        owners = list(
            re.finditer(
                r"^public [^\n]*?\b(?:class|struct|enum) (\w+)", text, re.MULTILINE
            )
        )
        for match in pattern.finditer(text):
            owner = next(
                (m[1] for m in reversed(owners) if m.start() <= match.start()), None
            )
            name, arguments, _ = match.groups()
            params = []
            for item in arguments.split(",") if arguments.strip() else ():
                parts = item.split("=")[0].split()
                params.append(tuple(parts[-2:]))
            result[owner, name, tuple(params)].add(" ".join(match[0].split()))
    return result


def display_signature(owner, identifier, member, source):
    method, _, args = identifier.partition("(")
    args = args.rstrip(")").split(",") if args else []
    params = [p.attrib["name"] for p in member.findall("param")]
    key = (owner, method, tuple(zip(map(cs_type, args), params, strict=True)))
    matches = source[key]
    if len(matches) != 1:
        raise ValueError(f"No unique source declaration for {key}: {matches}")
    sig = next(iter(matches)).replace("( ", "(")
    if len(sig) > 105:
        start, _, rest = sig.rpartition("(")
        args, _, end = rest.partition(")")
        sig = start + "(\n    " + args.replace(", ", ",\n    ") + ")" + end
    return sig


def generate(xml):
    members = ET.parse(xml).findall("./members/member")
    source = declarations()
    types = {}
    methods = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    fields = defaultdict(list)
    for member in members:
        kind, identifier = member.attrib["name"].split(":ChunkProcessing.")
        owner, _, name = identifier.partition(".")
        if kind == "T":
            types[owner] = member
        elif kind == "M":
            summary = member.find("summary")
            if summary is None or not prose(summary):
                raise ValueError(f"Missing introductory summary for {identifier}")
            name = re.sub(r"``\d+(?=\()", "", name.replace("#ctor", owner))
            sig = display_signature(owner, name, member, source)
            methods[owner][name.split("(")[0]][describe(member)].append(sig)
        else:
            fields[owner].append(f"- `{name}` — {prose(member)}")
    if "Native" not in types or (set(methods) | set(fields)) - set(types):
        raise ValueError("Missing type documentation in assembly XML")
    ordered = sorted(types, key=lambda n: (n != "Native", n))
    lines = [INTRO, "## Contents", ""]
    for owner in ordered:
        lines.append(f"- [{owner}](#{owner.lower()})")
    lines += [""]
    for owner in ordered:
        lines += ["## " + owner, "", prose(types[owner].find("summary")), ""]
        if fields[owner]:
            lines += fields[owner] + [""]
        names = sorted(methods[owner], key=lambda n: (n != owner, n))
        if len(names) > 10:
            for i in range(0, len(names), 5):
                lines += [
                    "- "
                    + " · ".join(
                        f"[{name}](#{owner.lower()}{name.lower()})"
                        for name in names[i : i + 5]
                    )
                ]
            lines += [""]
        for name in names:
            title = owner + "." + name if name != owner else owner + " constructor"
            lines += [f"### `{title}`", ""]
            for documentation, sigs in methods[owner][name].items():
                lines += list(documentation[:2])
                if name in ("CastInto", "StretchInto") and len(sigs) > 8:
                    # Show one real declaration and the exact overload matrix.
                    pairs = defaultdict(list)
                    for sig in sigs:
                        src, dst = re.findall(r"Span<(\w+)> (?:src|dst)", sig)
                        pairs[src].append("`" + dst + "`")
                    lines += [
                        "```csharp",
                        sigs[0],
                        "```",
                        "",
                        "| Source | Available destinations |",
                        "|---|---|",
                    ]
                    lines += [
                        f"| `{src}` | {', '.join(options)} |"
                        for src, options in pairs.items()
                    ]
                    lines += [""]
                elif len(sigs) > 3:
                    lines += [
                        "```csharp",
                        sigs[0],
                        "```",
                        "",
                        f"<details><summary>Show {len(sigs) - 1} other overloads</summary>",
                        "",
                        "```csharp",
                        *sigs[1:],
                        "```",
                        "",
                        "</details>",
                        "",
                    ]
                else:
                    lines += ["```csharp", *sigs, "```", ""]
                lines += list(documentation[2:])
    return "\n".join(lines).rstrip() + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml", type=Path, help="Path to the built ChunkProcessing.xml")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    file = ROOT / "docs/reference/dotnet.md"
    result = generate(args.xml)
    if args.check:
        if result != file.read_text(encoding="utf-8"):
            raise SystemExit("Regenerate docs/reference/dotnet.md")
    else:
        file.write_text(result, encoding="utf-8")
