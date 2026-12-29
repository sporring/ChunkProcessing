"""Render the public module pages and inherent methods of an FFT-enabled rustdoc build."""

import argparse
import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INTRO = """# Rust API reference

ChunkProcessing operates on borrowed image data. Use `View` for a complete
input image and `ViewMut` for its destination. When a neighborhood spans
independent allocations, use `Window`, `PlaneWindow` or `BinaryPlaneWindow`
and provide the required neighboring samples. The destination identifies
the region to write.
The caller controls buffer lifetimes and schedules each synchronous call.

This reference describes the v0.2.0 development crate with the `fft` feature
enabled. Entries are grouped by module, with methods listed under their types.
Paths start at `chunkprocessing::`, and common operations also have shorter
crate-root imports. The [API guide](../API.md) introduces the design with
worked examples. The [operation specifications](../../spec/README.md) give
further numerical details.

Rust examples use `?` to propagate errors to the enclosing function.
For operations returning `ImageError`, that function can return
`Result<(), chunkprocessing::ImageError>`. To combine image, morphology
and convolution errors, use `Result<(), Box<dyn std::error::Error>>` or
your own error type. The [API guide](../API.md#rust-modules) explains
how to use these examples.

To browse searchable rustdoc, including trait implementations and source links,
run `cargo doc --locked --no-deps -p chunkprocessing --features fft` and open
`target/doc/chunkprocessing/index.html`.
"""


def plain(fragment):
    # The notable-traits tooltip and section anchors are UI, not part of the signature.
    fragment = re.sub(r'<a class="doc-anchor".*?</a>', "", fragment)
    fragment = fragment.replace('<div class="where">', "\n")
    return html.unescape(re.sub(r"<[^>]+>", "", fragment)).replace(" ⓘ", "").strip()


def content(fragment):
    """Render the paragraphs, lists and runnable examples in one rustdoc block."""
    _, marker, body = fragment.partition('<div class="docblock">')
    if not marker:
        return []
    body = body.split("</details>", 1)[0].split("</section>", 1)[0]
    body = body.split('<h2 id="implementations"', 1)[0]
    lines = []
    for tag, text in re.findall(
        r"<(p|li|pre|h[1-6])(?: [^>]*)?>(.*?)</\1>", body, re.DOTALL
    ):
        if tag == "pre":
            if lines and lines[-1]:
                lines.append("")
            lines += ["```rust", plain(text), "```", ""]
            continue
        text = re.sub(
            r'<a [^>]*title="[^"]*chunkprocessing::[^"]*">([^<]+)</a>', r"`\1`", text
        )
        text = plain(re.sub(r"</?code>", "`", text))
        text = " ".join(text.split())
        if tag == "li":
            lines.append("- " + text)
        else:
            if lines and lines[-1]:
                lines.append("")
            lines += [text if tag == "p" else f"**{text}**", ""]
    if lines and lines[-1]:
        lines.append("")
    return lines


def item(path, prefix):
    kind, name, _ = path.name.split(".")
    page = path.read_text(encoding="utf-8")
    match = re.search(
        r'<pre class="rust item-decl"><code>(.*?)</code></pre>', page, re.DOTALL
    )
    if not match:
        raise ValueError(f"Cannot read rustdoc declaration in {path}")
    decl = plain(match[1]).replace("]pub ", "]\npub ")
    title = prefix + name + ("!" if kind == "macro" else "")
    lines = [f"### `{title}`", "", "```rust", decl, "```", ""]
    if kind == "struct" and name == "Complex":
        # Link to the shared external type's methods instead of duplicating them.
        return lines + [
            "The real and imaginary components are `re` and `im`. "
            "Use `Complex::new(re, im)` or the precision aliases `Complex32` and `Complex64`. "
            "See [num-complex](https://docs.rs/num-complex/0.4.6/num_complex/struct.Complex.html) for methods.",
            "",
        ]
    # Stop before blanket, auto and trait implementations. Their methods are
    # documented in rustdoc and would repeat for nearly every public type.
    body = re.split(
        r'<h2 id="(?:trait-implementations|synthetic-implementations|implementors|dyn-compatibility)"',
        page[match.end() :],
    )[0]
    parts = re.split(
        r'<(?:span|section) id="(method|tymethod|structfield|variant|associatedconstant|associatedtype)\.([^"]+)"',
        body,
    )
    lines += content(parts[0])
    for tag, field, fragment in zip(parts[1::3], parts[2::3], parts[3::3]):
        docs = content(fragment)
        if tag in ("structfield", "variant"):
            if docs:
                lines += [f"- `{field}` — " + docs[0], *docs[1:-1]]
            continue
        signature = re.search(
            r'<h4 class="code-header">(.*?)</h4>', fragment, re.DOTALL
        )
        if not signature:
            raise ValueError(f"Cannot read {title}::{field}")
        if lines[-1]:
            lines.append("")
        lines += [
            f"#### `{name}::{field}`",
            "",
            "```rust",
            plain(signature[1]),
            "```",
            "",
            *docs,
        ]
    if lines[-1]:
        lines.append("")
    return lines


def generate(folder):
    root = (folder / "index.html").read_text(encoding="utf-8")
    modules = sorted(set(re.findall(r'href="(\w+)/index\.html"', root)))
    if "types" not in modules or not (folder / "fft/struct.Plan.html").exists():
        raise ValueError("Build rustdoc with the fft feature first")
    lines = [INTRO, "## Contents", "", "- [Crate root](#crate-root)"]
    for module in modules:
        lines.append(f"- [{module}](#{module})")
    lines += [""]
    for module in ["", *modules]:
        directory = folder / module
        page = (directory / "index.html").read_text(encoding="utf-8")
        lines += ["## " + (module or "Crate root"), ""]
        links = set(
            re.findall(
                r'href="((?:fn|enum|type|trait|struct|constant|macro)\.\w+\.html)"',
                page,
            )
        )
        if not links:
            raise ValueError(f"No public items in {directory}")
        names = sorted(links, key=lambda s: s.split(".")[1].lower())
        if module:
            for i in range(0, len(names), 4):
                group = [n.split(".")[1] for n in names[i : i + 4]]
                lines += [
                    "- "
                    + " · ".join(f"[{name}](#{module}{name.lower()})" for name in group)
                ]
            lines += [""]
        for filename in names:
            lines += item(directory / filename, module + "::" if module else "")
    result = "\n".join(lines).rstrip() + "\n"
    if "#### `Plan::forward_real_into`" not in result or "**Arguments**" not in result:
        raise ValueError("Check the rustdoc HTML format and enabled features")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, nargs="?", default=ROOT / "target/doc/chunkprocessing"
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    file = ROOT / "docs/reference/rust.md"
    result = generate(args.folder)
    if args.check:
        if result != file.read_text(encoding="utf-8"):
            raise SystemExit("Regenerate docs/reference/rust.md")
    else:
        file.write_text(result, encoding="utf-8")
