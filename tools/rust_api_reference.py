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
enabled. Each module starts with whole-image operations and shared types.
Follow **Streaming and advanced use** for windows, plane batches, slabs, incremental
operations, reusable plans and workspace sizing. Whole-image calls manage scratch automatically.
For example, [`median_into(src, radius, dst)`](#medianmedian_into) uses the
preferred selection buffer. To reuse storage across calls, supply it to
[`median_with_workspace_into`](#medianmedian_with_workspace_into) immediately
before the destination. Streaming calls retain explicit buffer arguments.

Check how much input each operation needs. For example,
`connected_components_windowed_into` requires the entire image, even when
its planes are stored separately. Use `label_plane_into` to scan one
plane at a time with six-connectivity.

Paths start at `chunkprocessing::`, and common operations also have shorter
crate-root imports. The [API guide](../API.md) introduces the design with
worked examples. The [operation specifications](../../spec/README.md) give
further numerical details.

Numerical operations share `ImageError`. In a function returning
`Result<(), chunkprocessing::ImageError>`, use `?` to propagate failures
from views, morphology, convolution and other numerical calls. The
[API guide](../API.md#rust-modules) shows how to combine them.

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


def check_intro(name, docs):
    if not docs or docs[0].startswith(("**", "- ", "```")):
        raise ValueError(f"Missing introductory paragraph for {name}")


def for_streaming(module, name):
    # Keep basic whole-image calls together even when scratch is mandatory.
    # Group workspace queries, explicit overrides and advanced controls below.
    operation = name.split("::")[-1]
    # These use a complete XY image or landmark set, without a Z window.
    if module in {"registration", "resampling"} and operation in {
        "fit_plane_translation", "distance_plane_into", "matching_plane_distance",
        "register_plane", "register_plane_ransac", "affine_plane_into",
        "euler_plane_into", "resample_plane_into",
    }:
        return False
    if set(operation.split("_")) & {
        "windowed", "plane", "planes", "slab", "slabs", "workspace", "scratch",
        "work", "destructive", "strided", "wide",
    }:
        return True
    if module == "geometry" and (
        name in {"ExtremaBatch", "MeshBatch", "SurfaceFace", "IntersectionBatch"}
        or (operation.endswith("_into") and name != "Draw::draw_into")
    ):
        return True
    if name.startswith("View::") and operation in {
        "extrema_into", "fast_extrema_into", "scale_extrema_into", "zero_lines_into",
        "zero_surface_into", "marching_tetrahedra_into", "marching_tetrahedra_padded",
        "marching_tetrahedra_padded_into", "surface_caps_into", "hessian_at_into",
    }:
        return True
    if module == "derivatives" and name in {
        "Kind", "Method", "Operator", "OperatorSample", "StructureTensor", "Spatial",
        "GaussianPartial::axis_order",
    }:
        return True
    if module == "morphology" and name in {"Neighborhood", "Operation", "Propagate"}:
        return True
    if module == "fft" and (name == "Plan" or operation.endswith(("_1d", "_1d_in_place"))):
        return True
    return operation.startswith("accumulate_") or name in {
        "Window", "PlaneWindow", "BinaryPlaneWindow", "Halo", "GaussianPass",
        "GaussianNumerics", "GaussianSupport", "Precision", "Rounding", "PassOrder", "Gaussian::with_options",
        "WideSobel", "gaussian_into", "gaussian_lines_into", "gaussian_propagate_into",
        "HistogramView::equalize_prepared_dense_into", "HistogramView::equalizer", "Equalizer",
        "HistogramView::prepare_equalization", "Pca", "RandomGenerator::seeded_at",
        "BallPass", "BinaryDifference", "BinaryFilter", "BinaryOp",
        "DistancePlanes", "DistanceWorkspace", "LabelScan", "distance_input_range",
        "compact_labels", "merge_label_faces", "remap_labels", "resize_pair_into",
        "merge_counts_into", "Projection", "Moments3", "Statistics::merge",
        "Ball::decompose", "Ball::passes", "Ball::branches", "Ball::apply_packed",
        "Ball::apply", "Rectangle::apply", "Rectangle::apply_ordered", "Rectangle::rank",
        "Neighborhood::apply", "Neighborhood::rank", "Neighborhood::structured",
        "extrema_output_into", "median_output_into", "MedianSample", "MedianOutput",
    }


def item(path, module, streaming_items):
    kind, name, _ = path.name.split(".")
    page = path.read_text(encoding="utf-8")
    match = re.search(
        r'<pre class="rust item-decl"><code>(.*?)</code></pre>', page, re.DOTALL
    )
    if not match:
        raise ValueError(f"Cannot read rustdoc declaration in {path}")
    decl = plain(match[1]).replace("]pub ", "]\npub ")
    title = (module + "::" if module else "") + name + ("!" if kind == "macro" else "")
    streaming = for_streaming(module, name)
    heading = "####" if streaming else "###"
    lines = [f"{heading} `{title}`", "", "```rust", decl, "```", ""]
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
    introduction = content(parts[0])
    if kind in ("fn", "macro"):
        check_intro(title, introduction)
    lines += introduction
    methods = []
    related = []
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
        # Rustdoc disambiguates inherent methods on different ranks with
        # numeric suffixes. Keep the callable name, label the planar overload
        # by its result type and preserve the original volume anchors.
        field = re.sub(r"-[0-9]+$", "", field)
        method = f"{name}::{field}"
        planar = (
            name == "View"
            and f"{field}-1" in parts[2::3]
            and re.search(r"\b(Point2|CriticalPoint2|SymmetricMatrix2)\b", plain(signature[1]))
        )
        label = f"{method} (2D)" if planar else method
        if tag in ("method", "tymethod"):
            check_intro(method, docs)
        block = [
            f"{heading}# `{label}`",
            "",
            "```rust",
            plain(signature[1]),
            "```",
            "",
            *docs,
        ]
        if block[-1]:
            block.append("")
        if for_streaming(module, method):
            related.append(f"[`{label}`](#{anchor(label)})")
            if not streaming:
                streaming_items[label] = block
                continue
        methods += block
    if lines[-1]:
        lines.append("")
    if related:
        lines += ["**Streaming and advanced methods** · " + " · ".join(related), ""]
    return lines + methods


def anchor(name):
    return name.lower().replace("::", "").replace(" (2d)", "-2d")


def index(names):
    # GitHub numbers repeated heading anchors after folding case (Extrema and extrema).
    seen = {}
    links = []
    for label, target in names:
        count = seen.get(target, 0)
        seen[target] = count + 1
        suffix = f"-{count}" if count else ""
        links.append(f"[{label}](#{target}{suffix})")
    lines = []
    for i in range(0, len(links), 4):
        lines.append("- " + " · ".join(links[i : i + 4]))
    return lines + [""]


def generate(folder):
    root = (folder / "index.html").read_text(encoding="utf-8")
    modules = sorted(set(re.findall(r'href="(\w+)/index\.html"', root)))
    if "types" not in modules or not (folder / "fft/struct.Plan.html").exists():
        raise ValueError("Build rustdoc with the fft feature first")
    contents = [INTRO, "## Contents", ""]
    lines = []
    for module in ["", *modules]:
        directory = folder / module
        page = (directory / "index.html").read_text(encoding="utf-8") if module else root
        links = set(
            re.findall(
                r'href="((?:fn|enum|type|trait|struct|constant|macro)\.\w+\.html)"',
                page,
            )
        )
        # A root containing only modules and re-exports has no declarations
        # of its own. Each re-export is documented in its defining module.
        if not links and not module and 'id="reexports"' in page:
            continue
        if not links:
            raise ValueError(f"No public items in {directory}")
        title = module or "Crate root"
        entry = f"- [{title}](#{module or 'crate-root'})"
        lines += ["## " + title, ""]
        regular, streaming = {}, {}
        prefix = module + "::" if module else ""
        for filename in sorted(links, key=lambda s: (s.split(".")[1].lower(), s)):
            name = filename.split(".")[1]
            group = streaming if for_streaming(module, name) else regular
            group[name] = item(directory / filename, module, streaming)
        # Signatures occupy their own entry in the rendered block. Ignore
        # examples that show how to reuse buffers with the advanced calls.
        for name, block in regular.items():
            for line in block:
                if line.startswith("pub fn ") and re.search(
                    r"\b(work|workspace|scratch|line|parents|sizes|field): &mut ", line
                ):
                    raise ValueError(f"Explicit workspace in whole-image API for {prefix}{name}")
        if streaming:
            label = "FFT" if module == "fft" else title.replace("_", " ").capitalize()
            heading = label + " for streaming"
            jump = f"[Streaming and advanced use](#{heading.lower().replace(' ', '-')})"
            entry += " · " + jump
            lines += [f"**Whole images and shared types** · {jump}", ""]
        if module and regular:
            lines += index([(n, module + n.lower()) for n in regular])
        for block in regular.values():
            lines += block
        if streaming:
            lines += ["### " + heading, ""]
            if module == "median":
                lines += [
                    "Rust infers the sample and output types from your views. "
                    "When writing a generic filter, use "
                    "[`T: MedianSample`](#medianmediansample) for the input. "
                    "If the destination has a separate type parameter, also require "
                    "[`U: MedianOutput<T>`](#medianmedianoutput).",
                    "",
                ]
            if module == "derivatives":
                lines += [
                    "Use windowed derivatives on planar tiles or volume slabs. "
                    "The plane calls emit a single plane of a 3D result. "
                    "For repeated structure tensor calculations, prepare "
                    "[`StructureTensor`](#derivativesstructuretensor) once. Use "
                    "[`apply_windowed`](#structuretensorapply_windowed) to write a tile or slab "
                    "or [`apply`](#structuretensorapply) for a whole image.",
                    "",
                    "[`Operator::apply`](#operatorapply) streams through a contiguous "
                    "volume internally. Its workspace depends on the XY plane size, while "
                    "the input and each output component must cover the whole volume.",
                    "",
                ]
            names = sorted(streaming, key=str.lower)
            lines += index([(n, anchor(n if "::" in n else prefix + n)) for n in names])
            for name in names:
                lines += streaming[name]
        contents.append(entry)
    result = "\n".join([*contents, "", *lines]).rstrip() + "\n"
    if "##### `Plan::forward_real_into`" not in result or "**Arguments**" not in result:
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
