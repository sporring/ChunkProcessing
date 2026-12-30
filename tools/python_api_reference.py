"""Build the Python reference from public signatures and NumPy-style docstrings."""

import argparse
import ctypes
import inspect
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bindings/python"))
import chunkprocessing as cp
import chunkprocessing_hdf5 as hdf5
import chunkprocessing_tiff as tiff
import chunkprocessing_zarr as zarr

GROUPS = {
    "Backend selection": "open_backend BackendUnavailableError",
    "Intensity and masks": "threshold_into stretch_into PackedMask pack_mask_into unpack_mask_into threshold_packed_into compare_packed_into packed_logic_into packed_not_into packed_count packed_zonohedral_into",
    "Neighborhood filters": "minimum_into maximum_into median_into median_preferred_scratch_len median_plan disk_into grey_plan",
    "Convolution and smoothing": "convolve_into convolve_axis_into correlate_into box_into gaussian_into gaussian_zyx_into",
    "Derivatives and tensors": "gaussian_derivative_into gaussian_derivative_workspace_bytes derivative_into gradient2_into gradient3_into hessian2_into hessian3_into sobel2_into harris_response2_into forstner_response2_into laplacian_into sobel3_into sobel_magnitude_into gradient_into hessian_into structure_tensor_workspace_len structure_tensor_into tensor_plan",
    "Vector and matrix operations": "magnitude2_into squared_magnitude2_into dot2_into project2_into cross3_into symmetric_eigenvalues3_into symmetric_eigenvector3_into symmetric_eigensystem3_into",
    "Subpixel geometry": "critical_point_dtype extrema_into fast_extrema_into scale_extrema_into length surface_area volume draw_into z_order sort_by_z_in_place hessian_at determinant trace transform_in_place intersect_lines_into intersect_line_surface_into intersect_surfaces_into",
    "Labels and distances": "label_workspace_len label_into boxes_into edit_into edt_into signed_distance_workspace signed_distance_into",
    "Resampling": "crop_into resize_into affine_into validate_sampling_source float_bounds sample_into zoom_plan rotate_plan affine_plan shear_plan",
    "Fourier transforms": "fft_plan",
    "Borrowed windows": "window",
}
# The public API returns these objects through factories, never by class name.
OBJECTS = {
    "Borrowed windows": ("window", cp._native._Window, "cp.window"),
    "Neighborhood plans": (
        "plan",
        cp._native._Neighborhood,
        "cp.grey_plan",
        "cp.median_plan",
    ),
    "Tensor plans": ("tensor", cp._native._Analysis, "cp.tensor_plan"),
    "Sampling plans": (
        "sampler",
        cp._native._Sampling,
        "cp.zoom_plan",
        "cp.affine_plan",
        "cp.rotate_plan",
        "cp.shear_plan",
    ),
    "FFT plans": ("fft", cp._native._FftPlan, "cp.fft_plan"),
}
STORAGE = {"TIFF": tiff, "Zarr": zarr, "HDF5": hdf5}


def render_doc(obj, parameters):
    doc = inspect.getdoc(obj)
    if not doc:
        raise ValueError(f"Missing documentation for {obj}")
    intro, *parts = re.split(r"(?m)^([A-Za-z ]+)\n-{3,}[ \t]*$", doc)
    if not intro.strip():
        raise ValueError(f"Missing introductory paragraph for {obj}")
    lines = [intro.strip(), ""]
    documented = set()
    for title, body in zip(parts[::2], parts[1::2]):
        lines += [f"**{title}**", ""]
        body = body.strip("\n")
        if title in ("Parameters", "Returns", "Raises"):
            for entry in re.split(r"\n(?=\S)", body):
                name, _, info = entry.partition("\n")
                key, _, kind = name.partition(" : ")
                if title == "Parameters":
                    documented.update(p.strip().lstrip("*") for p in key.split(","))
                kind = f" (`{kind}`)" if kind else ""
                info = " ".join(info.split())
                lines.append(f"- `{key}`{kind}" + (f" — {info}" if info else ""))
        elif title == "Examples":
            lines += ["```pycon", body, "```"]
        else:
            lines.append(body)
        lines.append("")
    if set(parameters) != documented:
        raise ValueError(
            f"{obj}: inconsistent parameter docs {set(parameters) ^ documented}"
        )
    return lines


def entry(name, obj):
    lines = [f"### `{name}`", ""]
    if isinstance(obj, property) or (
        inspect.isclass(obj) and issubclass(obj, (Exception, ctypes.Structure))
    ):
        return lines + render_doc(obj, ())
    sig = inspect.signature(obj)
    if "self" in sig.parameters:
        sig = sig.replace(parameters=list(sig.parameters.values())[1:])
    lines += ["```python", f"{name}{sig}", "```", ""]
    return lines + render_doc(obj, sig.parameters)


def methods(prefix, cls):
    for name, obj in inspect.getmembers(cls):
        if not name.startswith("_") and (
            inspect.isroutine(obj) or isinstance(obj, property)
        ):
            yield from entry(f"{prefix}.{name}", obj)


def generate():
    lines = [
        "# Python API reference",
        "",
        "Import `chunkprocessing` as `cp` to use the numerical operations described here.",
        "The [API guide](../API.md) introduces the design and shows how to allocate outputs",
        "and reuse scratch. This reference covers v0.2.0 in development. For supported",
        "layouts and numerical conventions, see the [Python contract](../../spec/python.md).",
        "",
        "## Contents",
        "",
        "- [Working with arrays](#working-with-arrays)",
    ]
    for title in dict.fromkeys([*GROUPS, *OBJECTS, *STORAGE]):
        lines += [f"- [{title}](#{title.lower().replace(' ', '-')})"]
    lines += [
        "",
        "## Working with arrays",
        "",
        inspect.getdoc(cp),
        "",
        f"`cp.API_REVISION` is `{cp.API_REVISION}` for this interface.",
        "",
    ]
    covered = {"API_REVISION"}
    for title in dict.fromkeys([*GROUPS, *OBJECTS]):
        lines += ["## " + title, ""]
        for name in GROUPS.get(title, "").split():
            obj = getattr(cp, name)
            lines += entry("cp." + name, obj)
            if name == "PackedMask":
                lines += methods("cp.PackedMask", obj)
            covered.add(name)
        if title in OBJECTS:
            prefix, cls, *factories = OBJECTS[title]
            if any(not hasattr(cp, name.split(".")[1]) for name in factories):
                raise ValueError(f"Unknown factory in {factories}")
            factory = ", ".join(f"`{name}`" for name in factories)
            lines += [f"The following methods are available on `{prefix}`, an object returned by {factory}.", ""]
            lines += methods(prefix, cls)
    if covered != set(cp.__all__):
        raise ValueError(f"Update public groups for {covered ^ set(cp.__all__)}")
    for title, module in STORAGE.items():
        lines += [
            "## " + title,
            "",
            f"Install the optional `{module.__name__.replace('_', '-')}` distribution.",
            "",
            "```python",
            f"import {module.__name__} as {title.lower()}",
            "```",
            "",
        ]
        for name, obj in inspect.getmembers(module):
            if (
                name.startswith("_")
                or getattr(obj, "__module__", None) != module.__name__
            ):
                continue
            if inspect.isfunction(obj) or inspect.isclass(obj):
                lines += entry(f"{title.lower()}.{name}", obj)
                if inspect.isclass(obj):
                    lines += methods(name, obj)
    return "\n".join(lines).rstrip() + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    file = ROOT / "docs/reference/python.md"
    args = parser.parse_args()
    result = generate()
    if args.check:
        if result != file.read_text(encoding="utf-8"):
            raise SystemExit("Regenerate docs/reference/python.md")
    else:
        file.write_text(result, encoding="utf-8")
