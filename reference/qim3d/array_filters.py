"""Opt-in SciPy checks, separate from the NumPy-only conformance suite."""

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings/python"))
import chunkprocessing as cp

MODES = ("reflect", "nearest", "constant", "mirror", "wrap")
FILTERS = {
    "median": ndi.median_filter,
    "maximum": ndi.maximum_filter,
    "minimum": ndi.minimum_filter,
    "erosion": ndi.grey_erosion,
    "dilation": ndi.grey_dilation,
    "opening": ndi.grey_opening,
    "closing": ndi.grey_closing,
    "white_tophat": ndi.white_tophat,
    "black_tophat": ndi.black_tophat,
}


def check():
    rng = np.random.default_rng(20261220)
    n = 0
    worst = {"integer Gaussian": 0, "float Gaussian": 0, "Sobel": 0}
    for shape in ((1, 1), (3, 5), (2, 67), (1, 1, 3), (2, 3, 1), (5, 6, 7), (3, 4, 69)):
        rank = len(shape)
        for dtype in ("?", "u1", "i1", "u2", "i2", "u4", "i4", "f4", "f8"):
            if dtype == "?":
                src = rng.random(shape) > 0.5
            elif dtype[0] == "f":
                src = rng.standard_normal(shape).astype(dtype)
            else:
                info = np.iinfo(dtype)
                src = rng.integers(
                    info.min, info.max, shape, dtype=dtype, endpoint=True
                )
            out = np.empty_like(src)
            original = src.copy()
            src.flags.writeable = False
            if dtype[0] == "f":
                with np.errstate(over="ignore"):
                    expected = np.sqrt(
                        sum(ndi.sobel(src, axis=i) ** 2 for i in range(rank))
                    )
                cp.sobel_magnitude_into(src, out)
                tol = 1e-5 if dtype == "f4" else 1e-10
                np.testing.assert_allclose(out, expected, rtol=tol, atol=tol)
                worst["Sobel"] = max(
                    worst["Sobel"], float(np.max(np.abs(out - expected)))
                )
                n += 1
            for mode in MODES:
                kw = {"mode": mode, "cval": 1 if dtype == "?" else 7}
                for sizes in ((2,) * rank, (3,) * rank, (4, 3, 5)[-rank:]):
                    fp = np.ones(sizes, bool)
                    origin = (0,) * rank
                    if sizes[-1] == 5:
                        fp = rng.random(sizes) > 0.55
                        fp.flat[0] = True
                        origin = (-2, 1, -1)[-rank:]
                    opts = dict(footprint=fp, origin=origin, **kw)
                    for name, reference in FILTERS.items():
                        if dtype == "?" and "tophat" in name:
                            continue
                        plan = (
                            cp.median_plan(dtype, **opts)
                            if name == "median"
                            else cp.grey_plan(name, dtype, **opts)
                        )
                        space = plan.workspace(shape)
                        guard = np.ones(space + 1, dtype)
                        assert plan.apply_into(src, out, guard) is out
                        assert guard[-1] == 1
                        expected = reference(src, **opts)
                        np.testing.assert_array_equal(
                            out, expected, err_msg=str((shape, dtype, name, opts))
                        )
                        n += 1
                if dtype != "?":
                    for sigma, radius in (
                        (1, 0),
                        ((0.8, 1.1, 0.7)[-rank:], (10, 9, 4)[-rank:]),
                        ((0.0, 0.9, 0.0)[-rank:], 5),
                    ):
                        cp.gaussian_into(src, sigma, out, radius=radius, **kw)
                        expected = ndi.gaussian_filter(src, sigma, radius=radius, **kw)
                        error = float(np.max(np.abs(out.astype(float) - expected)))
                        if dtype[0] == "f":
                            tol = 1e-6 if dtype == "f4" else 1e-10
                            np.testing.assert_allclose(
                                out, expected, rtol=tol, atol=tol
                            )
                            key = "float Gaussian"
                        else:
                            assert error <= (
                                rank if sigma == 1 else np.count_nonzero(sigma)
                            ), (shape, dtype, kw, error)
                            key = "integer Gaussian"
                        worst[key] = max(worst[key], error)
                        n += 1
            np.testing.assert_array_equal(src, original)
    print(n, "SciPy comparisons passed. Maximum absolute differences", worst)


if __name__ == "__main__":
    check()
