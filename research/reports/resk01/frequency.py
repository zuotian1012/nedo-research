"""Spatial spectrum of a free five-layer NeDO cloth residual, on the CPU.

Given the second return value of infer.reorder_scene, use
analyze(grad[inv_perm].detach().cpu().numpy(), n). The original vertex
order in examples/scenes.py is (layer, material x, material z). Frequencies
refer to the 1.1 m rest grid, not the current folded geometry or time.

The orthonormal DCT-II preserves the unweighted Euclidean force norm, and
the constant mode is the exact mean times n on each n by n grid. Samples
are dx = 1.1/(n-1) metres apart. DCT-II reflects at half a cell outside
each end, so the radial frequency is hypot(i, j)/(2*n*dx) cycles per metre.
DC, low, mid and high partition squared norm. Low wavelengths are at least
the sphere diameter (0.4 m), mid wavelengths span [0.1, 0.4) m, and high
wavelengths are shorter. Split high again at the 51-grid axial Nyquist
limit (wavelength 0.044 m). The tail may include diagonal modes on the
coarsest grid too. The common band shares physical limits, not mode indices.

Each *_N is a band L2 norm, *_frac is a fraction of the total squared
norm, and all fractions are zero for a zero field. Do not add high to
its subbands. For per-vertex RMS divide *_N by sqrt(5*n*n). This is a
gradient spectrum, not a spectrum of errors relative to an exact solution.
"""
from functools import lru_cache
from operator import index

import numpy as np
from scipy.fft import dctn


@lru_cache(maxsize=4)
def _bands(n):
    # Integer millimetres keep a wavelength exactly on the boundary in the
    # correct band, e.g. DCT index (24, 45) on the 51-grid.
    k2 = np.arange(n, dtype=np.int64)**2
    scaled = (k2[:, None] + k2[None, :]) * (n - 1)**2

    def at_least(mm):
        return scaled * mm**2 <= (2 * n * 1100)**2

    dc = scaled == 0
    long, medium, common = map(at_least, (400, 100, 44))
    return dict(dc=dc, low=long & ~dc, mid=medium & ~long, high=~medium,
                high_common=common & ~medium, high_tail=~common)


def analyze(residual, n):
    """Return scalar diagnostics for a (5*n*n, 3) array in original vertex order."""
    n = index(n)
    if n not in (51, 75, 101, 151):
        raise ValueError("Expected a five-layer sphere grid of size 51, 75, 101 or 151")
    x = np.asarray(residual, dtype=np.float64)
    if x.shape != (5*n*n, 3) or not np.isfinite(x).all():
        raise ValueError("Expected a finite residual array with shape (5*n*n, 3)")
    total = float(np.square(x).sum())
    coeff = dctn(x.reshape(5, n, n, 3), type=2, axes=(1, 2), norm="ortho", workers=1)
    # Sum squares, never signed values, over the five layers and xyz components.
    power = np.square(coeff).sum(axis=(0, 3))
    bands = {name: float(power[mask].sum()) for name, mask in _bands(n).items()}
    recovered = sum(bands[name] for name in ("dc", "low", "mid", "high"))
    err = abs(recovered - total) / total if total else 0.
    if not np.isfinite(recovered) or err > 1.e-11:
        raise ArithmeticError("DCT band powers do not reproduce the squared force norm")
    result = dict(spectrum_N=recovered**.5, parseval_rel=err)
    for name, value in bands.items():
        result[name + "_N"] = value**.5
        result[name + "_frac"] = value / recovered if recovered else 0.
    return result


def _check():
    rng = np.random.default_rng(1612)
    for n in (51, 75, 101, 151):
        # Independent analytic cosine fields of unit norm. Opposing identical
        # modes on two layers must both contribute, even for the constant mode.
        def mode(k):
            t = np.pi * k * (np.arange(n) + .5) / n
            return np.cos(t) * np.sqrt((2 if k else 1) / n)

        x = np.zeros((5, n, n, 3))
        assert all(v == 0 for v in analyze(x.reshape(-1, 3), n).values())
        for k, l, amp, axis in [(0, 0, 1., 0), (3, 4, 2., 0), (0, 6, 3., 1),
                                (20, 15, 4., 2), (40, 40, 5., 2)]:
            x[0, :, :, axis] += amp * np.outer(mode(k), mode(l))
        x[1] = -x[0]
        a = analyze(x.reshape(-1, 3), n)
        expected = dict(dc=2., low=8., mid=18., high=82., high_common=32., high_tail=50.)
        for band, value in expected.items():
            np.testing.assert_allclose(a[band + "_N"]**2, value, rtol=1.e-12)
            np.testing.assert_allclose(a[band + "_frac"], value/110., rtol=1.e-12)
        random = rng.standard_normal((5*n*n, 3), dtype=np.float32)
        b = analyze(random, n)
        np.testing.assert_allclose(b["spectrum_N"]**2,
                                   np.square(random.astype(np.float64)).sum(), rtol=1.e-12)
        np.testing.assert_allclose(b["high_frac"], b["high_common_frac"] + b["high_tail_frac"])
        print(n, "synthetic modes OK, relative Parseval error", b["parseval_rel"])
    assert _bands(51)["high_common"][24, 45] and _bands(51)["high_tail"][24, 46]


if __name__ == "__main__":
    _check()
