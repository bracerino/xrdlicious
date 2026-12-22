"""Run from the repository root: python -m pytest tests (or run this file)."""
import sys
from pathlib import Path

import numpy as np
from pymatgen.core import Lattice, Structure

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from more_funct import lattice_fitting as fit  # noqa: E402

CU1, CU2 = 1.5406, 1.54439


def _rutile(a, c):
    return Structure.from_spacegroup(
        "P4_2/mnm", Lattice.tetragonal(a, c), ["Ti", "O"], [[0, 0, 0], [.305, .305, 0]])


def _pattern(structure, displacement, kalpha2=True, impurities=()):
    x = np.arange(20, 110, 0.02)
    y = np.full_like(x, 40.0)
    lines = [(r["d"], wl, share * r["intensity"] * 60)
             for r in fit._predict_reflections(structure, CU1, 20, 110)
             for wl, share in ((CU1, 1.0), (CU2, 0.5))[:2 if kalpha2 else 1]]
    centres = [(2 * np.degrees(np.arcsin(wl / 2 / d)), h) for d, wl, h in lines]
    centres = [(p + fit._displacement_2theta(p, displacement, 240), h) for p, h in centres]
    for p, h in centres + [(p, 600) for p in impurities]:
        u = 2 * (x - p) / 0.12
        y += h * (0.5 / (1 + u * u) + 0.5 * np.exp(-np.log(2) * u * u))
    return x, np.random.default_rng(1).poisson(y).astype(float)


def _run(x, y, algorithm=fit.FAST_SEARCH):
    start = _rutile(4.594, 2.959)
    base = dict(zip(fit.ALL_PARAMS, start.lattice.parameters))
    found, _ = fit.find_peaks(y / y.max() * 100, prominence=2, distance=15)
    peaks, kalpha2 = fit._refine_peak_positions(
        x, y, x[found], fit._alpha2_ratio("Copper (CuKa1)"))
    reflections = fit._predict_reflections(start, CU1, 17, 125)
    matched = fit._index_peaks([p["pos"] for p in peaks], reflections, 0.5)
    return fit._refine(matched, base, "tetragonal", CU1, ["a", "c"], False, True, 240,
                       10.0, algorithm, reflections=reflections, tt_range=(20, 110)), kalpha2


def test_finds_shifted_cell_with_impurities():
    x, y = _pattern(_rutile(4.70, 2.90), 0.05, impurities=(31.3, 48.9))
    for algorithm in fit.ALGORITHMS[:3]:
        result, kalpha2 = _run(x, y, algorithm)
        assert kalpha2
        assert abs(result["cell"]["a"] - 4.70) < 5e-4
        assert abs(result["cell"]["c"] - 2.90) < 5e-4
        assert abs(result["disp"] - 0.05) < 0.02
        assert result["cell"]["alpha"] == 90
        assert result["rms"] < 0.01


def test_detects_single_wavelength():
    x, y = _pattern(_rutile(4.60, 2.96), 0.0, kalpha2=False)
    result, kalpha2 = _run(x, y)
    assert not kalpha2
    assert abs(result["cell"]["a"] - 4.60) < 3e-4


def test_metric_matches_pymatgen():
    cell = [4.1, 5.2, 6.3, 81, 97, 112]
    hkls = [(1, 0, 0), (1, -2, 3), (0, 2, -1), (3, 1, 2)]
    d = [Lattice.from_parameters(*cell).d_hkl(h) for h in hkls]
    np.testing.assert_allclose(fit._q_values(cell, hkls)[0] ** -0.5, d, rtol=1e-10)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
