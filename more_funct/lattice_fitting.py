"""Lattice parameter fitting from experimental peak positions.

This module lets the user pick one uploaded experimental diffraction pattern
and one uploaded structure, obtain a list of peak positions (either by automatic
peak detection that can be edited in a table, or by uploading/pasting a column
of 2θ positions), and then least-squares refine the lattice parameters of the
structure against those peak positions.

The refinement is restricted to the lattice parameters only (a, b, c, α, β, γ),
which is the cell-refinement subset of a full Rietveld refinement.  By default
only the symmetry-independent parameters of the crystal system are refinable,
but the user may override this and treat the cell as triclinic.  Optional
zero-shift (2θ zero error) and sample-displacement corrections are also offered,
mirroring the common instrumental parameters used in Rietveld refinement.
"""

import io
import re
import time

import numpy as np
import pandas as pd
import plotly.graph_objs as go
import streamlit as st
from scipy.signal import find_peaks
from scipy.optimize import (
    curve_fit, differential_evolution, dual_annealing, least_squares,
    linear_sum_assignment,
)
from scipy.stats import qmc
from pymatgen.core import Lattice, Structure
from pymatgen.analysis.diffraction.xrd import WAVELENGTHS, XRDCalculator
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from helpers import load_structure, get_full_conventional_structure_diffra
from more_funct.xrd_nd_section import (
    _estimate_recip_points, LOCAL_MAX_RECIP_POINTS, ONLINE_MAX_RECIP_POINTS,
)
from more_funct.xrd_nd_section import (
    _load_exp_xy,
    PRESET_OPTIONS,
    PRESET_WAVELENGTHS,
)

# Symmetry-independent lattice parameters per crystal system.  The remaining
# parameters are tied to these (or fixed at 90/120°) inside ``_assemble_cell``.
CRYSTAL_SYSTEM_FREE = {
    "cubic": ["a"],
    "tetragonal": ["a", "c"],
    "hexagonal": ["a", "c"],
    "trigonal": ["a", "c"],          # treated in the hexagonal setting
    "rhombohedral": ["a", "alpha"],
    "orthorhombic": ["a", "b", "c"],
    "monoclinic": ["a", "b", "c", "beta"],
    "triclinic": ["a", "b", "c", "alpha", "beta", "gamma"],
}

# Maximum number of peaks allowed for refinement on the shared online server.
# This is mainly a safety guard against pathological inputs — the dominant cost
# of the global search is the number of allowed reflections and optimizer
# iterations, not the peak count — so the cap can be generous. Unlimited locally.
ONLINE_MAX_PEAKS = 200

# Single-line (Kα1) presets only. The multi-line (Kα1+Kα2, +Kβ) presets are
# dropped — peak-position fitting uses a single wavelength. The λ field below the
# preset can still be edited freely for any other wavelength.
WAVELENGTH_PRESETS = [p for p in PRESET_OPTIONS if "+" not in p]

ALL_PARAMS = ["a", "b", "c", "alpha", "beta", "gamma"]
PARAM_LABELS = {
    "a": "a (Å)", "b": "b (Å)", "c": "c (Å)",
    "alpha": "α (°)", "beta": "β (°)", "gamma": "γ (°)",
}


def _assemble_cell(system, independent_vals, base):
    """Expand a set of independent parameters into the full (a,b,c,α,β,γ).

    ``independent_vals`` maps the symmetry-independent parameter names to their
    current values; ``base`` provides defaults for any parameter not given.
    The crystal-system ties are then applied.
    """
    g = dict(base)
    g.update(independent_vals)
    a, b, c = g["a"], g["b"], g["c"]
    al, be, ga = g["alpha"], g["beta"], g["gamma"]

    if system == "cubic":
        b = c = a
        al = be = ga = 90.0
    elif system == "tetragonal":
        b = a
        al = be = ga = 90.0
    elif system in ("hexagonal", "trigonal"):
        b = a
        al = be = 90.0
        ga = 120.0
    elif system == "rhombohedral":
        b = c = a
        be = ga = al
    elif system == "orthorhombic":
        al = be = ga = 90.0
    elif system == "monoclinic":
        al = ga = 90.0
    # triclinic: everything stays free

    return a, b, c, al, be, ga


def _style_chart(fig, tt_min, tt_max, height=580):
    """Apply the large-font chart styling used across the module."""
    fig.update_layout(
        height=height, hovermode="x unified",
        xaxis=dict(title=dict(text="2θ (°)", font=dict(size=30)),
                   tickfont=dict(size=24), range=[tt_min, tt_max]),
        yaxis=dict(title=dict(text="Intensity", font=dict(size=30)),
                   tickfont=dict(size=24)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="center", x=0.5, font=dict(size=24)),
        hoverlabel=dict(font=dict(size=22)),
        font=dict(size=22),
        margin=dict(l=90, r=30, t=60, b=75))
    return fig


def _add_observed_peak_traces(fig, peaks, y_top, name="Selected peaks"):
    """Observed peaks as ONE toggleable trace: a faint full-height line per peak
    plus a triangle marker at the top, so the legend hides both together."""
    if not peaks:
        return
    xs, ys, sizes = [], [], []
    for p in peaks:
        xs += [p, p, None]
        ys += [0.0, y_top, None]
        sizes += [0, 13, 0]
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="lines+markers", name=name,
        line=dict(color="rgba(214,39,40,0.30)", width=1),
        marker=dict(color="red", symbol="triangle-down", size=sizes),
        hovertemplate="peak 2θ = %{x:.3f}°<extra></extra>"))


def _add_stick_trace(fig, positions, heights, hovers, name, color, width=2):
    """Add vertical sticks (0 → height) for each peak, as in Powder Diffraction."""
    vx, vy, vh = [], [], []
    for x, h, txt in zip(positions, heights, hovers):
        vx.extend([x, x, None])
        vy.extend([0.0, h, None])
        vh.extend([txt, txt, None])
    fig.add_trace(go.Scatter(
        x=vx, y=vy, mode="lines", name=name,
        line=dict(color=color, width=width),
        text=vh, hoverinfo="text",
        hovertemplate="%{text}<extra></extra>"))


def _two_theta_from_d(d_arr, wavelength_A):
    """Bragg's law: 2θ (deg) for an array of d-spacings (Å)."""
    d_arr = np.asarray(d_arr, dtype=float)
    sin_theta = np.clip(wavelength_A / (2.0 * d_arr), -1.0, 1.0)
    return np.degrees(2.0 * np.arcsin(sin_theta))


def _displacement_2theta(two_theta_deg, displacement_mm, radius_mm):
    """Sample-displacement contribution to 2θ (deg)."""
    theta = np.radians(np.asarray(two_theta_deg, dtype=float) / 2.0)
    return np.degrees(-2.0 * displacement_mm * np.cos(theta) / radius_mm)


def _predict_reflections(structure, wavelength_A, tt_min, tt_max):
    """Allowed (hkl) reflections of ``structure`` within the 2θ window.

    Returns a list of dicts with the representative ``hkl`` tuple and the
    calculated 2θ / d for the *initial* lattice (used only for indexing the
    observed peaks).
    """
    calc = XRDCalculator(wavelength=wavelength_A)
    pat = calc.get_pattern(
        structure,
        two_theta_range=(max(0.01, tt_min), min(179.9, tt_max)),
        scaled=False,
    )
    refl = []
    for x, y, d, hg in zip(pat.x, pat.y, pat.d_hkls, pat.hkls):
        if not hg:
            continue
        hkl = tuple(int(round(v)) for v in hg[0]["hkl"])
        # Hexagonal/trigonal patterns come back with 4-index Bravais-Miller
        # indices (h, k, i, l); the redundant i = -(h + k) must be dropped so
        # the 3-index (h, k, l) works with Lattice.d_hkl during refinement.
        if len(hkl) == 4:
            hkl = (hkl[0], hkl[1], hkl[3])
        if hkl == (0, 0, 0):
            continue
        refl.append({"hkl": hkl, "two_theta": float(x), "d": float(d),
                     "intensity": float(y),
                     "families": [tuple(int(round(v)) for v in
                                        (h["hkl"] if len(h["hkl"]) == 3 else
                                         (h["hkl"][0], h["hkl"][1], h["hkl"][3])))
                                  for h in hg]})
    # Normalise intensities to 100 for display.
    imax = max((r["intensity"] for r in refl), default=0.0)
    if imax > 0:
        for r in refl:
            r["intensity"] = r["intensity"] / imax * 100.0
    return refl


def _recip_points_exceeded(structure, wavelength_A, tt_min, tt_max, is_local):
    """Estimated reciprocal-lattice points if above the safety limit, else None.

    Large cells or short wavelengths make XRDCalculator enumerate millions of
    points and run out of memory, so the calculation is refused beforehand.
    """
    limit = LOCAL_MAX_RECIP_POINTS if is_local else ONLINE_MAX_RECIP_POINTS
    n = _estimate_recip_points(structure, wavelength_A,
                               two_theta_max=min(179.9, tt_max),
                               two_theta_min=max(0.01, tt_min))
    return n if n > limit else None


def _index_peaks(obs_two_theta, reflections, tol_deg):
    """Assign the nearest predicted reflection to each observed peak."""
    rows = []
    pred_tt = np.array([r["two_theta"] for r in reflections]) if reflections \
        else np.array([])
    for tt in obs_two_theta:
        if pred_tt.size == 0:
            rows.append({"obs": tt, "hkl": None, "pred": np.nan,
                         "intensity": 0.0, "matched": False})
            continue
        idx = int(np.argmin(np.abs(pred_tt - tt)))
        delta = abs(pred_tt[idx] - tt)
        rows.append({
            "obs": float(tt),
            "hkl": reflections[idx]["hkl"],
            "pred": float(pred_tt[idx]),
            "intensity": float(reflections[idx]["intensity"]),
            "matched": bool(delta <= tol_deg),
        })
    return rows


# --------------------------------------------------------- peak positions
def _alpha2_ratio(preset):
    """λ(Kα2)/λ(Kα1) for a Kα1 preset such as "Copper (CuKa1)", else None."""
    found = re.search(r"\(([A-Z][a-z]?)Ka1\)", preset or "")
    if not found:
        return None
    el = found.group(1)
    try:
        return WAVELENGTHS[f"{el}Ka2"] / WAVELENGTHS[f"{el}Ka1"]
    except KeyError:
        return None


def _doublet_profile(x, n_peaks, ratio, params):
    """Pseudo-Voigt peaks with a shared shape on a linear background.

    ``params``: offset, slope, FWHM, Lorentz fraction, then position and height
    of each peak. With ``ratio`` every peak also gets its Kα2 line at half the
    intensity. Positions always refer to Kα1.
    """
    offset, slope, fwhm, eta = params[:4]
    y = offset + slope * (x - x[0])
    for pos, height in zip(params[4::2], params[5::2]):
        lines = [(pos, height)]
        if ratio:
            sin2 = min(1.0, np.sin(np.radians(pos / 2.0)) * ratio)
            lines.append((2.0 * np.degrees(np.arcsin(sin2)), height / 2.0))
        for p, h in lines:
            u = 2.0 * (x - p) / fwhm
            y = y + h * (eta / (1.0 + u * u)
                         + (1.0 - eta) * np.exp(-np.log(2.0) * u * u))
    return y


def _apex_width(x, y, i):
    """Rough FWHM (°) of the peak whose highest point has index ``i``."""
    lo, hi = max(0, i - 200), min(len(x), i + 201)
    floor = float(np.percentile(y[lo:hi], 10))
    half = floor + (y[i] - floor) / 2.0
    left, right = i, i
    while left > 0 and y[left] > half:
        left -= 1
    while right < len(x) - 1 and y[right] > half:
        right += 1
    step = (x[hi - 1] - x[lo]) / max(1, hi - 1 - lo)
    return float(np.clip(x[right] - x[left], 3.0 * step, 2.0))


def _fit_group(x, y, group, ratio):
    """Fit neighbouring peaks together. Returns (positions, σ, χ², FWHM) or None."""
    fwhm = float(np.median([g["width"] for g in group]))
    pad = max(2.5 * fwhm, 0.15)
    right = pad
    if ratio:
        # Include the Kα2 line of the last peak.
        t = np.radians(group[-1]["pos"] / 2.0)
        right += np.degrees(2.0 * np.tan(t) * (ratio - 1.0))
    keep = (x >= group[0]["pos"] - pad) & (x <= group[-1]["pos"] + right)
    xs, ys = x[keep], y[keep]
    n_par = 4 + 2 * len(group)
    if len(xs) < n_par + 3:
        return None
    floor, top = float(np.min(ys)), float(np.max(ys))
    span = max(top - floor, 1e-12)
    start = [floor, 0.0, fwhm, 0.5]
    lower = [floor - span, -np.inf, fwhm / 5.0, 0.0]
    upper = [top, np.inf, fwhm * 3.0, 1.0]
    for g in group:
        start += [g["pos"], max(g["height"] - floor, span * 1e-3)]
        lower += [g["pos"] - fwhm, 0.0]
        upper += [g["pos"] + fwhm, span * 3.0]
    # Counting statistics: strong points are less certain in absolute terms.
    noise = np.sqrt(np.clip(ys, max(top * 1e-3, 1e-12), None))
    try:
        best, cov = curve_fit(
            lambda xv, *p: _doublet_profile(xv, len(group), ratio, p),
            xs, ys, p0=start, sigma=noise, bounds=(lower, upper),
            max_nfev=60 * n_par)
    except (RuntimeError, ValueError, np.linalg.LinAlgError):
        return None
    resid = (ys - _doublet_profile(xs, len(group), ratio, best)) / noise
    sigma = np.sqrt(np.clip(np.diag(cov), 0.0, None))[4::2]
    return best[4::2], sigma, float(resid @ resid), best[2]


def _refine_peak_positions(x, y, detected, ratio=None, kalpha2="auto"):
    """Profile-fit the detected maxima to get positions between data points.

    ``ratio`` is λ(Kα2)/λ(Kα1). ``kalpha2`` is "auto", True or False. In "auto"
    mode the data decide: the pattern contains Kα2 if the doublet describes
    clearly separable peaks better than single lines do. Maxima that are the
    Kα2 line of another peak are dropped.

    Returns (peaks, has_kalpha2); each peak has ``pos``, ``sigma``, ``fitted``.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]
    peaks = []
    for pos in sorted(detected):
        i = int(np.argmin(np.abs(x - pos)))
        peaks.append({"pos": float(x[i]), "height": float(y[i]),
                      "width": _apex_width(x, y, i)})
    if not peaks:
        return [], False

    def alpha2_of(pos):
        s = np.sin(np.radians(pos / 2.0)) * ratio
        return 2.0 * np.degrees(np.arcsin(s)) if s < 1.0 else np.inf

    def without_alpha2(items):
        kept = []
        for p in items:
            is_line2 = any(
                abs(alpha2_of(q["pos"]) - p["pos"]) < 0.35 * q["width"]
                and 0.3 < p["height"] / max(q["height"], 1e-12) < 0.75
                for q in kept)
            if not is_line2:
                kept.append(p)
        return kept

    def groups_of(items):
        groups = []
        for p in items:
            gap = 2.5 * p["width"]
            if groups and p["pos"] - groups[-1][-1]["pos"] < gap \
                    and len(groups[-1]) < 6:
                groups[-1].append(p)
            else:
                groups.append([p])
        return groups

    use = bool(ratio) and kalpha2 is True
    if ratio and kalpha2 == "auto":
        # Judge by the strong peaks where the splitting is largest relative
        # to the width.
        singles = [g for g in groups_of(without_alpha2(peaks)) if len(g) == 1]
        singles.sort(key=lambda g: -(alpha2_of(g[0]["pos"]) - g[0]["pos"])
                     / g[0]["width"] * np.sqrt(max(g[0]["height"], 0.0)))
        chi1 = chi2 = 0.0
        for g in singles[:6]:
            # Same data range for both models.
            wide = [dict(g[0])]
            two = _fit_group(x, y, wide, ratio)
            one = _fit_group(x, y, wide, None)
            if one and two:
                chi1 += one[2]
                chi2 += two[2]
        use = chi1 > 1.15 * chi2 > 0.0

    out = []
    for group in groups_of(without_alpha2(peaks) if use else peaks):
        fit = _fit_group(x, y, group, ratio if use else None)
        for k, p in enumerate(group):
            ok = fit is not None and np.isfinite(fit[1][k]) \
                and abs(fit[0][k] - p["pos"]) < 0.95 * p["width"] \
                and fit[1][k] < 0.5 * p["width"]
            out.append({"pos": round(float(fit[0][k] if ok else p["pos"]), 5),
                        "sigma": float(fit[1][k]) if ok else np.nan,
                        "width": float(fit[3]) if ok else p["width"],
                        "fitted": bool(ok)})
    return sorted(out, key=lambda p: p["pos"]), use


@st.cache_data(show_spinner=False, max_entries=20)
def _cached_peak_positions(x, y, detected, ratio, kalpha2):
    return _refine_peak_positions(x, y, detected, ratio, kalpha2)


def _structure_key(structure):
    return (structure.lattice.matrix.tobytes(), structure.frac_coords.tobytes(),
            "|".join(site.species_string for site in structure))


# The page reruns on every click. Large cells take seconds here.
@st.cache_data(show_spinner=False, max_entries=20,
               hash_funcs={Structure: _structure_key})
def _cached_reflections(structure, wavelength_A, tt_min, tt_max):
    return _predict_reflections(structure, wavelength_A, tt_min, tt_max)


# ------------------------------------------------------------- refinement
FAST_SEARCH = "Fast global search (recommended)"
ALGORITHMS = [
    FAST_SEARCH,
    "Differential evolution (global)",
    "Dual annealing (global)",
    "Least squares (local)",
]
# Width (°) beyond which a peak counts as unexplained in the global search.
_CAPTURE = 0.25


def _q_values(cells, hkls):
    """1/d² of every reflection for an array of cells, shape (cells, hkls)."""
    cells = np.atleast_2d(np.asarray(cells, dtype=float))
    a, b, c = cells[:, 0], cells[:, 1], cells[:, 2]
    ca, cb, cg = np.cos(np.radians(cells[:, 3:6])).T
    sa2, sb2, sg2 = 1 - ca ** 2, 1 - cb ** 2, 1 - cg ** 2
    v2 = 1 - ca ** 2 - cb ** 2 - cg ** 2 + 2 * ca * cb * cg
    v2 = np.where(v2 > 1e-9, v2, np.nan)
    h, k, l = np.asarray(hkls, dtype=float).T
    metric = np.stack([sa2 / a ** 2, sb2 / b ** 2, sg2 / c ** 2,
                       2 * (cb * cg - ca) / (b * c),
                       2 * (ca * cg - cb) / (a * c),
                       2 * (ca * cb - cg) / (a * b)], axis=1) / v2[:, None]
    return metric @ np.stack([h * h, k * k, l * l, k * l, h * l, h * k])


def _split_families(reflections, base_cell):
    """All (hkl) that coincide only because of the symmetry of the cell.

    When the symmetry is ignored, (100), (010) and (001) of a cubic cell are
    separate reflections. Friedel pairs stay merged.
    """
    top = max((max(abs(v) for v in f) for r in reflections
               for f in r["families"]), default=0)
    axis = np.arange(-top, top + 1)
    grid = np.array(np.meshgrid(axis, axis, axis)).reshape(3, -1).T
    first = np.where(grid[:, 0] != 0, grid[:, 0],
                     np.where(grid[:, 1] != 0, grid[:, 1], grid[:, 2]))
    grid = grid[first > 0]
    base = [base_cell[p] for p in ALL_PARAMS]
    q = _q_values(base, grid)[0]
    out = []
    for r in reflections:
        target = 1.0 / r["d"] ** 2
        members = grid[np.abs(q - target) < 1e-5 * target]
        for hkl in members:
            out.append({**r, "hkl": tuple(int(v) for v in hkl),
                        "intensity": r["intensity"] / len(members)})
    return out


def _refine(matched, base_cell, system, wavelength_A,
            refine_params, fit_zero, fit_disp, radius_mm,
            max_change_pct=5.0, algorithm=FAST_SEARCH,
            all_hkls=None, progress_cb=None, reflections=None,
            tt_range=None, reject_outliers=True, reach=0.5, width=0.1):
    """Refine the selected lattice parameters against the peak positions.

    ``matched`` is a list of dicts with keys ``obs`` (observed 2θ) and ``hkl``.
    Every refined lattice parameter stays within ±``max_change_pct`` % of its
    initial value.

    The global methods look for the cell whose reflections explain the observed
    peaks. Each peak is compared with the nearest reflection, and each strong
    reflection with the nearest peak, so that a cell with many weak or absent
    reflections gains nothing. Distances are capped, so impurity peaks do not
    pull the result. The best candidates are then indexed one-to-one and
    refined by least squares. ``"Least squares (local)"`` only starts from the
    initial cell, with peaks up to ``reach`` degrees from a reflection.

    Reflections closer together than about the peak ``width`` (FWHM, °) give
    one observed maximum. It is compared with their intensity-weighted mean.

    With ``reject_outliers`` peaks far outside the scatter of the others are
    left out of the final fit. Returns refined values, 1σ errors, and
    ``used``, the indices into ``matched`` that ``residuals`` refer to.
    """
    obs = np.array([m["obs"] for m in matched], dtype=float)
    frac = max(1e-4, max_change_pct / 100.0)
    local = algorithm.startswith("Least squares")

    names = list(refine_params)
    n_cell = len(names)
    base = np.array([base_cell[p] for p in names], dtype=float)
    lower, upper = base * (1.0 - frac), base * (1.0 + frac)
    for name, on in (("_zero", fit_zero), ("_disp", fit_disp)):
        if on:
            names.append(name)
            lower, upper = np.append(lower, -2.0), np.append(upper, 2.0)
    n_var = len(names)
    x0 = np.append(base, np.zeros(n_var - n_cell))
    zero_idx = names.index("_zero") if fit_zero else None
    disp_idx = names.index("_disp") if fit_disp else None

    def cells_of(xs):
        # Columns of the full cell, with the ties of the crystal system.
        values = {p: xs[:, i] for i, p in enumerate(names[:n_cell])}
        full = _assemble_cell(system, values, base_cell)
        return np.stack([np.broadcast_to(v, len(xs)) for v in full], axis=1)

    def two_theta(xs, hkls):
        """2θ (°), shape (cells, hkls). NaN where a reflection is out of reach."""
        xs = np.atleast_2d(xs)
        q = _q_values(cells_of(xs), hkls)
        with np.errstate(invalid="ignore"):
            s = wavelength_A / 2.0 * np.sqrt(q)
            tt = np.degrees(2.0 * np.arcsin(np.where(s < 1.0, s, np.nan)))
        if zero_idx is not None:
            tt = tt + xs[:, zero_idx, None]
        if disp_idx is not None:
            tt = tt + _displacement_2theta(tt, xs[:, disp_idx, None], radius_mm)
        return tt

    if reflections:
        cand = np.array([r["hkl"] for r in reflections])
        weight = np.array([r["intensity"] for r in reflections], dtype=float)
    else:
        cand = np.array(all_hkls if all_hkls else [m["hkl"] for m in matched])
        weight = np.zeros(len(cand))
    lo_tt, hi_tt = tt_range or (obs.min() - 1.0, obs.max() + 1.0)
    strong = np.argsort(-weight)[:max(8, len(obs))]
    strong = strong[weight[strong] > 0]
    share = np.sqrt(weight[strong])
    share = share / share.sum() if len(strong) else share
    everything = (cand, obs, strong, share, hi_tt)

    # The search itself uses the first peaks only. They shift least with the
    # cell, which makes the right solution easier to hit, and cost less.
    n_first = 20
    first_obs = np.sort(obs)[:n_first]
    first_hi = hi_tt if len(obs) <= n_first else float(first_obs[-1]) + 0.5
    limit = np.sin(np.radians(min(first_hi, 179.0) / 2.0)) * (1.0 + 1.5 * frac)
    s_base = wavelength_A / 2.0 * np.sqrt(
        _q_values([base_cell[p] for p in ALL_PARAMS], cand)[0])
    seen = (s_base < limit) & ((weight >= 0.2) | (weight.max() <= 0))
    first_cand = cand[seen]
    first_strong = np.argsort(-weight[seen])[:max(8, len(first_obs))]
    first_strong = first_strong[weight[seen][first_strong] > 0]
    first_share = np.sqrt(weight[seen][first_strong])
    first_share = first_share / first_share.sum() if len(first_strong) else first_share

    def score(xs, capture=_CAPTURE, first=False):
        """0 (everything explained) to 1.5, one value per candidate cell."""
        xs = np.atleast_2d(xs)
        out = np.empty(len(xs))
        cand, obs, strong, share, hi_tt = (
            (first_cand, first_obs, first_strong, first_share, first_hi)
            if first else everything)
        size = max(1, int(1e6 / (len(cand) * len(obs))))
        for i in range(0, len(xs), size):
            tt = np.nan_to_num(two_theta(xs[i:i + size], cand), nan=1e3)
            tt = tt.astype(np.float32)
            gap = np.abs(tt[:, :, None] - obs.astype(np.float32))
            miss = np.minimum(gap.min(axis=1) / capture, 1.0) ** 2
            total = miss.mean(axis=1)
            if len(strong):
                lost = np.minimum(gap[:, strong].min(axis=2) / capture, 1.0) ** 2
                # A strong reflection outside the measured range is not evidence
                # against the cell, but not a success either.
                away = (tt[:, strong] < lo_tt) | (tt[:, strong] > hi_tt)
                total = total + 0.5 * (np.where(away, 0.5, lost) @ share)
            out[i:i + size] = total
        return out

    def assign(x, reach):
        """One-to-one (peak, reflection) pairs closer than ``reach`` degrees."""
        tt = np.nan_to_num(two_theta(x, cand)[0], nan=1e3)
        gap = np.abs(tt[:, None] - obs)
        # Between overlapping reflections prefer the stronger one.
        cost = np.where(gap < reach, (gap / reach) ** 2
                        - 0.02 * np.log1p(weight)[:, None], 10.0)
        r, o = linear_sum_assignment(cost)
        ok = gap[r, o] < reach
        order = np.argsort(o[ok])
        return o[ok][order], r[ok][order]

    def blend(x, o, r):
        """Reflections and weights whose mean gives each of the peaks ``o``."""
        tt = np.nan_to_num(two_theta(x, cand)[0], nan=1e3)
        mix = np.zeros((len(o), len(cand)))
        mix[np.arange(len(o)), r] = np.maximum(weight[r], 1e-6)
        free = np.setdiff1d(np.flatnonzero(weight > 0), r)
        if len(o) and len(free):
            gap = np.abs(tt[free][:, None] - tt[r])
            near = np.argmin(gap, axis=1)
            ok = gap[np.arange(len(free)), near] < 0.7 * width
            mix[near[ok], free[ok]] = weight[free[ok]]
        cols = np.flatnonzero(mix.any(axis=0))
        mix = mix[:, cols]
        return cand[cols], mix / mix.sum(axis=1, keepdims=True)

    def predict(x, model):
        hkls, mix = model
        return mix @ np.nan_to_num(two_theta(x, hkls)[0], nan=180.0)

    def fit(x, o, model, loss="linear"):
        return least_squares(
            lambda v: predict(v, model) - obs[o],
            np.clip(x, lower, upper), bounds=(lower, upper), loss=loss,
            f_scale=0.02, x_scale=np.maximum(np.abs(x0), 0.1) * 1e-2,
            xtol=1e-12, ftol=1e-12, gtol=1e-12)

    def polish(x, start=2.0 * _CAPTURE):
        """Alternate indexing and fitting with a shrinking reach."""
        for distance in (start, start / 2.0, min(start, _CAPTURE) / 2.0):
            o, r = assign(x, distance)
            if len(o) < n_var:
                break
            x = fit(x, o, blend(x, o, r), "soft_l1").x
        return x

    started = time.time()
    most = [0]

    def report(iteration, done, value):
        most[0] = value = max(most[0], value)
        if progress_cb is not None:
            progress_cb(iteration=iteration, frac=done, explained=value,
                        elapsed=time.time() - started)

    def explained(x):
        gap = np.abs(np.nan_to_num(two_theta(x, cand)[0], nan=1e3)[:, None] - obs)
        return int(np.sum(gap.min(axis=0) < _CAPTURE))

    if local:
        x = polish(x0, reach)
    else:
        starts = [x0]
        if algorithm.startswith("Differential evolution"):
            state = {"it": 0}

            def on_step(xk, convergence=0.0):
                state["it"] += 1
                report(state["it"], min(max(float(convergence), 0.0), 1.0),
                       explained(xk))

            starts.append(differential_evolution(
                lambda v: score(v.T, first=True), list(zip(lower, upper)), seed=0,
                popsize=40, maxiter=300, tol=1e-4, atol=1e-6, polish=False,
                mutation=(0.5, 1.0), recombination=0.7, vectorized=True,
                updating="deferred", init="sobol", callback=on_step).x)
        elif algorithm.startswith("Dual annealing"):
            state = {"it": 0}

            def on_min(xk, f, context):
                state["it"] += 1
                report(state["it"], None, explained(xk))

            starts.append(dual_annealing(
                lambda v: float(score(v, first=True)[0]), list(zip(lower, upper)), x0=x0,
                seed=0, maxiter=1000, callback=on_min).x)
        elif n_cell:
            # An even cover of the allowed cells. Few parameters need few
            # samples. The corrections are small and join in the polish.
            power = {1: 11, 2: 14, 3: 16}.get(n_cell, 17)
            points = qmc.Sobol(n_cell, seed=0).random_base2(power)
            grid = np.zeros((len(points), n_var))
            grid[:, :n_cell] = lower[:n_cell] + points * (
                upper[:n_cell] - lower[:n_cell])
            # Also look densely around the initial cell.
            near = grid[:len(grid) // 8].copy()
            near[:, :n_cell] = base + (near[:, :n_cell] - base) * 0.15
            grid = np.vstack([near, grid])
            values = np.empty(len(grid))
            parts = np.array_split(np.arange(len(grid)), 20)
            for n, part in enumerate(parts, 1):
                values[part] = score(grid[part], 2.0 * _CAPTURE, True)
                best = grid[np.argmin(values[:part[-1] + 1])]
                report(n, 0.8 * n / len(parts), explained(best))
            taken = []
            for i in np.argsort(values):
                step = np.abs(grid[i, :n_cell] - base) / (upper - lower)[:n_cell]
                if all(np.max(np.abs(step - t)) > 0.004 for t in taken):
                    taken.append(step)
                    starts.append(grid[i])
                if len(taken) == 25:
                    break
        ends = []
        for n, start in enumerate(starts, 1):
            ends.append(polish(start))
            if algorithm == FAST_SEARCH:
                report(20 + n, 0.8 + 0.2 * n / len(starts), explained(ends[-1]))
        x = ends[int(np.argmin(score(np.array(ends), _CAPTURE / 3.0)))]

    # Final indexing, outlier test and least squares.
    used, r = assign(x, min(reach, _CAPTURE) if local else _CAPTURE)
    if len(used) < max(1, n_var):
        raise ValueError(
            "No cell within the allowed change explains enough peaks. Check "
            "the wavelength and the peak list, or allow a larger change.")
    if reject_outliers:
        for _ in range(5):
            if len(used) < n_var + 3:
                break
            x = fit(x, used, blend(x, used, r), "soft_l1").x
            miss = np.abs(predict(x, blend(x, used, r)) - obs[used])
            keep = miss <= max(0.03, 5.0 * 1.4826 * float(np.median(miss)))
            if keep.all() or keep.sum() < n_var + 2:
                break
            used, r = used[keep], r[keep]
    model = blend(x, used, r)
    res = fit(x, used, model)
    hkls = cand[r]

    residuals = res.fun
    n_data = len(used)
    dof = n_data - n_var
    # Standard errors from the Gauss-Newton covariance. Without spare peaks
    # the scatter, and so the error, is unknown.
    perr = np.full(n_var, np.nan)
    correlated = None
    if dof > 0:
        scale = np.linalg.norm(res.jac, axis=0)
        J = res.jac / np.where(scale > 0, scale, 1.0)
        if np.all(scale > 0) and np.linalg.cond(J) < 1e3:
            unit = np.linalg.inv(J.T @ J)
            perr = np.sqrt(np.diag(unit) * 2.0 * res.cost / dof) / scale
            sd = np.sqrt(np.diag(unit))
            corr = np.abs(unit / np.outer(sd, sd) - np.eye(n_var))
            i, j = np.unravel_index(np.argmax(corr), corr.shape)
            if corr[i, j] > 0.98:
                correlated = (names[min(i, j)], names[max(i, j)],
                              float(corr[i, j]))

    a, b, c, al, be, ga = (float(v) for v in cells_of(res.x[None])[0])
    margin = 1e-4 * (upper - lower)
    at_limit = [p for p, v, lo, hi, m in
                zip(names, res.x, lower, upper, margin) if v - lo < m or hi - v < m]
    return {
        "cell": {"a": a, "b": b, "c": c, "alpha": al, "beta": be, "gamma": ga},
        "errors": {p: float(e) for p, e in zip(names, perr)},
        "volume": Lattice.from_parameters(a, b, c, al, be, ga).volume,
        "calc_two_theta": predict(res.x, model),
        "n_blended": int(np.sum((model[1] > 0.02).sum(axis=1) > 1)),
        "hkls_used": [tuple(int(v) for v in h) for h in hkls],
        "used": [int(i) for i in used],
        "residuals": residuals,
        "rms": float(np.sqrt(np.mean(residuals ** 2))),
        "max_abs": float(np.max(np.abs(residuals))),
        "zero": float(res.x[zero_idx]) if fit_zero else None,
        "disp": float(res.x[disp_idx]) if fit_disp else None,
        "n_peaks": n_data,
        "dof": dof,
        "correlated": correlated,
        "at_limit": at_limit,
        "success": bool(res.success),
        "seconds": time.time() - started,
    }


def run_lattice_fitting_section(uploaded_files, user_pattern_file,
                                is_local=False):
    st.subheader("🎯 Fitting Lattice Parameters")
    st.markdown("Fitting lattice parameters on experimental peak positions.")

    pattern_files = (user_pattern_file
                     if isinstance(user_pattern_file, list)
                     else ([user_pattern_file] if user_pattern_file else []))

    if not pattern_files:
        st.info("⬅️ Upload at least one **experimental pattern** "
                "(.xy / .xrdml / .ras / .rasx / .raw / two-column text) "
                "in the sidebar.")
        return
    if not uploaded_files:
        st.info("⬅️ Upload at least one **structure file** "
                "(CIF, POSCAR, …) in the sidebar.")
        return

    # ---------------------------------------------------------------- inputs
    col_a, col_b = st.columns(2)
    with col_a:
        exp_names = [f.name for f in pattern_files]
        sel_exp_name = st.selectbox(
            "Experimental pattern", exp_names, key="latfit_exp")
        sel_exp = pattern_files[exp_names.index(sel_exp_name)]
    with col_b:
        struct_names = [f.name for f in uploaded_files]
        sel_struct_name = st.selectbox(
            "Structure", struct_names, key="latfit_struct")
        sel_struct = uploaded_files[struct_names.index(sel_struct_name)]

    # Load experimental data.
    try:
        x_exp, y_exp = _load_exp_xy(sel_exp)
        x_exp = np.asarray(x_exp, dtype=float)
        y_exp = np.asarray(y_exp, dtype=float)
    except Exception as exc:
        st.error(f"Could not read experimental pattern '{sel_exp_name}': {exc}")
        return

    # Load structure + symmetry.
    try:
        struct = get_full_conventional_structure_diffra(
            load_structure(sel_struct))
        sga = SpacegroupAnalyzer(struct)
        crystal_system = sga.get_crystal_system()
        # Distinguish rhombohedral cells (a=b=c, α=β=γ≠90) from hexagonal-set
        # trigonal cells so that the right parameters are made independent.
        if crystal_system == "trigonal":
            lat = struct.lattice
            if (abs(lat.a - lat.b) < 1e-3 and abs(lat.b - lat.c) < 1e-3
                    and abs(lat.alpha - 90.0) > 1e-2):
                crystal_system = "rhombohedral"
        space_group = sga.get_space_group_symbol()
        lat = struct.lattice
        base_cell = {"a": lat.a, "b": lat.b, "c": lat.c,
                     "alpha": lat.alpha, "beta": lat.beta, "gamma": lat.gamma}
    except Exception as exc:
        st.error(f"Could not read structure '{sel_struct_name}': {exc}")
        return

    st.markdown(
        f"**Crystal system:** {crystal_system.capitalize()} &nbsp;&nbsp; "
        f"**Space group:** {space_group} &nbsp;&nbsp; "
        f"**Initial cell:** a={lat.a:.4f}, b={lat.b:.4f}, c={lat.c:.4f} Å, "
        f"α={lat.alpha:.3f}, β={lat.beta:.3f}, γ={lat.gamma:.3f}°"
    )

    # The fit button and the running/finished status live ABOVE the tabs, in
    # containers created first and filled later (once all settings are read).
    fit_button_area = st.container()
    fit_status_area = st.container()

    # Tabs (in display order): radiation/peaks/initial pattern first, then the
    # refinement options, the fitted result, and the refined-structure download.
    set_tab_peak, set_tab_rad, tab_fit, tab_dl = st.tabs(
        ["☢️ Radiation, peaks & initial pattern",
         "🎯 Refinement options",
         "✅ After fitting",
         "💾 Download refined structure"])

    # ----------------------------------------------------------- peak source
    # The peak list always lives in one editable text field — one 2θ value per
    # line — so a peak can be removed simply by deleting its line.
    txt_key = f"latfit_peaktext::{sel_exp_name}"

    obs_peaks = []
    with set_tab_peak:
        # ------------------------------------------- radiation & 2θ range
        # Wavelength and 2θ window are the settings placed above the chart.
        st.markdown("##### Radiation & 2θ range")
        cw1, cw2, cw3, cw4 = st.columns([1.4, 1, 1, 1])
        with cw1:
            cu_idx = WAVELENGTH_PRESETS.index("Copper (CuKa1)") \
                if "Copper (CuKa1)" in WAVELENGTH_PRESETS else 0
            preset = st.selectbox("Wavelength preset", WAVELENGTH_PRESETS,
                                  index=cu_idx, key="latfit_preset")
            # Sync the λ field to the preset: when the preset changes, push the
            # new wavelength into the number field's state (before the widget is
            # instantiated) so the theoretical pattern recalculates. The λ field
            # can still be edited freely afterwards for any other wavelength.
            if st.session_state.get("latfit_preset_prev") != preset:
                st.session_state["latfit_wl"] = float(
                    round(PRESET_WAVELENGTHS.get(preset, 0.15406) * 10.0, 5))
            st.session_state["latfit_preset_prev"] = preset
        with cw2:
            wavelength_A = st.number_input(
                "Wavelength λ (Å)", min_value=0.05, max_value=5.0,
                step=0.0001, format="%.5f", key="latfit_wl")
        data_min = float(np.nanmin(x_exp)) if x_exp.size else 5.0
        data_max = float(np.nanmax(x_exp)) if x_exp.size else 90.0
        with cw3:
            tt_min = st.number_input("2θ min (°)", value=round(data_min, 2),
                                     step=1.0, key="latfit_ttmin")
        with cw4:
            tt_max = st.number_input("2θ max (°)", value=round(data_max, 2),
                                     step=1.0, key="latfit_ttmax")

        mask = (x_exp >= tt_min) & (x_exp <= tt_max)
        x_win, y_win = x_exp[mask], y_exp[mask]
        y_top = float(np.max(y_win)) if y_win.size else 1.0

        # Theoretical reflections of the *initial* (unrefined) cell — used for
        # indexing the observed peaks and for the calculated pattern.
        n_recip = _recip_points_exceeded(struct, wavelength_A, tt_min, tt_max,
                                         is_local)
        if n_recip is not None:
            limit = LOCAL_MAX_RECIP_POINTS if is_local else ONLINE_MAX_RECIP_POINTS
            st.error(
                f"❌ Estimated number of reciprocal-lattice points "
                f"(**{n_recip:,}**) exceeds the safety threshold "
                f"(**{limit:,}**). Cell volume = **{struct.lattice.volume:.1f} Å³** "
                f"at λ = **{wavelength_A:.4f} Å**. A calculation this large can run "
                f"out of memory and crash the app.\n\nTry a longer wavelength, a "
                f"narrower 2θ range, or a smaller cell"
                + (", or raise `LOCAL_MAX_RECIP_POINTS` in `xrd_nd_section.py`."
                   if is_local else ", or run the app locally.")
            )
            return
        reflections = _cached_reflections(struct, wavelength_A, tt_min, tt_max)

        # The initial chart is rendered here — directly below the wavelength
        # field and above the peak-detection controls.
        init_chart_area = st.container()

        # Peak source controls on the left, editable peak list on the right, so
        # the layout stays compact in height.
        col_mode, col_field = st.columns([1.1, 1])
        detected = []
        peak_width = 0.1
        with col_mode:
            peak_mode = st.radio(
                "How to obtain the peak positions",
                ["Automatic peak detection", "Enter / paste 2θ positions",
                 "Upload a 2θ column file"],
                key="latfit_peakmode")

            if peak_mode == "Automatic peak detection":
                if y_win.size == 0:
                    st.warning("No experimental data in the selected 2θ "
                               "window.")
                    return
                y_norm = (y_win / np.max(y_win) * 100.0
                          if np.max(y_win) > 0 else y_win)
                min_prom = st.slider("Min. prominence (% of max)", 0.1, 50.0,
                                     2.0, 0.1, key="latfit_prom")
                min_height = st.slider("Min. height (% of max)", 0.0, 50.0,
                                       1.0, 0.5, key="latfit_height")
                min_sep = st.slider("Min. peak separation (°)", 0.05, 5.0, 0.3,
                                    0.05, key="latfit_sep")
                step = (float(np.median(np.diff(x_win)))
                        if x_win.size > 1 else 0.02)
                dist_pts = max(1, int(round(min_sep / step))) if step > 0 else 1
                peaks, _ = find_peaks(
                    y_norm, prominence=min_prom, height=min_height,
                    distance=dist_pts)
                detected = [round(float(x_win[i]), 4) for i in peaks]
                if st.checkbox(
                        "Fit peak profiles (positions between data points)",
                        value=True, key="latfit_profile",
                        help="Fits a pseudo-Voigt profile to each detected "
                             "maximum. More precise than the highest data "
                             "point."):
                    ratio = _alpha2_ratio(preset)
                    kalpha2 = st.radio(
                        "Kα2 in the pattern", ["Auto", "Yes", "No"],
                        horizontal=True, key="latfit_kalpha2",
                        help="Laboratory data usually contain Kα2 unless a "
                             "monochromator or software removed it. With Kα2 "
                             "each peak is fitted as a doublet, and the list "
                             "holds the Kα1 position. Auto compares both "
                             "descriptions. Choose No for a synchrotron or "
                             "other single wavelength.")
                    with st.spinner("Fitting peak profiles…"):
                        fitted, has_kalpha2 = _cached_peak_positions(
                            x_win, y_win, detected, ratio,
                            {"Auto": "auto", "Yes": True, "No": False}[kalpha2])
                    detected = [p["pos"] for p in fitted]
                    if fitted:
                        peak_width = float(np.median(
                            [p["width"] for p in fitted]))
                    n_fit = sum(p["fitted"] for p in fitted)
                    st.caption(
                        f"{n_fit} of {len(fitted)} profiles fitted · "
                        f"{'Kα1 + Kα2 doublets' if has_kalpha2 else 'single lines'}"
                        f" · median width {peak_width:.3f}°")
                # Follow the settings until the list is edited by hand.
                auto_key = f"{txt_key}::auto"
                auto_text = "\n".join(f"{p:.4f}" for p in detected)
                if (txt_key not in st.session_state
                        or st.session_state[txt_key]
                        == st.session_state.get(auto_key)):
                    st.session_state[txt_key] = auto_text
                    st.session_state[auto_key] = auto_text
                if st.button(
                        f"🔄 Detect peaks ({len(detected)} found) — reset list",
                        key="latfit_detect", width="stretch"):
                    st.session_state[txt_key] = auto_text
                    st.session_state[auto_key] = auto_text
                    st.rerun()
            elif peak_mode == "Upload a 2θ column file":
                up = st.file_uploader(
                    "Upload a text file with one column of 2θ positions",
                    type=["txt", "dat", "csv", "xy"], key="latfit_upload")
            else:
                st.caption("Type or paste one 2θ value per line in the field "
                           "on the right.")

        with col_field:
            if peak_mode == "Upload a 2θ column file":
                obs_peaks = []
                if up is not None:
                    raw = up.read()
                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8", errors="replace")
                    obs_peaks = _parse_number_blob(raw)
                st.caption(f"Parsed **{len(obs_peaks)}** peak positions.")
            else:
                if txt_key not in st.session_state:
                    st.session_state[txt_key] = ""
                st.caption("One 2θ value per line — delete a line to drop a "
                           "peak, add a line for a new one.")
                text = st.text_area(
                    "Peak positions (2θ, °)", key=txt_key, height=260,
                    placeholder="28.4400\n47.3000\n56.1200\n...")
                obs_peaks = _parse_number_blob(text)

        obs_peaks = [p for p in obs_peaks if tt_min <= p <= tt_max]

        # Render the initial (experimental + theoretical) pattern into the
        # container created above the settings.
        with init_chart_area:
            st.markdown("##### Initial pattern (experimental + theoretical)")
            fig = go.Figure()
            if x_win.size:
                fig.add_trace(go.Scatter(
                    x=x_win, y=y_win, mode="lines", name=sel_exp_name,
                    line=dict(color="black", width=1.5)))
            # Theoretical calculated pattern from the selected CIF (initial
            # cell), as intensity-scaled vertical sticks in a faint colour so
            # the experimental data stays dominant.
            if reflections:
                _add_stick_trace(
                    fig,
                    [r["two_theta"] for r in reflections],
                    [r["intensity"] / 100.0 * y_top for r in reflections],
                    [f"(hkl) {''.join(str(v) for v in r['hkl'])}<br>"
                     f"2θ = {r['two_theta']:.3f}°<br>"
                     f"I = {r['intensity']:.1f}" for r in reflections],
                    name="Theoretical (initial cell)",
                    color="rgba(46,139,87,0.40)", width=2)
            _add_observed_peak_traces(fig, obs_peaks, y_top)
            _style_chart(fig, tt_min, tt_max)
            st.plotly_chart(fig, width="stretch", key="latfit_init_plot")
            st.caption(
                f"Initial cell: a={base_cell['a']:.4f}, b={base_cell['b']:.4f}, "
                f"c={base_cell['c']:.4f} Å, α={base_cell['alpha']:.3f}, "
                f"β={base_cell['beta']:.3f}, γ={base_cell['gamma']:.3f}° — "
                f"{len(obs_peaks)} selected peak(s), "
                f"{len(reflections)} theoretical reflection(s).")

    # ---------------------------------------------------- refinement options
    # Rendered into the radiation tab (it executes after the peak tab so that
    # obs_peaks is already known).
    with set_tab_rad:
        st.markdown("##### Refinement options")
        free = CRYSTAL_SYSTEM_FREE.get(crystal_system, ALL_PARAMS)

        ignore_sym = st.checkbox(
            "Ignore symmetry constraints (refine all six parameters, "
            "triclinic)", value=False, key="latfit_ignoresym")
        fit_system = "triclinic" if ignore_sym else crystal_system
        refinable = ALL_PARAMS if ignore_sym \
            else CRYSTAL_SYSTEM_FREE.get(crystal_system, ALL_PARAMS)

        st.caption("Select which lattice parameters to refine "
                   f"(symmetry-independent for **{crystal_system}**: "
                   f"{', '.join(PARAM_LABELS[p] for p in free)}).")
        refine_params = []
        pcols = st.columns(len(refinable))
        for i, p in enumerate(refinable):
            with pcols[i]:
                if st.checkbox(PARAM_LABELS[p], value=True,
                               key=f"latfit_ref_{p}"):
                    refine_params.append(p)

        algorithm = st.selectbox(
            "Optimization algorithm", ALGORITHMS, index=0, key="latfit_algo",
            help="All global methods look for the cell that explains the most "
                 "peaks and strong reflections, then finish with least "
                 "squares. The fast search covers the allowed range evenly. "
                 "Differential evolution and dual annealing sample it "
                 "randomly. 'Least squares (local)' only improves the initial "
                 "cell and needs a good starting value.")

        max_change_pct = st.slider(
            "Max. allowed change per parameter (± %)", 0.1, 50.0, 10.0, 0.1,
            key="latfit_maxchange",
            help="Each refined lattice parameter is constrained to stay within "
                 "this percentage of its initial value, keeping the fit "
                 "physically reasonable.")

        co1, co2, co3 = st.columns(3)
        with co1:
            fit_zero = st.checkbox("Refine zero-shift (2θ offset)", value=False,
                                   key="latfit_zero")
        with co2:
            fit_disp = st.checkbox("Refine sample displacement", value=True,
                                   key="latfit_disp")
        with co3:
            radius_mm = st.number_input(
                "Goniometer radius (mm)", min_value=10.0, max_value=1000.0,
                value=240.0, step=1.0, key="latfit_radius",
                disabled=not fit_disp)

        tol_deg = st.slider(
            "Peak ↔ reflection matching tolerance (°)", 0.05, 2.0, 0.5, 0.05,
            key="latfit_tol",
            help="Used only by 'Least squares (local)': peaks farther than "
                 "this from a reflection of the initial cell are left out.",
            disabled=not algorithm.startswith("Least squares"))
        reject_outliers = st.checkbox(
            "Leave out peaks that do not fit (impurities, wrong indexing)",
            value=True, key="latfit_outliers",
            help="Drops a peak from the final fit when its deviation exceeds "
                 "0.03° and about five times the scatter of the other peaks. "
                 "Dropped peaks are listed with the result.")

    # The fit button and the running/finished status are rendered into the
    # containers defined ABOVE the tabs, now that every setting is known.
    sig = (sel_exp_name, sel_struct_name, round(wavelength_A, 5))
    with fit_button_area:
        run = st.button("🎯 Fit lattice parameters", type="primary",
                        width="stretch", key="latfit_run")
        st.caption("Configure the wavelength, peaks and refinement options in "
                   "the tabs below, then press the button.")
        if is_local:
            st.caption("🖥️ Local version: unlimited number of peaks for the "
                       "refinement.")
        else:
            st.caption(f"☁️ Online version: at most **{ONLINE_MAX_PEAKS}** "
                       "peaks can be used for the refinement. Run the app "
                       "locally for an unlimited number.")

    if run:
        with fit_status_area:
            if not reflections:
                st.error("The structure has no allowed reflections in this 2θ "
                         "range for the chosen wavelength.")
            elif not obs_peaks:
                st.error("No peak positions available. Add peaks first.")
            elif not refine_params and not fit_zero and not fit_disp:
                st.error("Select at least one parameter to refine — a lattice "
                         "parameter, the zero-shift, or the sample displacement.")
            elif (not is_local) and len(obs_peaks) > ONLINE_MAX_PEAKS:
                st.error(
                    f"The online version allows at most {ONLINE_MAX_PEAKS} "
                    f"peaks for refinement (you selected {len(obs_peaks)}). "
                    "Please reduce the number of peaks, or run the app locally "
                    "for an unlimited number.")
            else:
                matched = _index_peaks(obs_peaks, reflections, tol_deg)
                n_var = len(refine_params) + int(fit_zero) + int(fit_disp)
                if len(matched) < n_var:
                    st.error(
                        f"Only {len(matched)} peak(s) are available for the "
                        f"fit, but {n_var} parameter(s) are being refined. "
                        "Add more peaks or refine fewer parameters.")
                else:
                    with st.status("🔄 Fitting lattice parameters…",
                                   expanded=True) as status:
                        st.write("Fitting lattice parameters, please wait…")
                        st.write(f"Using **{len(matched)}** of "
                                 f"**{len(obs_peaks)}** peaks for the fit.")
                        _what = []
                        if refine_params:
                            _what.append(f"{len(refine_params)} lattice "
                                         "parameter(s)")
                        if fit_zero:
                            _what.append("zero-shift")
                        if fit_disp:
                            _what.append("sample displacement")
                        st.write(f"Refining {', '.join(_what)} — "
                                 f"{algorithm}…")
                        _prog_bar = st.progress(0.0)
                        _prog_txt = st.empty()

                        def _progress(iteration, frac, explained, elapsed):
                            if frac is not None:
                                _prog_bar.progress(min(max(frac, 0.0), 1.0))
                            _prog_txt.write(
                                f"Step {iteration} · best cell explains "
                                f"{explained} of {len(matched)} peaks")

                        # A changed cell can bring reflections in from outside
                        # the measured window.
                        reach_pct = min(max_change_pct, 10.0) / 100.0
                        wide = (max(0.01, tt_min * (1 - 1.2 * reach_pct)),
                                min(179.0, tt_max * (1 + 1.5 * reach_pct)))
                        if _recip_points_exceeded(struct, wavelength_A, *wide,
                                                  is_local):
                            wide = (tt_min, tt_max)
                        candidates = _cached_reflections(
                            struct, wavelength_A, *wide)
                        if ignore_sym:
                            candidates = _split_families(candidates, base_cell)
                        try:
                            result = _refine(
                                matched, base_cell, fit_system, wavelength_A,
                                refine_params, fit_zero, fit_disp, radius_mm,
                                max_change_pct, algorithm,
                                progress_cb=_progress, reflections=candidates,
                                tt_range=(tt_min, tt_max),
                                reject_outliers=reject_outliers, reach=tol_deg,
                                width=peak_width)
                        except ValueError as exc:
                            status.update(label="❌ The fit did not succeed",
                                          state="error", expanded=True)
                            st.error(str(exc))
                            return
                        _prog_bar.progress(1.0)
                        unmatched = [m for i, m in enumerate(matched)
                                     if i not in set(result["used"])]
                        matched = [matched[i] for i in result["used"]]
                        _int_by_hkl = {r["hkl"]: r["intensity"]
                                       for r in candidates}
                        for _m, _h in zip(matched, result["hkls_used"]):
                            _m["hkl"] = _h
                            _m["intensity"] = _int_by_hkl.get(_h, 0.0)
                        # Initial (unrefined) calc 2θ for the matched peaks, and
                        # the RMS Δ2θ of that initial cell for a before/after
                        # comparison against the refined RMS.
                        init_calc = _two_theta_from_d(
                            np.array([Lattice.from_parameters(
                                base_cell["a"], base_cell["b"], base_cell["c"],
                                base_cell["alpha"], base_cell["beta"],
                                base_cell["gamma"]).d_hkl(m["hkl"])
                                for m in matched]), wavelength_A)
                        init_rms = float(np.sqrt(np.mean(
                            (np.asarray(init_calc, dtype=float)
                             - np.array([m["obs"] for m in matched],
                                        dtype=float)) ** 2)))
                        # Full theoretical pattern of the refined cell (all
                        # reflections), for the before/after comparison and for
                        # exporting the refined structure.
                        c = result["cell"]
                        refined_lat = Lattice.from_parameters(
                            c["a"], c["b"], c["c"],
                            c["alpha"], c["beta"], c["gamma"])
                        # Use per-site species (Composition) so disordered /
                        # partially-occupied structures are handled too.
                        refined_struct = Structure(
                            refined_lat,
                            [site.species for site in struct],
                            struct.frac_coords,
                            site_properties=struct.site_properties)
                        if _recip_points_exceeded(refined_struct, wavelength_A,
                                                  tt_min, tt_max, is_local):
                            refined_reflections = []
                        else:
                            refined_reflections = _cached_reflections(
                                refined_struct, wavelength_A, tt_min, tt_max)
                        st.session_state["latfit_result"] = {
                            "sig": sig, "result": result, "matched": matched,
                            "unmatched": unmatched, "base_cell": base_cell,
                            "refine_params": refine_params, "tol_deg": tol_deg,
                            "radius_mm": radius_mm, "wavelength_A": wavelength_A,
                            "init_calc": list(map(float, init_calc)),
                            "init_rms": init_rms,
                            "struct_name": sel_struct_name,
                            "crystal_system": crystal_system,
                            "ignore_sym": ignore_sym,
                            "tt_min": float(tt_min), "tt_max": float(tt_max),
                            "reflections_init": reflections,
                            "reflections_refined": refined_reflections,
                            "refined_struct": refined_struct,
                        }
                        st.write(
                            f"Done — RMS Δ2θ: {init_rms:.4f}° (initial) → "
                            f"{result['rms']:.4f}° (refined), "
                            f"{result['seconds']:.1f} s.")
                        status.update(
                            label="✅ Refinement finished — see the "
                                  "“After fitting” tab.",
                            state="complete", expanded=True)
                    st.toast("Lattice parameter fit complete ✅")

    stored = st.session_state.get("latfit_result")
    has_fit = stored is not None and stored.get("sig") == sig

    with tab_fit:
        if not has_fit:
            st.info("Set up the radiation, peaks and refinement options, "
                    "then press **🎯 Fit lattice parameters** below.")
        else:
            _render_fit_results(stored, x_win, y_win, y_top, tt_min, tt_max)

    with tab_dl:
        if not has_fit:
            st.info("Run a fit first — the refined structure can then be "
                    "downloaded here.")
        else:
            _render_download_tab(stored)


def _render_download_tab(stored):
    """Export the structure with the refined lattice in the editor's formats."""
    refined_struct = stored.get("refined_struct")
    struct_name = stored["struct_name"]
    cell = stored["result"]["cell"]
    base_cell = stored["base_cell"]
    if refined_struct is None:
        st.warning("Refined structure is unavailable — please re-run the fit.")
        return

    st.markdown("#### Download structure with refined lattice parameters")
    st.caption(
        f"Initial cell:  a={base_cell['a']:.5f}, b={base_cell['b']:.5f}, "
        f"c={base_cell['c']:.5f} Å, α={base_cell['alpha']:.4f}, "
        f"β={base_cell['beta']:.4f}, γ={base_cell['gamma']:.4f}°")
    st.caption(
        f"Refined cell: a={cell['a']:.5f}, b={cell['b']:.5f}, "
        f"c={cell['c']:.5f} Å, α={cell['alpha']:.4f}, β={cell['beta']:.4f}, "
        f"γ={cell['gamma']:.4f}°, V={refined_struct.lattice.volume:.3f} Å³")
    st.info("The fractional coordinates are kept from the selected structure; "
            "only the lattice (cell metric) is replaced by the refined values.")

    # Reuse the Crystal Structure Editor's exporter for identical format options.
    from more_funct.structure_editor import _build_download_content

    base = struct_name.rsplit(".", 1)[0]
    dl_format = st.selectbox(
        "File format", ["CIF", "VASP (POSCAR)", "LAMMPS", "XYZ"],
        key="latfit_dl_format")
    try:
        content, default_name, mime = _build_download_content(
            refined_struct, dl_format, f"latfit_{base}")
    except Exception as exc:
        st.error(f"Could not build the {dl_format} file: {exc}")
        return

    if default_name == "POSCAR":
        fname = f"POSCAR_{base}_refined"
    else:
        ext = default_name.rsplit(".", 1)[-1]
        fname = f"{base}_refined.{ext}"
    data = content.encode("utf-8") if isinstance(content, str) else content
    st.download_button(
        f"⬇️ Download {dl_format}", data=data, file_name=fname, mime=mime,
        key="latfit_dl_struct", width="stretch", type="primary")


def _param_status(p, system, refine_params, ignore_sym):
    """Human-readable status of a lattice parameter in the refinement."""
    if p in refine_params:
        return "✔ refined"
    if ignore_sym:
        return "fixed (not refined)"
    free = CRYSTAL_SYSTEM_FREE.get(system, ALL_PARAMS)
    if p in free:
        return "fixed (not refined)"
    # Otherwise the parameter is determined by the crystal symmetry.
    ties = {
        "cubic": {"b": "= a (symmetry)", "c": "= a (symmetry)",
                  "alpha": "90° (symmetry)", "beta": "90° (symmetry)",
                  "gamma": "90° (symmetry)"},
        "tetragonal": {"b": "= a (symmetry)", "alpha": "90° (symmetry)",
                       "beta": "90° (symmetry)", "gamma": "90° (symmetry)"},
        "hexagonal": {"b": "= a (symmetry)", "alpha": "90° (symmetry)",
                      "beta": "90° (symmetry)", "gamma": "120° (symmetry)"},
        "trigonal": {"b": "= a (symmetry)", "alpha": "90° (symmetry)",
                     "beta": "90° (symmetry)", "gamma": "120° (symmetry)"},
        "rhombohedral": {"b": "= a (symmetry)", "c": "= a (symmetry)",
                         "beta": "= α (symmetry)", "gamma": "= α (symmetry)"},
        "orthorhombic": {"alpha": "90° (symmetry)", "beta": "90° (symmetry)",
                         "gamma": "90° (symmetry)"},
        "monoclinic": {"alpha": "90° (symmetry)", "gamma": "90° (symmetry)"},
    }
    return ties.get(system, {}).get(p, "constrained by symmetry")


_CORRECTIONS = {"_zero": "zero-shift", "_disp": "sample displacement"}


def _with_error(value, error, digits=4):
    if error is None or np.isnan(error):
        return f"{value:.{digits}f}"
    return f"{value:.{digits}f} ± {error:.{digits}f}"


def _render_fit_results(stored, x_win, y_win, y_top, tt_min, tt_max):
    result = stored["result"]
    matched = stored["matched"]
    unmatched = stored["unmatched"]
    base_cell = stored["base_cell"]
    refine_params = stored["refine_params"]
    wavelength_A = stored["wavelength_A"]
    init_calc = stored["init_calc"]
    struct_name = stored["struct_name"]
    crystal_system = stored.get("crystal_system", "triclinic")
    ignore_sym = stored.get("ignore_sym", False)

    if not result["success"]:
        st.warning("The least-squares solver did not fully converge — "
                   "inspect the residuals below.")

    if result["at_limit"]:
        st.warning(
            f"{', '.join(PARAM_LABELS.get(p, _CORRECTIONS.get(p, p)) for p in result['at_limit'])}"
            " stopped at the limit of the allowed change. The cell is probably "
            "wrong. Allow a larger change or check the peaks and wavelength.")
    if len(unmatched) > 0.25 * (len(matched) + len(unmatched)):
        st.error(
            f"Only {len(matched)} of {len(matched) + len(unmatched)} peaks agree "
            "with the refined cell, so this result is probably wrong. Check the "
            "**wavelength** first, then the structure and the peak list.")
    if result["dof"] <= 0:
        st.warning("There are as many parameters as peaks, so the fit always "
                   "agrees and no errors can be given. Add peaks or refine "
                   "fewer parameters.")
    elif result["correlated"]:
        one, two, value = result["correlated"]
        st.warning(
            f"{PARAM_LABELS.get(one, _CORRECTIONS.get(one, one))} and "
            f"{PARAM_LABELS.get(two, _CORRECTIONS.get(two, two))} are strongly "
            f"correlated ({value:.3f}). These peaks hardly tell them apart. "
            "Use a wider 2θ range or fix one of them.")
    elif refine_params and np.isnan(result["errors"][refine_params[0]]):
        st.warning("The peaks do not determine all refined parameters "
                   "independently. Refine fewer parameters or keep the "
                   "symmetry constraints.")

    # Fit overlay chart shown first: experimental curve, the observed peaks, and
    # the FULL theoretical pattern of both the initial and the refined cell, so
    # every peak is shown before (initial) and after (refined).
    refl_init = stored.get("reflections_init", [])
    refl_refined = stored.get("reflections_refined", [])

    # The refined-cell peaks are computed from the refined lattice alone (pure
    # Bragg positions). When a sample displacement was refined, offer to fold
    # that correction into the plotted refined peaks so they line up with the
    # observed peaks (as they do in the residuals table). Unchecking shows the
    # uncorrected Bragg positions of the refined cell.
    disp, zero = result.get("disp"), result.get("zero")
    radius_mm = stored.get("radius_mm")
    apply_corr = False
    if (disp is not None or zero is not None) and refl_refined:
        apply_corr = st.checkbox(
            "Apply the fitted instrumental corrections to the refined peak "
            "positions",
            value=True, key="latfit_apply_disp_plot",
            help="Shifts the refined-cell peaks by the fitted zero-shift and "
                 "sample displacement so they align with the observed peaks. "
                 "Uncheck to plot the Bragg positions of the refined cell.")

    fig_fit = go.Figure()
    if x_win.size:
        fig_fit.add_trace(go.Scatter(
            x=x_win, y=y_win, mode="lines", name="Experimental",
            line=dict(color="black", width=1.5)))
    _add_observed_peak_traces(fig_fit, [m["obs"] for m in matched], y_top,
                              name="Observed")
    if refl_init:
        _add_stick_trace(
            fig_fit,
            [r["two_theta"] for r in refl_init],
            [r["intensity"] / 100.0 * y_top for r in refl_init],
            [f"(hkl) {''.join(str(v) for v in r['hkl'])}<br>"
             f"initial 2θ = {r['two_theta']:.3f}°" for r in refl_init],
            name="Calc (initial cell)", color="rgba(255,165,0,0.55)", width=1.5)
    if refl_refined:
        if apply_corr:
            ref_tt = [r["two_theta"] + (zero or 0.0) for r in refl_refined]
            if disp is not None:
                ref_tt = [tt + float(_displacement_2theta(tt, disp, radius_mm))
                          for tt in ref_tt]
            disp_note = " (corrected)"
        else:
            ref_tt = [r["two_theta"] for r in refl_refined]
            disp_note = ""
        _add_stick_trace(
            fig_fit,
            ref_tt,
            [r["intensity"] / 100.0 * y_top for r in refl_refined],
            [f"(hkl) {''.join(str(v) for v in r['hkl'])}<br>"
             f"refined 2θ{disp_note} = {tt:.3f}°"
             for r, tt in zip(refl_refined, ref_tt)],
            name="Calc (refined cell)", color="green", width=2)
    _style_chart(fig_fit, tt_min, tt_max)
    st.plotly_chart(fig_fit, width="stretch", key="latfit_result_plot")

    # Clean "a → new a" summary for every refined parameter.
    refined_now = [p for p in ALL_PARAMS if p in refine_params]
    if refined_now:
        st.markdown("#### Refined lattice parameters")
        mcols = st.columns(len(refined_now))
        for col, p in zip(mcols, refined_now):
            old = base_cell[p]
            new = result["cell"][p]
            pct = (new - old) / old * 100.0 if old else 0.0
            col.metric(
                PARAM_LABELS[p], f"{new:.5f}",
                delta=f"{new - old:+.5f} ({pct:+.2f}%)")
        summary_lines = []
        for p in refined_now:
            old, new = base_cell[p], result["cell"][p]
            err = result["errors"].get(p)
            err_txt = "" if (err is None or np.isnan(err)) else f" ± {err:.5f}"
            unit = "Å" if p in ("a", "b", "c") else "°"
            summary_lines.append(
                f"- **{PARAM_LABELS[p]}**: {old:.5f} → "
                f"**{new:.5f}{err_txt}** {unit}")
        st.markdown("\n".join(summary_lines))
    else:
        # No lattice parameter was refined — only instrumental corrections.
        # Show those as the headline result so the refined value is clear.
        st.markdown("#### Refined instrumental parameters")
        st.caption("No lattice parameter was refined — only the instrumental "
                   "correction(s) below were fitted; the cell is unchanged.")
        instr = []
        if result["zero"] is not None:
            instr.append(("Zero-shift (°)", f"{result['zero']:.4f}"))
        if result["disp"] is not None:
            instr.append(
                (f"Sample displacement (mm, R={stored['radius_mm']:.0f} mm)",
                 f"{result['disp']:.4f}"))
        if instr:
            icols = st.columns(len(instr))
            for col, (label, val) in zip(icols, instr):
                col.metric(label, val, delta=f"{float(val):+.4f} from 0")

    init_rms = stored.get("init_rms")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Peaks used", f"{result['n_peaks']}")
    m2.metric("Initial RMS Δ2θ (°)",
              "—" if init_rms is None else f"{init_rms:.4f}")
    m3.metric("Refined RMS Δ2θ (°)", f"{result['rms']:.4f}",
              delta=(None if init_rms is None
                     else f"{result['rms'] - init_rms:+.4f}"),
              delta_color="inverse")
    m4.metric("Max |Δ2θ| (°)", f"{result['max_abs']:.4f}")
    m5.metric("Cell volume (Å³)", f"{result['volume']:.3f}")

    # When lattice parameters were refined, list the instrumental corrections
    # here too; in the instrumental-only case they are already shown above as
    # metrics, so this line is skipped to avoid duplication.
    if refined_now:
        extra = []
        if result["zero"] is not None:
            extra.append(f"zero-shift = {_with_error(result['zero'], result['errors'].get('_zero'))}°")
        if result["disp"] is not None:
            extra.append(f"sample displacement = {_with_error(result['disp'], result['errors'].get('_disp'))} mm "
                         f"(R = {stored['radius_mm']:.0f} mm)")
        if extra:
            st.markdown("**Instrumental corrections:** " + ", ".join(extra))

    # Full initial-vs-refined table, with the status of every parameter
    # (refined / fixed / constrained by symmetry).
    rows = []
    for p in ALL_PARAMS:
        refined = result["cell"][p]
        err = result["errors"].get(p)
        rows.append({
            "Parameter": PARAM_LABELS[p],
            "Initial": round(base_cell[p], 5),
            "Refined": round(refined, 5),
            "1σ error": ("—" if (p not in refine_params or err is None
                                 or np.isnan(err)) else f"{round(err, 5)}"),
            "Δ": round(refined - base_cell[p], 5),
            "Status": _param_status(p, crystal_system, refine_params,
                                    ignore_sym),
        })
    st.dataframe(pd.DataFrame(rows).set_index("Parameter"), width="stretch")
    st.caption("**Status** — *refined*: optimised against the peaks; "
               "*fixed (not refined)*: independent but left at its initial "
               "value; *…(symmetry)*: determined by the crystal system. The 1σ "
               "errors come from the scatter of the peaks. They do not include "
               "errors of the wavelength or alignment, and are too small if "
               "many peaks overlap.")

    # Observed vs calculated peak positions (initial and refined).
    obs_table = []
    for m, calc_tt, init_tt, resid in zip(
            matched, result["calc_two_theta"], init_calc, result["residuals"]):
        d_obs = wavelength_A / (2.0 * np.sin(np.radians(m["obs"] / 2.0)))
        obs_table.append({
            "hkl": "".join(str(v) if v >= 0 else f"-{abs(v)}" for v in m["hkl"]),
            "2θ obs (°)": round(m["obs"], 4),
            "2θ calc initial (°)": round(float(init_tt), 4),
            "2θ calc refined (°)": round(float(calc_tt), 4),
            "Δ2θ refined (°)": round(float(resid), 4),
            "d obs (Å)": round(float(d_obs), 5),
        })
    df_obs = pd.DataFrame(obs_table)
    st.markdown("#### Peak positions: observed vs calculated")
    st.dataframe(df_obs, width="stretch", hide_index=True)
    if result["n_blended"]:
        st.caption(
            f"{result['n_blended']} peak(s) contain several unresolved "
            "reflections. They are compared with the intensity-weighted mean "
            "position, and the table names the strongest or nearest one.")

    if unmatched:
        st.warning(
            f"{len(unmatched)} peak(s) were **left out** of the fit because no "
            "reflection of the refined cell agrees with them: "
            + ", ".join(f"{r['obs']:.3f}°" for r in unmatched)
            + ". They may belong to another phase.")

    # Downloads.
    summary = pd.DataFrame(rows)
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "💾 Download refined parameters (CSV)",
            data=summary.to_csv(index=False),
            file_name=f"{struct_name.rsplit('.', 1)[0]}_refined_cell.csv",
            mime="text/csv", key="latfit_dl_params")
    with dl2:
        st.download_button(
            "💾 Download observed vs calculated (CSV)",
            data=df_obs.to_csv(index=False),
            file_name=f"{struct_name.rsplit('.', 1)[0]}_obs_calc.csv",
            mime="text/csv", key="latfit_dl_obs")


def _parse_number_blob(text):
    """Extract a sorted list of floats from free-form text."""
    if not text:
        return []
    vals = []
    for tok in re.split(r"[\s,;]+", str(text).strip()):
        if not tok:
            continue
        try:
            vals.append(float(tok))
        except ValueError:
            continue
    return sorted(vals)
