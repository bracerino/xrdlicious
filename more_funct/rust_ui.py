"""Shared Rust/Wasm viewer and chart for the Streamlit calculator."""
import hashlib
from pathlib import Path

import numpy as np
import orjson
import streamlit as st
from streamlit.components.v1 import declare_component

_WEB = Path(__file__).resolve().parents[1] / "rust-ui" / "web"
AVAILABLE = (_WEB / "xrd_ui.wasm").is_file()
if AVAILABLE:
    _workspace = declare_component("xrd_workspace", path=str(_WEB))


def _revision(data):
    return hashlib.blake2b(orjson.dumps(data), digest_size=16).hexdigest()


def editor_model(atoms, lattice):
    """The table has one row per species. Drag mixed sites as a single unit."""
    sites = {}
    for atom in atoms:
        f = tuple(float(atom[k]) for k in "xyz")
        sites.setdefault(f, []).append([atom["element"], float(atom["occ"])])
    return {"cell": list(lattice.parameters),
            "sites": [{"f": list(f), "species": sp} for f, sp in sites.items()]}


def edited_rows(model, elements):
    rows = []
    occupied = set()
    for i, site in enumerate(model["sites"]):
        x, y, z = (float(v) for v in site["f"])
        if not all(-1 <= v <= 2 for v in (x, y, z)):
            raise ValueError("Wrap the site into the cell or use coordinates between −1 and 2.")
        key = tuple(round(v * 100000) % 100000 for v in (x, y, z))
        if key in occupied:
            raise ValueError("Two edited sites overlap at the table precision.")
        occupied.add(key)
        total = 0.
        for el, occ in site["species"]:
            if el not in elements or not 0.001 <= occ <= 1:
                raise ValueError("Choose a supported element and occupancy from 0.001 to 1.")
            total += occ
            rows.append(dict(element=el, occ=occ, x=x, y=y, z=z, site_idx=i, wyckoff="-"))
        if not 0 < total <= 1.000001:
            raise ValueError("Check the total occupancy of the site.")
    if not rows:
        raise ValueError("Keep at least one site.")
    return rows


def highlight_switch(key):
    # Scope the accent to these two viewer switches only.
    st.html(f"""<style>
      .st-key-{key} [data-testid="stCheckbox"] {{
        display:inline-flex; background:#e9f1ff; border:1px solid #90abdf;
        border-left:5px solid #224ba4; border-radius:10px; padding:8px 14px;
      }}
      .st-key-{key} [data-testid="stCheckbox"] label p {{
        font-size:1.08rem; font-weight:700; color:#193777;
      }}
    </style>""")


def render_editor(atoms, lattice, filename, elements, system):
    model = editor_model(atoms, lattice)
    # Set when a new symmetry was applied in the browser. File-scoped as well.
    system = st.session_state.get(f"se_rust_system_{filename}", system)
    locked = not st.session_state.get(f"se_override_{filename}", False)
    # This file-scoped state is cleared on structure or cell-setting changes.
    original_key = f"se_rust_original_{filename}"
    original = st.session_state.get(original_key)
    revision = _revision((model, original, system, locked))
    key = f"se_wasm_{filename}"
    settings = dict(
        wavelength=round(float(st.session_state.get("wavelength_value", 0.17889)) * 10, 7),
        neutron=str(st.session_state.get("diffraction_choice", "")).startswith("ND"),
        lo=float(st.session_state.get("two_theta_min", 5.0)),
        hi=min(179.9, float(st.session_state.get("two_theta_max", 125.0))),
    )
    result = _workspace(key=key, model=model, original=original, revision=revision, settings=settings,
                        system=system, locked=locked, default=None)
    if not result or result.get("revision") != revision:
        return
    # A v1 component retains its last value on later reruns, even on undo.
    if st.session_state.get("se_last_edit") == result["event"]:
        return
    st.session_state.se_last_edit = result["event"]
    try:
        rows = edited_rows(result["model"], elements)
        cell = result["model"]["cell"]
        if (len(cell) != 6 or not all(0.1 <= v <= 1e5 for v in cell[:3])
                or not all(0.1 <= v <= 179.9 for v in cell[3:])):
            raise ValueError("Check cell lengths and angles.")
        ca, cb, cg = np.cos(np.radians(cell[3:]))
        if 1 + 2*ca*cb*cg - ca**2 - cb**2 - cg**2 <= 1e-12:
            raise ValueError("Cell angles must form a non-degenerate lattice.")
    except (ValueError, KeyError, TypeError) as exc:
        st.error(f"Cannot apply these edits. {exc}")
        return
    systems = ("triclinic", "monoclinic", "orthorhombic", "tetragonal", "trigonal",
               "hexagonal", "cubic", None)
    if result.get("system", system) != system and result["system"] in systems:
        system = st.session_state[f"se_rust_system_{filename}"] = result["system"]
    # Previous Wyckoff equivalences no longer hold after moving a single site.
    # Clear the table's widget values before they can override the new rows.
    for k in list(st.session_state):
        if any(k.startswith(f"se_{field}_{filename}_") for field in ("x", "y", "z", "el", "occ")):
            del st.session_state[k]
    if not np.allclose(cell, model["cell"], atol=1e-10, rtol=0):
        names = ("a", "b", "c", "alpha", "beta", "gamma")
        st.session_state[f"se_lat_{filename}"] = dict(zip(names, cell))
        if system and system != "triclinic":
            st.session_state[f"se_override_{filename}"] = not result.get("locked", False)
        for field in names:
            st.session_state.pop(f"se_{field}_{filename}", None)
    st.session_state[f"se_unique_{filename}"] = False
    if original is None:
        st.session_state[original_key] = model
    st.session_state.se_atoms = rows
    st.session_state.se_edit_applied = True
    st.rerun()


def _series(trace):
    x = np.asarray(trace.x, dtype=float)
    y = np.asarray(trace.y, dtype=float)
    sticks = len(x) > 0 and len(x) % 3 == 0 and np.isnan(x[2::3]).all()
    text = None
    if sticks:
        x, y = x[1::3], y[1::3]
        if trace.text is not None:
            text = list(trace.text[1::3])
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Gaps in data")
    if len(x) and not (np.all(x[1:] >= x[:-1]) or np.all(x[1:] <= x[:-1])):
        raise ValueError("Unsorted series")
    return dict(name=trace.name or "Series", color=trace.line.color or "#2254ad",
                width=trace.line.width, dash=trace.line.dash, mode=trace.mode,
                opacity=trace.opacity, sticks=bool(sticks), text=text,
                points=np.column_stack((x, y)).tolist())


def chart(fig, key):
    """Keep full-resolution Plotly (including custom layouts) one click away."""
    if AVAILABLE and fig.data and st.toggle(
            "Fast Rust chart", value=True, key=f"rust_chart_{key}",
            help="Turn off for the full Plotly toolbar, styling and axis controls."):
        try:
            series = [_series(t) for t in fig.data if len(t.x)]
        except (ValueError, TypeError):
            series = []
        if series:
            options = dict(series=series, x=fig.layout.xaxis.title.text or "X",
                           y=fig.layout.yaxis.title.text or "Y")
            bounds = fig.layout.xaxis.range
            if bounds and np.isfinite(bounds).all():
                options["bounds"] = [float(b) for b in bounds]
            _workspace(key=f"wasm_chart_{key}", revision=_revision(options), **options)
            return
    st.plotly_chart(fig, width="stretch", key=f"plotly_{key}")
