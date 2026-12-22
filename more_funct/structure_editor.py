import io
import re
import numpy as np
import pandas as pd
import streamlit as st
import py3Dmol
from more_funct import rust_ui
from pymatgen.core import Structure, Lattice as PmgLattice
from pymatgen.io.cif import CifWriter
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from io import StringIO
from ase.io import write
from ase.constraints import FixAtoms
from more_funct.coordination import (
    ANY_ELEMENT, DEFAULT_SHELL_WINDOW, NEIGHBOR_METHODS, analyze_coordination,
    summary_rows,
)

from helpers import (
    load_structure, structure_fingerprint, identify_structure_type, jmol_colors, add_box,
    extract_cif_space_group, format_cif_space_group, use_structures_as_is,
    get_full_conventional_structure_diffra,
)

ELEMENTS = [
    "H","He","Li","Be","B","C","N","O","F","Ne","Na","Mg","Al","Si","P","S","Cl","Ar",
    "K","Ca","Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn","Ga","Ge","As","Se","Br",
    "Kr","Rb","Sr","Y","Zr","Nb","Mo","Tc","Ru","Rh","Pd","Ag","Cd","In","Sn","Sb","Te",
    "I","Xe","Cs","Ba","La","Ce","Pr","Nd","Pm","Sm","Eu","Gd","Tb","Dy","Ho","Er","Tm",
    "Yb","Lu","Hf","Ta","W","Re","Os","Ir","Pt","Au","Hg","Tl","Pb","Bi","Po","At","Rn",
    "Fr","Ra","Ac","Th","Pa","U","Np","Pu","Am","Cm","Bk","Cf","Es","Fm","Md","No","Lr",
]

def _vesta_lattice(lattice):
    import math
    a, b, c = lattice.abc
    al, be, ga = [math.radians(x) for x in lattice.angles]
    a_vec = [a, 0.0, 0.0]
    b_vec = [b * math.cos(ga), b * math.sin(ga), 0.0]
    c_x = c * math.cos(be)
    c_y = c * (math.cos(al) - math.cos(be) * math.cos(ga)) / math.sin(ga)
    c_z = math.sqrt(max(0.0, c**2 - c_x**2 - c_y**2))
    return PmgLattice(np.array([a_vec, b_vec, [c_x, c_y, c_z]]))

def _draw_supercell_boxes(view, lattice_matrix, sx, sy, sz, cell_radius=0.0):
    """Draw the unit cell (and its repeats) as edges.

    ``cell_radius`` > 0 draws each edge as a cylinder of that radius (Å), so the
    thickness is visible: WebGL ignores ``linewidth`` in most browsers and lines
    are always 1 px. With 0 the thin 1 px lines are used.
    """
    a, b, c = lattice_matrix[0], lattice_matrix[1], lattice_matrix[2]
    edge_pairs = [(0,1),(2,3),(4,5),(6,7),(0,2),(1,3),(4,6),(5,7),(0,4),(1,5),(2,6),(3,7)]
    for i in range(sx):
        for j in range(sy):
            for k in range(sz):
                tr = i*a + j*b + k*c
                corners = [tr + di*a + dj*b + dk*c for di in [0,1] for dj in [0,1] for dk in [0,1]]
                color = "black" if (i == 0 and j == 0 and k == 0) else "gray"
                for e0, e1 in edge_pairs:
                    s, en = corners[e0], corners[e1]
                    spec = {
                        "start": {"x": float(s[0]),  "y": float(s[1]),  "z": float(s[2])},
                        "end":   {"x": float(en[0]), "y": float(en[1]), "z": float(en[2])},
                        "color": color,
                    }
                    if cell_radius > 0:
                        spec.update({"radius": float(cell_radius), "fromCap": 1, "toCap": 1})
                        view.addCylinder(spec)
                    else:
                        spec["linewidth"] = 1.5
                        view.addLine(spec)

def _d_spacing(lattice_matrix, h, k, l):
    recip = 2 * np.pi * np.linalg.inv(lattice_matrix).T
    n = h*recip[0] + k*recip[1] + l*recip[2]
    return 2 * np.pi / np.linalg.norm(n)

def _compute_view_and_up_dirs(lattice_matrix, mode, uvw, hkl):
    lm = lattice_matrix
    a, b, c = lm[0], lm[1], lm[2]
    recip = 2 * np.pi * np.linalg.inv(lm).T
    a_star, b_star, c_star = recip[0], recip[1], recip[2]
    u, v, w = uvw
    h, k, l = hkl
    if h == 0 and k == 0 and l == 0:
        raise ValueError("(h k l) = (0 0 0) is invalid.")
    if u == 0 and v == 0 and w == 0:
        raise ValueError("[u v w] = [0 0 0] is invalid as an upward direction.")
    view_dir = float(h)*a_star + float(k)*b_star + float(l)*c_star
    up_dir   = float(u)*a      + float(v)*b      + float(w)*c
    return np.array(view_dir, dtype=float), np.array(up_dir, dtype=float)

def _rotate_vector_about_axis(vector, axis, angle_deg):
    v  = np.asarray(vector, dtype=float)
    ax = np.asarray(axis,   dtype=float)
    n  = np.linalg.norm(ax)
    if n < 1e-12:
        return v
    ax = ax / n
    th = np.radians(angle_deg)
    return (
        v * np.cos(th)
        + np.cross(ax, v) * np.sin(th)
        + ax * np.dot(ax, v) * (1.0 - np.cos(th))
    )

def _compute_orientation_matrix(view_dir_cart, up_dir_cart):
    vd = np.asarray(view_dir_cart, dtype=float)
    vd /= np.linalg.norm(vd)

    ud_raw = np.asarray(up_dir_cart, dtype=float)
    ud_raw = ud_raw - np.dot(ud_raw, vd) * vd
    if np.linalg.norm(ud_raw) < 1e-10:
        for cand in [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]:
            ud_raw = np.array(cand, float) - np.dot(cand, vd) * vd
            if np.linalg.norm(ud_raw) > 1e-10:
                break
    ud = ud_raw / np.linalg.norm(ud_raw)
    xd = np.cross(ud, vd)
    xd /= np.linalg.norm(xd)

    return np.array([xd, ud, vd])

def _orientation_controls(key_suffix, lattice_matrix=None):
    en_col, arrow_col = st.columns(2)
    enable = en_col.checkbox(
        "🔄 Crystallographic orientation",
        value=False,
        key=f"orient_enable_{key_suffix}",
    )
    # The controls live in placeholders that are explicitly emptied when the
    # box is unticked; otherwise the browser could keep showing the old keyed
    # widgets after they stop being rendered.
    arrow_slot = arrow_col.empty()
    slot = st.empty()
    if not enable:
        arrow_slot.empty()
        slot.empty()
        return None
    show_proj_arrow = arrow_slot.checkbox("Show projection arrow", value=True,
                                          key=f"orient_show_arrow_{key_suffix}")
    with slot.container():
        return _orientation_controls_body(key_suffix, lattice_matrix, show_proj_arrow)


def _orientation_controls_body(key_suffix, lattice_matrix, show_proj_arrow=True):
    st.session_state.setdefault(f"orient_u_{key_suffix}", 0)
    st.session_state.setdefault(f"orient_v_{key_suffix}", 0)
    st.session_state.setdefault(f"orient_w_{key_suffix}", 1)
    st.session_state.setdefault(f"orient_h_{key_suffix}", 0)
    st.session_state.setdefault(f"orient_k_{key_suffix}", 0)
    st.session_state.setdefault(f"orient_l_{key_suffix}", 1)
    st.session_state.setdefault(f"orient_roll_deg_{key_suffix}", 0.0)

    PRESETS = [
        ("a* (100)", [0, 0, 1], [1, 0, 0]),
        ("b* (010)", [1, 0, 0], [0, 1, 0]),
        ("c* (001)", [0, 1, 0], [0, 0, 1]),
    ]
    st.caption("Quick presets:")
    preset_cols = st.columns(len(PRESETS))
    _preset_fired = False
    _preset_uvw, _preset_hkl = None, None

    for col, (label, p_uvw, p_hkl) in zip(preset_cols, PRESETS):
        if col.button(label, key=f"orient_preset_{label}_{key_suffix}", width="stretch"):
            st.session_state[f"orient_u_{key_suffix}"] = p_uvw[0]
            st.session_state[f"orient_v_{key_suffix}"] = p_uvw[1]
            st.session_state[f"orient_w_{key_suffix}"] = p_uvw[2]
            st.session_state[f"orient_h_{key_suffix}"] = p_hkl[0]
            st.session_state[f"orient_k_{key_suffix}"] = p_hkl[1]
            st.session_state[f"orient_l_{key_suffix}"] = p_hkl[2]
            st.session_state[f"orient_roll_deg_{key_suffix}"] = 0.0
            st.session_state["se_stored_orient"] = {
                "active": True, "mode": "hkl",
                "uvw": p_uvw, "hkl": p_hkl, "roll_deg": 0.0,
            }
            _preset_fired = True
            _preset_uvw, _preset_hkl = p_uvw, p_hkl

    st.markdown(
        "<div style='font-weight:600;font-size:0.90rem;margin-top:8px;'>"
        "Project along the normal to (h k l)</div>",
        unsafe_allow_html=True,
    )

    col_proj, col_up = st.columns(2)
    with col_proj:
        st.markdown(
            "<div style='font-weight:600;font-size:0.85rem;margin-bottom:4px;'>"
            "Projection plane normal (h k l)</div>",
            unsafe_allow_html=True,
        )
        h = int(st.number_input("h", step=1, format="%d", key=f"orient_h_{key_suffix}"))
        k = int(st.number_input("k", step=1, format="%d", key=f"orient_k_{key_suffix}"))
        l = int(st.number_input("l", step=1, format="%d", key=f"orient_l_{key_suffix}"))
    with col_up:
        st.markdown(
            "<div style='font-weight:600;font-size:0.85rem;margin-bottom:4px;'>"
            "Upward direction [u v w]</div>",
            unsafe_allow_html=True,
        )
        u = int(st.number_input("u", step=1, format="%d", key=f"orient_u_{key_suffix}"))
        v = int(st.number_input("v", step=1, format="%d", key=f"orient_v_{key_suffix}"))
        w = int(st.number_input("w", step=1, format="%d", key=f"orient_w_{key_suffix}"))

    uvw = [u, v, w] if not _preset_fired else _preset_uvw
    hkl = [h, k, l] if not _preset_fired else _preset_hkl
    mode = "hkl"

    if all(x == 0 for x in hkl):
        st.warning("⚠️ (h k l) = (0 0 0) is not a valid projection plane.")
        return None
    if all(x == 0 for x in uvw):
        st.warning("⚠️ [u v w] = [0 0 0] is not a valid upward direction.")
        return None

    roll_key = f"orient_roll_deg_{key_suffix}"

    # Orientation matrix on the left, the Apply button right next to it.
    mat_col, apply_col = st.columns([3, 2], vertical_alignment="center")
    with mat_col:
        if lattice_matrix is not None:
            try:
                dot_cond = hkl[0]*uvw[0] + hkl[1]*uvw[1] + hkl[2]*uvw[2]
                if dot_cond != 0:
                    st.caption(
                        f"⚠️ hu+kv+lw = {dot_cond} ≠ 0: upward direction is not strictly "
                        f"in the projection plane. It will be projected onto the screen plane, "
                        f"as in VESTA."
                    )
                view_dir, up_dir = _compute_view_and_up_dirs(lattice_matrix, mode, uvw, hkl)
                M = _compute_orientation_matrix(view_dir, up_dir)
                st.markdown(
                    "<div style='font-weight:600;font-size:0.85rem;margin-top:8px;'>"
                    "Orientation matrix</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"<div style='font-family:monospace;font-size:0.80rem;background:#f4f4f4;"
                    f"padding:8px 10px;border-radius:6px;line-height:1.7;'>"
                    f"{M[0,0]:+.6f}  {M[0,1]:+.6f}  {M[0,2]:+.6f}<br>"
                    f"{M[1,0]:+.6f}  {M[1,1]:+.6f}  {M[1,2]:+.6f}<br>"
                    f"{M[2,0]:+.6f}  {M[2,1]:+.6f}  {M[2,2]:+.6f}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                try:
                    d = _d_spacing(lattice_matrix, hkl[0], hkl[1], hkl[2])
                    st.caption(f"d-spacing ({hkl[0]} {hkl[1]} {hkl[2]}): {d:.4f} Å")
                except Exception:
                    pass
                roll_val = float(st.session_state.get(roll_key, 0.0))
                if abs(roll_val) > 1e-9:
                    st.caption(f"Roll around projection axis: {roll_val:.1f}°")
            except Exception as e:
                st.caption(f"⚠️ Could not calculate orientation: {e}")

    with apply_col:
        apply = st.button(
            "Apply orientation",
            key=f"orient_apply_{key_suffix}",
            type="primary",
            width="stretch",
        )
    st.caption("Projection normal points out of the screen · [u v w] is the upward direction.")

    return (mode, uvw, hkl, (apply or _preset_fired),
            float(st.session_state.get(roll_key, 0.0)), show_proj_arrow)

def _make_supercell_xyz(atoms, structure, sx, sy, sz, norm_lat=None):
    lat = norm_lat if norm_lat is not None else structure.lattice
    lm = lat.matrix
    rows = []
    for ai in range(sx):
        for bi in range(sy):
            for ci in range(sz):
                tr = ai*lm[0] + bi*lm[1] + ci*lm[2]
                for atom in atoms:
                    cart = lat.get_cartesian_coords([atom["x"], atom["y"], atom["z"]]) + tr
                    rows.append(f"{atom['element']} {cart[0]:.6f} {cart[1]:.6f} {cart[2]:.6f}")
    return "\n".join([str(len(rows)), f"Supercell {sx}x{sy}x{sz}"] + rows)

def _get_wyckoffs(structure):
    try:
        sga = SpacegroupAnalyzer(structure, symprec=0.1)
        return sga.get_symmetry_dataset().wyckoffs
    except Exception:
        return ["-"] * len(structure.sites)

# Above this size the space-group search of the displayed cell is skipped to
# keep large super-cells responsive.
_SG_MAX_SITES = 500


def _normalize_sg_label(label):
    return "".join(str(label or "").split()).replace("_", "").upper()


def _displayed_space_group(preview_struct, structure, selected_file):
    """Space group label describing the structure that is actually shown.

    With the symmetry search on, the displayed cell is the standardized one,
    so the symbol declared in the CIF (e.g. a non-standard setting such as
    'F 1 1 2/m') no longer describes it and the detected one is shown instead.
    """
    cif_sg = format_cif_space_group(_cif_space_group_info(structure, selected_file))
    if use_structures_as_is() or len(preview_struct) > _SG_MAX_SITES:
        return cif_sg
    try:
        sga = SpacegroupAnalyzer(preview_struct)
        detected = (f"{sga.get_space_group_symbol()} "
                    f"(#{sga.get_space_group_number()})")
    except Exception:
        return cif_sg
    if cif_sg and _normalize_sg_label(cif_sg) != _normalize_sg_label(detected):
        return f"{detected} · file: {cif_sg}"
    return detected


def _cif_space_group_info(structure, selected_file):
    """Space group declared inside the CIF the structure was loaded from.

    Returns None for non-CIF sources and for CIFs that only declare P1.
    """
    candidates = [structure, st.session_state.get("full_structures", {}).get(selected_file)]
    for src in candidates:
        try:
            info = getattr(src, "properties", {}).get("cif_space_group")
        except Exception:
            info = None
        if info:
            return info

    cached = st.session_state.setdefault("cif_space_groups", {})
    if selected_file in cached:
        return cached[selected_file]

    info = None
    if str(selected_file).lower().endswith(".cif"):
        for uf in st.session_state.get("uploaded_files", []):
            if getattr(uf, "name", None) == selected_file:
                try:
                    data = uf.getvalue()
                    info = extract_cif_space_group(
                        data.decode("utf-8", errors="ignore")
                        if isinstance(data, bytes) else str(data)
                    )
                except Exception:
                    info = None
                break
    cached[selected_file] = info
    return info

def _load_atoms_from_structure(structure):
    wyckoffs = _get_wyckoffs(structure)
    atoms = []
    for i, site in enumerate(structure.sites):
        frac = site.frac_coords
        for sp, occ in site.species.items():
            atoms.append({
                "element": sp.symbol,
                "occ":      round(float(occ), 4),
                "x":        round(float(frac[0]), 5),
                "y":        round(float(frac[1]), 5),
                "z":        round(float(frac[2]), 5),
                "wyckoff":  wyckoffs[i],
                "site_idx": i,
            })
    return atoms

def _rebuild_structure_from_atoms(atoms, lattice):
    site_groups = {}
    for atom in atoms:
        key = (round(atom["x"], 5), round(atom["y"], 5), round(atom["z"], 5))
        site_groups.setdefault(key, []).append(atom)
    new_struct = Structure(lattice, [], [])
    for (x, y, z), group in site_groups.items():
        species_dict = {}
        for atom in group:
            el = atom["element"]
            species_dict[el] = species_dict.get(el, 0.0) + atom["occ"]
        new_struct.append(
            species=species_dict,
            coords=(x, y, z),
            coords_are_cartesian=False,
            properties={"wyckoff": group[0].get("wyckoff", "-")},
        )
    return new_struct

def _get_unique_wyckoff_atoms(atoms):
    seen = {}
    unique = []
    for atom in atoms:
        key = (atom["wyckoff"], atom["element"])
        if key not in seen:
            seen[key] = {"atom": atom, "count": 1}
        else:
            seen[key]["count"] += 1
    for val in seen.values():
        entry = dict(val["atom"])
        entry["wyckoff_count"] = val["count"]
        unique.append(entry)
    return unique

def _propagate_wyckoff_change(atoms, original_wyckoff, original_element, changed_fields):
    result = []
    for atom in atoms:
        a = dict(atom)
        if a["wyckoff"] == original_wyckoff and a["element"] == original_element:
            a.update(changed_fields)
        result.append(a)
    return result

def _get_ordered_structure(export_struct):
    return Structure(
        export_struct.lattice,
        [max(site.species.items(), key=lambda x: x[1])[0] for site in export_struct],
        [site.frac_coords for site in export_struct],
    )

_COVALENT_RADII = {
    "H":0.31,"He":0.28,"Li":1.28,"Be":0.96,"B":0.84,"C":0.76,"N":0.71,"O":0.66,
    "F":0.57,"Ne":0.58,"Na":1.66,"Mg":1.41,"Al":1.21,"Si":1.11,"P":1.07,"S":1.05,
    "Cl":1.02,"Ar":1.06,"K":2.03,"Ca":1.76,"Sc":1.70,"Ti":1.60,"V":1.53,"Cr":1.39,
    "Mn":1.61,"Fe":1.52,"Co":1.50,"Ni":1.24,"Cu":1.32,"Zn":1.22,"Ga":1.22,"Ge":1.20,
    "As":1.19,"Se":1.20,"Br":1.20,"Kr":1.16,"Rb":2.20,"Sr":1.95,"Y":1.90,"Zr":1.75,
    "Nb":1.64,"Mo":1.54,"Tc":1.47,"Ru":1.46,"Rh":1.42,"Pd":1.39,"Ag":1.45,"Cd":1.44,
    "In":1.42,"Sn":1.39,"Sb":1.39,"Te":1.38,"I":1.39,"Xe":1.40,"Cs":2.44,"Ba":2.15,
    "La":2.07,"Ce":2.04,"Pr":2.03,"Nd":2.01,"Pm":1.99,"Sm":1.98,"Eu":1.98,"Gd":1.96,
    "Tb":1.94,"Dy":1.92,"Ho":1.92,"Er":1.89,"Tm":1.90,"Yb":1.87,"Lu":1.87,"Hf":1.75,
    "Ta":1.70,"W":1.62,"Re":1.51,"Os":1.44,"Ir":1.41,"Pt":1.36,"Au":1.36,"Hg":1.32,
    "Tl":1.45,"Pb":1.46,"Bi":1.48,"Po":1.40,"At":1.50,"Rn":1.50,
}

# Bond search is O(N² · 27) in pure Python, and a cell shrunk below the bond
# lengths makes every atom pair "bonded". Beyond these limits the search or the
# py3Dmol scene (two cylinders per bond) can exhaust memory, so bonds are skipped.
MAX_BOND_ATOMS = 1500
MAX_DRAWN_BONDS = 10_000

def _compute_bonds_cartesian(cart_positions, elements, lattice_matrix, tolerance=1.15, include_pbc=True):
    n = len(cart_positions)
    if n == 0:
        return [], []
    carts = np.array(cart_positions, dtype=float)

    image_offsets = [(0, 0, 0)]
    if include_pbc:
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for dk in (-1, 0, 1):
                    if (di, dj, dk) != (0, 0, 0):
                        image_offsets.append((di, dj, dk))

    bonds = []
    image_atoms_dict = {}
    for i in range(n):
        ri = _COVALENT_RADII.get(elements[i], 1.5)
        for j in range(n):
            rj = _COVALENT_RADII.get(elements[j], 1.5)
            r_max = (ri + rj) * tolerance
            for di, dj, dk in image_offsets:
                if di == 0 and dj == 0 and dk == 0 and j <= i:
                    continue
                offset = (di * lattice_matrix[0] +
                          dj * lattice_matrix[1] +
                          dk * lattice_matrix[2])
                p2 = carts[j] + offset
                dist = np.linalg.norm(p2 - carts[i])
                if 0.1 < dist < r_max:
                    bonds.append((carts[i].copy(), p2.copy(), elements[i], elements[j]))
                    if (di, dj, dk) != (0, 0, 0):
                        key = tuple(np.round(p2, 3))
                        if key not in image_atoms_dict:
                            image_atoms_dict[key] = (p2.copy(), elements[j])
    return bonds, list(image_atoms_dict.values())

MAX_DRAWN_POLYHEDRA = 2000
MAX_POLY_EDGE_CYLINDERS = 4000


@st.cache_data(show_spinner=False, max_entries=20)
def _cached_coordination(sites, lattice_rows, center, ligand, method, value):
    return analyze_coordination(sites, lattice_rows, center, ligand, method, value)


def _sites_for_coordination(atoms):
    """One (element, fx, fy, fz) per site — the dominant element of a
    disordered site — as a hashable tuple for the cached analysis."""
    groups = {}
    for a in atoms:
        key = (round(a["x"], 5), round(a["y"], 5), round(a["z"], 5))
        comp = groups.setdefault(key, {})
        comp[a["element"]] = comp.get(a["element"], 0.0) + float(a.get("occ", 1.0))
    return tuple((max(comp, key=comp.get), *key) for key, comp in groups.items())


def _default_poly_elements(elements):
    """Central atom and neighbours to start with: the most electronegative
    element as the neighbours, the next one as the centre (Ti–O in SrTiO3)."""
    from pymatgen.core import Element

    def _x(e):
        try:
            x = Element(e).X
            return x if np.isfinite(x) else 0.0
        except Exception:
            return 0.0
    by_x = sorted(elements, key=_x, reverse=True)
    ligand = by_x[0]
    center = by_x[1] if len(by_x) > 1 else by_x[0]
    return center, ligand


def _add_polyhedra_to_view(view, placements, color, opacity):
    """Draw the polyhedra as one mesh (cheap for many polyhedra) plus edges.

    ``placements`` — list of (centre in display coords, mesh, orient matrix);
    a mesh is ([(a, b, c, normal), ...], [(p, q), ...]) relative to the centre.
    """
    verts, norms, faces, edges = [], [], [], []
    for centre, (tris, mesh_edges), rot in placements:
        for a, b, c, n in tris:
            n_d = rot @ n
            base = len(verts)
            for p in (a, b, c):
                q = centre + rot @ p
                verts.append({"x": float(q[0]), "y": float(q[1]), "z": float(q[2])})
                norms.append({"x": float(n_d[0]), "y": float(n_d[1]), "z": float(n_d[2])})
            faces.extend([base, base + 1, base + 2])
        for p, q in mesh_edges:
            edges.append((centre + rot @ p, centre + rot @ q))
    if faces:
        view.addCustom({"vertexArr": verts, "normalArr": norms, "faceArr": faces,
                        "color": color, "opacity": float(opacity)})
    edge_color = _shade_hex(color, 0.55)
    use_cyl = len(edges) <= MAX_POLY_EDGE_CYLINDERS
    for p, q in edges:
        spec = {"start": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])},
                "end": {"x": float(q[0]), "y": float(q[1]), "z": float(q[2])},
                "color": edge_color}
        if use_cyl:
            spec.update({"radius": 0.025, "fromCap": 1, "toCap": 1})
            view.addCylinder(spec)
        else:
            view.addLine(spec)


def _shade_hex(hex_color, factor):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#{:02x}{:02x}{:02x}".format(*(max(0, min(255, int(c * factor))) for c in (r, g, b)))


def _poly_set_label(settings):
    """'Ti–O · nearest shell 1.50 · 2 atoms' for a kept polyhedra set."""
    center, ligand, method, value, _opacity, only = settings
    lig = "X" if ligand == ANY_ELEMENT else ligand
    if method == "Nearest shell":
        how = f"nearest shell ×{value:.2f}"
    elif method == "Fixed cutoff":
        how = f"cutoff {value:.2f} Å"
    else:
        how = "CrystalNN"
    which = "all atoms" if not only else f"{len(only)} atom{'s' if len(only) != 1 else ''}"
    return f"{center}–{lig} · {how} · {which}"


def _keep_poly_set(kept_key, settings):
    kept = st.session_state.setdefault(kept_key, [])
    if settings not in kept:
        kept.append(settings)


def _unkeep_poly_set(kept_key, index):
    kept = st.session_state.get(kept_key, [])
    if 0 <= index < len(kept):
        kept.pop(index)


def _render_coordination_table(poly_data):
    """Summary of the environments, one row per set of equivalent centres."""
    result, center, ligand = poly_data["result"], poly_data["center"], poly_data["ligand"]
    lig = "any element" if ligand == ANY_ELEMENT else ligand
    st.markdown(f"##### 🔷 Coordination of {center} by {lig}")
    if not result["envs"]:
        st.info(f"No {center} sites found.")
        return
    if result["skipped"]:
        st.warning(f"⚠️ Only the first {len(result['envs']):,} {center} sites were analysed "
                   f"({result['skipped']:,} more were skipped to keep the app responsive).")
    rows = summary_rows(result["envs"], center)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        "**Match** compares the environment with the ideal shape (1 = ideal; pymatgen "
        "LocalStructOrderParams), **Next best** is the second closest shape. "
        "**Count** = number of symmetry-equivalent sites with this environment. "
        "**Δ** = bond-length distortion index (Baur), "
        "**⟨λ⟩** = quadratic elongation and **σ²** = bond-angle variance "
        "(Robinson et al.; octahedra and tetrahedra only, 1 and 0 for ideal ones).")


def _add_bonds_to_view(view, bonds, bond_radius=0.08):
    for p1, p2, el1, el2 in bonds:
        mid = (p1 + p2) * 0.5
        c1 = jmol_colors.get(el1, "#CCCCCC")
        c2 = jmol_colors.get(el2, "#CCCCCC")
        view.addCylinder({
            "start": {"x": float(p1[0]),  "y": float(p1[1]),  "z": float(p1[2])},
            "end":   {"x": float(mid[0]), "y": float(mid[1]), "z": float(mid[2])},
            "radius": bond_radius, "fromCap": False, "toCap": False, "color": c1,
        })
        view.addCylinder({
            "start": {"x": float(mid[0]), "y": float(mid[1]), "z": float(mid[2])},
            "end":   {"x": float(p2[0]),  "y": float(p2[1]),  "z": float(p2[2])},
            "radius": bond_radius, "fromCap": False, "toCap": False, "color": c2,
        })

def _expand_boundary_frac(frac, tol=1e-3):
    """Return all periodic corner/edge/face images of a fractional coordinate
    that lies on a cell boundary (a component ~0 or ~1).

    An atom sitting exactly on a corner/edge/face of the unit cell has one or
    more fractional components equal to 0 or 1. Crystallographic viewers (e.g.
    VESTA) draw such atoms on every equivalent corner/edge/face. For each axis
    whose value is ~0 we also emit the image at value+1, and for ~1 the image
    at value-1; the Cartesian product over the three axes yields all images.
    """
    axis_vals = []
    for f in frac:
        vals = [f]
        if abs(f) < tol:
            vals.append(f + 1.0)
        elif abs(f - 1.0) < tol:
            vals.append(f - 1.0)
        axis_vals.append(vals)
    images = []
    for xv in axis_vals[0]:
        for yv in axis_vals[1]:
            for zv in axis_vals[2]:
                images.append((xv, yv, zv))
    return images

def _add_wedge(view, center, radius, phi0, phi1, color, n_phi, n_theta):
    """Add one azimuthal wedge (lune) of a sphere as a custom mesh."""
    c = np.asarray(center, dtype=float)
    two_pi = 2.0 * np.pi
    n_seg = max(2, int(round(n_phi * (phi1 - phi0) / two_pi)))
    verts, normals = [], []
    grid = []
    for i in range(n_theta + 1):
        th = np.pi * i / n_theta
        st_, ct = np.sin(th), np.cos(th)
        row = []
        for j in range(n_seg + 1):
            ph = phi0 + (phi1 - phi0) * j / n_seg
            nrm = np.array([st_ * np.cos(ph), st_ * np.sin(ph), ct])
            p = c + radius * nrm
            verts.append({"x": float(p[0]), "y": float(p[1]), "z": float(p[2])})
            normals.append({"x": float(nrm[0]), "y": float(nrm[1]), "z": float(nrm[2])})
            row.append(len(verts) - 1)
        grid.append(row)
    faces = []
    for i in range(n_theta):
        for j in range(n_seg):
            a, b = grid[i][j], grid[i][j + 1]
            cc, d = grid[i + 1][j], grid[i + 1][j + 1]
            faces += [a, cc, b, b, cc, d]
    view.addCustom({"vertexArr": verts, "normalArr": normals,
                    "faceArr": faces, "color": color})

def _add_cap(view, center, radius, phi, color, n_theta, flip=False):
    """Add the flat half-disk that closes a wedge's meridian cut plane."""
    c = np.asarray(center, dtype=float)
    nrm = np.array([np.sin(phi), -np.cos(phi), 0.0])
    if flip:
        nrm = -nrm
    nd = {"x": float(nrm[0]), "y": float(nrm[1]), "z": float(nrm[2])}
    verts = [{"x": float(c[0]), "y": float(c[1]), "z": float(c[2])}]
    normals = [nd]
    for i in range(n_theta + 1):
        th = np.pi * i / n_theta
        p = c + radius * np.array([np.sin(th) * np.cos(phi),
                                   np.sin(th) * np.sin(phi), np.cos(th)])
        verts.append({"x": float(p[0]), "y": float(p[1]), "z": float(p[2])})
        normals.append(nd)
    faces = []
    for i in range(1, n_theta + 1):
        faces += [0, i, i + 1]
    view.addCustom({"vertexArr": verts, "normalArr": normals,
                    "faceArr": faces, "color": color})

def _add_pie_sphere(view, center, radius, color_fracs, n_phi=32, n_theta=14):
    """Draw a sphere split into azimuthal color wedges sized by occupancy.

    ``color_fracs`` is a list of (color, fraction) pairs. Wedge angular width
    is 360°×fraction, so if the fractions sum to less than 1 (a vacancy) the
    remaining arc is left open and the exposed cut faces are capped.
    """
    total = sum(max(0.0, f) for _, f in color_fracs)
    if total <= 1e-6:
        return
    two_pi = 2.0 * np.pi
    phi = 0.0
    first_color = last_color = None
    for color, frac in color_fracs:
        if frac <= 0:
            continue
        if first_color is None:
            first_color = color
        last_color = color
        phi_end = phi + two_pi * frac
        _add_wedge(view, center, radius, phi, phi_end, color, n_phi, n_theta)
        phi = phi_end
    if total < 0.999 and first_color is not None:
        _add_cap(view, center, radius, 0.0, first_color, n_theta, flip=False)
        _add_cap(view, center, radius, two_pi * total, last_color, n_theta, flip=True)

def _render_py3dmol(atoms, structure, base_atom_size, show_lattice_vectors,
                    use_orthographic, show_atom_labels, orientation_result,
                    show_bonds=False, bonds_pbc=True, bond_tolerance=1.15,
                    bond_radius=0.08, show_bond_lengths=False, roll_key=None,
                    show_partial_occ=False, fill_boundary=False, repeat=(1, 1, 1),
                    polyhedra=None, show_abc_arrows=True, cell_radius=0.02):

    active_orient = None
    show_success  = False
    sx, sy, sz = (int(n) for n in repeat)

    if orientation_result is not None:
        mode, uvw, hkl, apply_btn, roll_deg, show_proj_arrow = orientation_result

        if apply_btn:
            active_orient = {
                "active": True, "mode": "hkl",
                "uvw": uvw, "hkl": hkl, "roll_deg": roll_deg,
            }
            st.session_state["se_stored_orient"] = active_orient
            show_success = True
        else:
            stored = st.session_state.get("se_stored_orient", {})
            if stored.get("active"):
                active_orient = stored
    else:
        stored = st.session_state.get("se_stored_orient", {})
        if stored.get("active"):
            active_orient = stored

    norm_lat = _vesta_lattice(structure.lattice)
    raw_lm   = norm_lat.matrix

    orientation_applied = False
    orient_matrix = np.eye(3)
    display_lm    = raw_lm.copy()

    if active_orient is not None and active_orient.get("active"):
        try:
            uvw_a  = active_orient["uvw"]
            hkl_a  = active_orient["hkl"]
            roll_a = float(active_orient.get("roll_deg", 0.0))

            view_dir, up_dir = _compute_view_and_up_dirs(raw_lm, "hkl", uvw_a, hkl_a)

            if abs(roll_a) > 1e-12:
                up_dir = _rotate_vector_about_axis(up_dir, view_dir, roll_a)

            orient_matrix = _compute_orientation_matrix(view_dir, up_dir)
            display_lm    = np.array([orient_matrix @ v for v in raw_lm])
            orientation_applied = True
            proj_hkl = tuple(int(x) for x in hkl_a)
            proj_dir_display = orient_matrix @ (view_dir / np.linalg.norm(view_dir))

            if show_success:
                st.success("Orientation applied.")
        except Exception as e:
            orientation_applied = False
            orient_matrix = np.eye(3)
            display_lm    = raw_lm.copy()
            if show_success:
                st.error(f"Orientation failed: {e}")

    def _dc(cart_raw):
        return orient_matrix @ np.asarray(cart_raw, dtype=float)

    # Group atom entries into crystallographic sites (same fractional coords)
    # so mixed / fractional occupancy can be rendered as a single split sphere.
    site_map = {}
    for atom in atoms:
        key = (round(atom["x"], 4), round(atom["y"], 4), round(atom["z"], 4))
        if key not in site_map:
            site_map[key] = {"frac": (atom["x"], atom["y"], atom["z"]),
                             "comp": {}, "order": []}
        rec = site_map[key]
        el = atom["element"]
        if el not in rec["comp"]:
            rec["comp"][el] = 0.0
            rec["order"].append(el)
        rec["comp"][el] += float(atom.get("occ", 1.0))

    sphere_radius = base_atom_size / 30
    rows = []
    pie_jobs = []  # (cart_display, [(color, frac), ...])
    drawn_keys = set()  # rounded display positions of the drawn atoms

    for rec in site_map.values():
        comp, order = rec["comp"], rec["order"]
        total = sum(comp.values())
        is_partial = show_partial_occ and (len(order) > 1 or total < 0.999)
        frac_images = _expand_boundary_frac(rec["frac"]) if fill_boundary else [rec["frac"]]

        for ai in range(sx):
            for bi in range(sy):
                for ci in range(sz):
                    tr_raw = ai*raw_lm[0] + bi*raw_lm[1] + ci*raw_lm[2]
                    for f in frac_images:
                        cart_raw = norm_lat.get_cartesian_coords(list(f)) + tr_raw
                        cart = _dc(cart_raw)
                        drawn_keys.add(tuple(np.round(cart, 2)))
                        if is_partial:
                            color_fracs = [(jmol_colors.get(el, "#CCCCCC"), comp[el])
                                           for el in order]
                            pie_jobs.append((cart, color_fracs))
                        else:
                            for el in order:
                                rows.append(f"{el} {cart[0]:.6f} {cart[1]:.6f} {cart[2]:.6f}")

    # Coordination polyhedra around every drawn centre (all repeated cells,
    # boundary images included when those are shown). Ligands lying outside
    # the drawn cell are added as atoms, so every vertex carries its atom.
    poly_draw, poly_labels = [], []   # (placements, colour, opacity) per set
    n_poly_total = 0
    for pset in (polyhedra or []):
        poly_placements = []
        only = pset.get("only")
        if only is not None:
            # only the chosen atoms (any of their corner/edge/face copies),
            # each in the first cell only
            def _chosen_images(frac):
                return [im for im in _expand_boundary_frac(frac)
                        if any(np.allclose(im, o, atol=1e-4) for o in only)]
            envs = [e for e in pset["result"]["envs"]
                    if e["mesh"][0] and _chosen_images(e["frac"])]
        else:
            shown_sites = {k for k in site_map}
            envs = [e for e in pset["result"]["envs"]
                    if e["mesh"][0] and tuple(round(x, 4) for x in e["frac"]) in shown_sites]
        for env in envs:
            if only is not None:
                frac_images, reps = _chosen_images(env["frac"]), (1, 1, 1)
                for _im in frac_images:
                    c_cart = _dc(norm_lat.get_cartesian_coords(list(_im)))
                    c_key = tuple(np.round(c_cart, 2))
                    if c_key not in drawn_keys:  # centre hidden, e.g. asymmetric unit view
                        drawn_keys.add(c_key)
                        rows.append(f"{pset['center']} " + " ".join(f"{v:.6f}" for v in c_cart))
            else:
                frac_images = _expand_boundary_frac(env["frac"]) if fill_boundary else [env["frac"]]
                reps = (sx, sy, sz)
            for ai in range(reps[0]):
                for bi in range(reps[1]):
                    for ci in range(reps[2]):
                        tr_raw = ai*raw_lm[0] + bi*raw_lm[1] + ci*raw_lm[2]
                        for f in frac_images:
                            if n_poly_total >= MAX_DRAWN_POLYHEDRA:
                                break
                            n_poly_total += 1
                            c_raw = norm_lat.get_cartesian_coords(list(f)) + tr_raw
                            poly_placements.append((_dc(c_raw), env["mesh"], orient_matrix))
                            for v, el in zip(env["vectors"], env["ligand_elements"]):
                                p = _dc(c_raw + v)
                                key = tuple(np.round(p, 2))
                                if key not in drawn_keys:
                                    drawn_keys.add(key)
                                    rows.append(f"{el} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
        colour = jmol_colors.get(pset["center"], "#9ca3af")
        poly_draw.append((poly_placements, colour, pset.get("opacity", 0.5)))
        lig = pset["ligand"]
        poly_labels.append((f"{pset['center']}–{'X' if lig == ANY_ELEMENT else lig} polyhedra",
                            colour))
    if n_poly_total >= MAX_DRAWN_POLYHEDRA:
        st.warning(f"⚠️ Only the first {MAX_DRAWN_POLYHEDRA:,} polyhedra are drawn. "
                   "Reduce the supercell repeats or the number of polyhedra sets.")

    xyz_str = "\n".join([str(len(rows)), f"py3Dmol {sx}x{sy}x{sz}"] + rows)

    view = py3Dmol.view(width=900, height=700)
    view.addModel(xyz_str, "xyz")
    view.setStyle({"model": 0}, {"sphere": {"radius": sphere_radius, "colorscheme": "Jmol"}})

    for cart, color_fracs in pie_jobs:
        _add_pie_sphere(view, cart, sphere_radius, color_fracs)

    for poly_placements, colour, opacity in poly_draw:
        if poly_placements:
            _add_polyhedra_to_view(view, poly_placements, colour, opacity)

    if show_bonds:
        bond_carts_raw = []
        bond_els       = []
        if sx == 1 and sy == 1 and sz == 1:
            for atom in atoms:
                bond_carts_raw.append(norm_lat.get_cartesian_coords(
                    [atom["x"], atom["y"], atom["z"]]
                ))
                bond_els.append(atom["element"])
            bond_lm = raw_lm
        else:
            for ai in range(sx):
                for bi in range(sy):
                    for ci in range(sz):
                        tr = ai*raw_lm[0] + bi*raw_lm[1] + ci*raw_lm[2]
                        for atom in atoms:
                            bond_carts_raw.append(
                                norm_lat.get_cartesian_coords(
                                    [atom["x"], atom["y"], atom["z"]]
                                ) + tr
                            )
                            bond_els.append(atom["element"])
            bond_lm = np.array([sx*raw_lm[0], sy*raw_lm[1], sz*raw_lm[2]])

        if len(bond_carts_raw) > MAX_BOND_ATOMS:
            st.warning(f"⚠️ Bonds not drawn: {len(bond_carts_raw):,} atoms exceed the limit of "
                       f"{MAX_BOND_ATOMS:,} for the bond search. Reduce the supercell repeats.")
            bonds_raw, image_atoms_raw = [], []
        else:
            bonds_raw, image_atoms_raw = _compute_bonds_cartesian(
                bond_carts_raw, bond_els, bond_lm,
                tolerance=bond_tolerance, include_pbc=bonds_pbc,
            )
        if len(bonds_raw) > MAX_DRAWN_BONDS:
            st.warning(f"⚠️ Bonds not drawn: {len(bonds_raw):,} bonds found (limit {MAX_DRAWN_BONDS:,}). "
                       f"Check that the lattice parameters are not too small, or lower the bond tolerance.")
            bonds_raw, image_atoms_raw = [], []

        bonds_display = [(_dc(p1), _dc(p2), el1, el2) for p1, p2, el1, el2 in bonds_raw]
        _add_bonds_to_view(view, bonds_display, bond_radius=bond_radius)

        if show_bond_lengths:
            for (p1_raw, p2_raw, el1, el2), (p1_d, p2_d, _, _) in zip(bonds_raw, bonds_display):
                length = float(np.linalg.norm(p2_raw - p1_raw))
                mid_d  = (p1_d + p2_d) * 0.5
                view.addLabel(f"{length:.3f} Å", {
                    "position": {"x": float(mid_d[0]), "y": float(mid_d[1]), "z": float(mid_d[2])},
                    "backgroundColor": "white", "fontColor": "black",
                    "fontSize": 10, "borderThickness": 0.5, "borderColor": "grey",
                })

        if bonds_pbc and image_atoms_raw:
            ghost_lines = [str(len(image_atoms_raw)), "ghost atoms"]
            for cart_raw, el in image_atoms_raw:
                cart = _dc(cart_raw)
                ghost_lines.append(f"{el} {float(cart[0]):.6f} {float(cart[1]):.6f} {float(cart[2]):.6f}")
            ghost_xyz = "\n".join(ghost_lines)
            view.addModel(ghost_xyz, "xyz")
            view.setStyle(
                {"model": 1},
                {"sphere": {"radius": base_atom_size / 30, "colorscheme": "Jmol", "opacity": 0.45}},
            )

    if np.linalg.det(raw_lm) > 1e-6 and show_lattice_vectors:
        _draw_supercell_boxes(view, display_lm, sx, sy, sz, cell_radius=cell_radius)
        for vec, raw_vec, col, lbl in zip(
            [display_lm[0], display_lm[1], display_lm[2]] if show_abc_arrows else [],
            [raw_lm[0],     raw_lm[1],     raw_lm[2]],
            ["red", "green", "blue"],
            [f"a={np.linalg.norm(raw_lm[0]):.3f}Å",
             f"b={np.linalg.norm(raw_lm[1]):.3f}Å",
             f"c={np.linalg.norm(raw_lm[2]):.3f}Å"],
        ):
            view.addArrow({
                "start": {"x": 0.0, "y": 0.0, "z": 0.0},
                "end":   {"x": float(vec[0]), "y": float(vec[1]), "z": float(vec[2])},
                "color": col, "radius": 0.1,
            })
            view.addLabel(lbl, {
                "position": {"x": float(vec[0])*1.1, "y": float(vec[1])*1.1, "z": float(vec[2])*1.1},
                "backgroundColor": col, "fontColor": "white", "fontSize": 12,
            })

    # Projection axis (normal to (h k l)) while the orientation option is on.
    # It points out of the screen, so it shows end-on until the view is rotated.
    proj_label = None
    if orientation_applied and orientation_result is not None and show_proj_arrow:
        cell_center = 0.5 * (sx * display_lm[0] + sy * display_lm[1] + sz * display_lm[2])
        half_len = 0.75 * max(np.linalg.norm(sx * display_lm[0]),
                              np.linalg.norm(sy * display_lm[1]),
                              np.linalg.norm(sz * display_lm[2]))
        p_start = cell_center - half_len * proj_dir_display
        p_end = cell_center + half_len * proj_dir_display
        proj_label = "({} {} {}) normal".format(*proj_hkl)
        view.addArrow({
            "start": {"x": float(p_start[0]), "y": float(p_start[1]), "z": float(p_start[2])},
            "end":   {"x": float(p_end[0]),   "y": float(p_end[1]),   "z": float(p_end[2])},
            "color": "#c026d3", "radius": 0.12, "radiusRatio": 2.2, "mid": 0.85,
        })
        view.addLabel(proj_label, {
            "position": {"x": float(p_end[0]), "y": float(p_end[1]), "z": float(p_end[2])},
            "backgroundColor": "#c026d3", "fontColor": "white", "fontSize": 12,
        })

    if show_atom_labels:
        if len(site_map) <= 200:
            for site_no, rec in enumerate(site_map.values()):
                comp, order = rec["comp"], rec["order"]
                total = sum(comp.values())
                is_partial = len(order) > 1 or total < 0.999
                if is_partial:
                    # one field per site: element/occupancy ratio + any vacancy
                    parts = [f"{el} {comp[el]:.2f}" for el in order]
                    if total < 0.999:
                        parts.append(f"vac {max(0.0, 1.0 - total):.2f}")
                    text = " / ".join(parts)
                else:
                    text = f"{order[0]}{site_no + 1}"
                cart = _dc(norm_lat.get_cartesian_coords(list(rec["frac"])))
                view.addLabel(text, {
                    "position": {"x": float(cart[0]), "y": float(cart[1]), "z": float(cart[2])},
                    "backgroundColor": "white", "fontColor": "black", "fontSize": 12,
                    "borderThickness": 1, "borderColor": "grey",
                })
        else:
            st.warning("Too many sites for labeling (>200). Labels disabled.")

    if use_orthographic:
        view.setProjection("orthogonal")
        view.setCameraParameters({"orthographic": True})
    else:
        view.setProjection("perspective")
        view.setCameraParameters({"orthographic": False})

    view.zoomTo()
    if orientation_applied:
        total = sx * sy * sz
        zoom = 1.1 if total == 1 else (0.9 if total <= 8 else (0.8 if total <= 27 else 0.7))
        view.zoom(zoom)
    else:
        view.zoom(1.1)
        view.rotate(10, "x")

    html_content = view._make_html()

    # Element legend drawn over the viewer's top-right corner (the structure is
    # centred, so that corner is free). Each entry is a shaded sphere in the
    # Jmol colour, matching how the atoms look in the 3D view. The panel ignores
    # the mouse so rotating / zooming still works when the cursor is over it.
    def _shade(hex_color, factor):
        h = hex_color.lstrip("#")
        r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
        return "#{:02x}{:02x}{:02x}".format(*(max(0, min(255, int(c * factor))) for c in (r, g, b)))

    elements_present = sorted(set(a["element"] for a in atoms))
    legend_items = []
    for e in elements_present:
        col = jmol_colors.get(e, "#CCCCCC")
        legend_items.append(
            "<div style='display:flex;align-items:center;gap:10px;margin:5px 0;'>"
            "<div style='width:30px;height:30px;border-radius:50%;flex:none;"
            f"background:radial-gradient(circle at 35% 30%, {_shade(col, 1.08)} 0%, {_shade(col, 0.88)} 35%, "
            f"{_shade(col, 0.62)} 75%, {_shade(col, 0.40)} 100%);"
            "box-shadow:1px 2px 4px rgba(0,0,0,0.35);'></div>"
            f"<span style='font-weight:700;font-size:17px;color:#1f2937;'>{e}</span></div>"
        )
    legend_html = (
        "<div style='position:absolute;top:12px;right:12px;pointer-events:none;"
        "background:rgba(255,255,255,0.85);border:1px solid #d1d5db;border-radius:10px;"
        "padding:10px 14px;max-width:230px;max-height:640px;overflow:hidden;"
        "font-family:sans-serif;box-shadow:0 2px 6px rgba(0,0,0,0.12);'>"
        + "".join(legend_items)
        + "".join(
            "<div style='display:flex;align-items:center;gap:10px;margin:5px 0;'>"
            "<span style='display:inline-block;width:30px;height:30px;flex:none;"
            f"background:linear-gradient(135deg, {_shade(colour, 1.05)} 0%, {_shade(colour, 0.70)} 100%);"
            "opacity:0.8;clip-path:polygon(50% 0,100% 50%,50% 100%,0 50%);'></span>"
            f"<span style='font-weight:700;font-size:17px;color:#1f2937;'>{label}</span></div>"
            for label, colour in poly_labels)
        + ("<div style='margin-top:8px;font-size:13px;color:#1f2937;display:flex;align-items:center;gap:8px;'>"
           "<span style='color:#c026d3;font-size:20px;font-weight:700;'>⊙</span>"
           f"<span>Projection along <b>{proj_label}</b> (out of screen)</span></div>"
           if proj_label else "")
        + "<div style='margin-top:10px;padding-top:8px;border-top:1px solid #e5e7eb;"
          "font-size:12px;line-height:1.5;color:#4b5563;'>"
          "🖱️ Left click + drag to rotate<br>Scroll to zoom<br>Middle click + drag to pan</div>"
        "</div>"
    )
    st.iframe(
        f"<div style='position:relative;display:flex;justify-content:center;border:2px solid #333;"
        f"border-radius:10px;overflow:hidden;background-color:#f8f9fa;'>{html_content}{legend_html}</div>",
        height=720,
    )
    # st.iframe runs urllib's urlsplit on an HTML string to see whether it is a
    # URL, and urlsplit caches its last 128 inputs. py3Dmol makes every page
    # unique, so each rerun would pin another copy of the viewer in memory.
    import urllib.parse
    _clear = getattr(urllib.parse.urlsplit, "cache_clear", None)  # Python 3.11+
    if _clear is not None:
        _clear()

    if roll_key is not None and orientation_result is not None:
        new_roll = st.slider(
            "↻ Roll around projection axis (°)",
            min_value=0.0, max_value=360.0,
            value=float(st.session_state.get(roll_key, 0.0)),
            step=0.5,
            key=f"{roll_key}_slider",
        )
        if abs(new_roll - float(st.session_state.get(roll_key, 0.0))) > 1e-9:
            st.session_state[roll_key] = new_roll
            stored = dict(st.session_state.get("se_stored_orient", {}))
            stored["roll_deg"] = new_roll
            st.session_state["se_stored_orient"] = stored
            st.rerun()

def _cell_was_changed(uploaded, standardized):
    """True when standardization altered the cell the user sees."""
    lu, ls = uploaded.lattice, standardized.lattice
    if len(uploaded) != len(standardized):
        return True
    if max(abs(lu.a - ls.a), abs(lu.b - ls.b), abs(lu.c - ls.c)) > 1e-3:
        return True
    return max(abs(lu.alpha - ls.alpha), abs(lu.beta - ls.beta),
               abs(lu.gamma - ls.gamma)) > 1e-2


def _lattice_section(structure, selected_file):
    lat_key = f"se_lat_{selected_file}"
    lattice = structure.lattice

    if lat_key not in st.session_state:
        st.session_state[lat_key] = {
            "a": lattice.a, "b": lattice.b, "c": lattice.c,
            "alpha": lattice.alpha, "beta": lattice.beta, "gamma": lattice.gamma,
        }

    if use_structures_as_is():
        # "🔒 No symmetry search" (Diffraction Settings): the cell is kept
        # exactly as uploaded, so no symmetry constraints are imposed here.
        crystal_system = "triclinic"
        st.caption(
            "🔒 'No symmetry search' is on — the structure is used exactly as "
            "uploaded and all lattice parameters are free."
        )
    else:
        try:
            sga = SpacegroupAnalyzer(structure)
            crystal_system = sga.get_crystal_system()
            spg_symbol = sga.get_space_group_symbol()
            spg_number = sga.get_space_group_number()
            st.markdown(
                f"<div style='background:#e8f4fd;border-radius:8px;padding:8px 14px;margin-bottom:10px;"
                f"font-size:0.92rem;'><b>Crystal system:</b> {crystal_system.upper()} &nbsp;·&nbsp; "
                f"<b>Space group:</b> {spg_symbol} (#{spg_number})</div>",
                unsafe_allow_html=True,
            )
            override = st.checkbox("Override symmetry constraints (allow editing all parameters)",
                                   value=False, key=f"se_override_{selected_file}")
            applied_key = f"se_rust_system_{selected_file}"
            if override:
                crystal_system = "triclinic"
            elif applied_key in st.session_state:
                # A new symmetry was applied in the Rust editor. Its constraints
                # must not alter the applied cell, e.g. for an unusual axis choice.
                crystal_system = st.session_state[applied_key] or "triclinic"
                cell = st.session_state[lat_key]
                equal_ab = abs(cell["a"] - cell["b"]) < 1e-5
                equal_ac = abs(cell["a"] - cell["c"]) < 1e-5
                if ((crystal_system in ("cubic", "tetragonal", "trigonal", "hexagonal") and not equal_ab)
                        or (crystal_system == "cubic" and not equal_ac)):
                    crystal_system = "triclinic"
                st.caption(f"Applied in the Rust editor: "
                           f"{st.session_state[applied_key] or 'no lattice constraints'}")
        except Exception:
            crystal_system = "triclinic"
            st.warning("Could not determine crystal system — all parameters editable.")

    params_info = {
        "cubic":        {"modifiable": ["a"],                                      "hint": "b = a, c = a, α = β = γ = 90°"},
        "tetragonal":   {"modifiable": ["a", "c"],                                 "hint": "b = a, α = β = γ = 90°"},
        "orthorhombic": {"modifiable": ["a", "b", "c"],                            "hint": "α = β = γ = 90°"},
        "hexagonal":    {"modifiable": ["a", "c"],                                 "hint": "b = a, α = β = 90°, γ = 120°"},
        "trigonal":     {"modifiable": ["a", "c", "alpha"],                        "hint": "b = a"},
        "monoclinic":   {"modifiable": ["a", "b", "c", "beta"],                    "hint": "α = γ = 90°"},
        "triclinic":    {"modifiable": ["a", "b", "c", "alpha", "beta", "gamma"],  "hint": "All free"},
        "unknown":      {"modifiable": ["a", "b", "c", "alpha", "beta", "gamma"],  "hint": "All free"},
    }
    if crystal_system == "trigonal":
        cell = st.session_state[lat_key]
        if (np.ptp([cell[k] for k in ("alpha", "beta", "gamma")]) < 1e-3
                and np.ptp([cell[k] for k in "abc"]) < 1e-3):
            params_info["trigonal"] = {"modifiable": ["a", "alpha"], "hint": "a = b = c, α = β = γ"}
        else:
            params_info["trigonal"] = params_info["hexagonal"]
    info = params_info.get(crystal_system, params_info["triclinic"])
    modifiable = info["modifiable"]
    st.caption(f"Constraints: {info['hint']}")

    stored = st.session_state[lat_key]

    # The number_input widget raises if the initial value exceeds max_value, so
    # adapt the upper bound to the actual cell (large super-cells can exceed the limit).
    DEFAULT_LEN_MAX = 500.0
    largest_len = max(float(stored["a"]), float(stored["b"]), float(stored["c"]))
    len_max = DEFAULT_LEN_MAX
    if largest_len > DEFAULT_LEN_MAX:
        len_max = float(largest_len) * 2.0
        st.warning(
            f"This structure has a lattice parameter of {largest_len:.2f} Å, which exceeds the "
            f"default {DEFAULT_LEN_MAX:.0f} Å limit. The maximum has been raised to {len_max:.2f} Å "
            f"for this structure."
        )

    col_a, col_b, col_c = st.columns(3)
    col_al, col_be, col_ga = st.columns(3)

    with col_a:
        new_a = st.number_input("a (Å)", value=float(stored["a"]), min_value=0.1, max_value=len_max,
                                step=0.001, format="%.5f", key=f"se_a_{selected_file}")
    with col_b:
        if "b" in modifiable:
            new_b = st.number_input("b (Å)", value=float(stored["b"]), min_value=0.1, max_value=len_max,
                                    step=0.001, format="%.5f", key=f"se_b_{selected_file}")
        else:
            st.text_input("b (Å)", value=f"{new_a:.5f}", disabled=True)
            new_b = new_a
    with col_c:
        if "c" in modifiable:
            new_c = st.number_input("c (Å)", value=float(stored["c"]), min_value=0.1, max_value=len_max,
                                    step=0.001, format="%.5f", key=f"se_c_{selected_file}")
        else:
            fixed_c = new_a if crystal_system in ("cubic", "trigonal") else stored["c"]
            st.text_input("c (Å)", value=f"{fixed_c:.5f}", disabled=True)
            new_c = fixed_c

    with col_al:
        if "alpha" in modifiable:
            new_alpha = st.number_input("α (°)", value=float(stored["alpha"]), min_value=0.1, max_value=179.9,
                                        step=0.01, format="%.5f", key=f"se_alpha_{selected_file}")
        else:
            # Keep the angle of the cell being edited instead of an idealized
            # 90°: the exported structure must match what is on screen.
            fixed_al = stored["alpha"]
            st.text_input("α (°)", value=f"{fixed_al:.5f}", disabled=True)
            new_alpha = fixed_al
    with col_be:
        if "beta" in modifiable:
            new_beta = st.number_input("β (°)", value=float(stored["beta"]), min_value=0.1, max_value=179.9,
                                       step=0.01, format="%.5f", key=f"se_beta_{selected_file}")
        else:
            if crystal_system == "trigonal" and "alpha" in modifiable:
                fixed_be = new_alpha        # rhombohedral cell: β follows α
            else:
                fixed_be = stored["beta"]
            st.text_input("β (°)", value=f"{fixed_be:.5f}", disabled=True)
            new_beta = fixed_be
    with col_ga:
        if "gamma" in modifiable:
            new_gamma = st.number_input("γ (°)", value=float(stored["gamma"]), min_value=0.1, max_value=179.9,
                                        step=0.01, format="%.5f", key=f"se_gamma_{selected_file}")
        else:
            if crystal_system == "trigonal" and "alpha" in modifiable:
                fixed_ga = new_alpha        # rhombohedral cell: γ follows α
            else:
                fixed_ga = stored["gamma"]
            st.text_input("γ (°)", value=f"{fixed_ga:.5f}", disabled=True)
            new_gamma = fixed_ga

    return new_a, new_b, new_c, new_alpha, new_beta, new_gamma, lat_key

def _atoms_section(atoms, structure, selected_file):
    add_pending_key    = f"se_add_pending_{selected_file}"
    remove_pending_key = f"se_remove_pending_{selected_file}"

    atoms = list(st.session_state.get("se_atoms") or atoms)
    updated_atoms = list(atoms)

    has_labels = all(a.get("wyckoff", "-") != "-" for a in atoms)
    use_unique = st.checkbox(
        "✨ Show & edit unique Wyckoff positions only (changes propagate to all equivalent atoms)",
        value=has_labels, disabled=not has_labels, key=f"se_unique_{selected_file}",
    )

    use_unique = use_unique and has_labels
    show_add = st.checkbox("➕ Add new atomic site", value=False, key=f"se_show_add_{selected_file}")
    if show_add:
        with st.container(border=True):
            nc1, nc2, nc3, nc4, nc5 = st.columns(5)
            new_site_el  = nc1.selectbox("Element", ELEMENTS, index=7, key=f"se_new_el_{selected_file}")
            new_site_x   = nc2.number_input("Frac X", value=0.0, min_value=0.0, max_value=1.0, step=0.01, format="%.4f", key=f"se_new_x_{selected_file}")
            new_site_y   = nc3.number_input("Frac Y", value=0.0, min_value=0.0, max_value=1.0, step=0.01, format="%.4f", key=f"se_new_y_{selected_file}")
            new_site_z   = nc4.number_input("Frac Z", value=0.0, min_value=0.0, max_value=1.0, step=0.01, format="%.4f", key=f"se_new_z_{selected_file}")
            new_site_occ = nc5.number_input("Occupancy", value=1.0, min_value=0.001, max_value=1.0, step=0.01, format="%.3f", key=f"se_new_occ_{selected_file}")
            if st.button("➕ Add site (double-click)", key=f"se_add_site_{selected_file}", type="primary"):
                if st.session_state.get(add_pending_key):
                    new_idx = max((a["site_idx"] for a in updated_atoms), default=-1) + 1
                    updated_atoms.append({"element": new_site_el, "occ": new_site_occ,
                                          "x": new_site_x, "y": new_site_y, "z": new_site_z,
                                          "wyckoff": "-", "site_idx": new_idx})
                    st.session_state["se_atoms"] = updated_atoms
                    st.session_state[add_pending_key] = False
                    st.success(f"✅ Site {new_site_el} added.")
                else:
                    st.session_state[add_pending_key] = True
                    st.info("Click once more to confirm.")

    show_remove = st.checkbox("🗑️ Remove an atomic site", value=False, key=f"se_show_remove_{selected_file}")
    if show_remove:
        with st.container(border=True):
            if use_unique:
                st.info("Switch off Wyckoff mode to remove individual sites.")
            else:
                atom_labels = [f"{i+1}: {a['element']} @ ({a['x']:.4f}, {a['y']:.4f}, {a['z']:.4f})  occ={a['occ']}"
                               for i, a in enumerate(updated_atoms)]
                if atom_labels:
                    to_remove = st.selectbox("Select site to remove", atom_labels, key=f"se_remove_sel_{selected_file}")
                    remove_idx = int(to_remove.split(":")[0]) - 1
                    if st.button("🗑️ Remove site (double-click)", key=f"se_remove_btn_{selected_file}", type="primary"):
                        if st.session_state.get(remove_pending_key) == remove_idx:
                            updated_atoms = [a for i, a in enumerate(updated_atoms) if i != remove_idx]
                            st.session_state["se_atoms"] = updated_atoms
                            st.session_state[remove_pending_key] = None
                            st.success(f"✅ Site {remove_idx+1} removed.")
                        else:
                            st.session_state[remove_pending_key] = remove_idx
                            st.info("Click once more to confirm.")

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

    display_atoms = _get_unique_wyckoff_atoms(updated_atoms) if use_unique else updated_atoms

    hdr_cols = st.columns([0.35, 1.1, 0.85, 0.85, 0.85, 0.75, 0.5])
    for col, label in zip(hdr_cols, ["#", "Element", "Frac X", "Frac Y", "Frac Z", "Occupancy", "Wyckoff"]):
        col.markdown(f"<span style='font-weight:700;font-size:0.82rem;color:#1e3a8a;'>{label}</span>",
                     unsafe_allow_html=True)
    st.markdown("<div style='height:2px;background:#e2e8f0;border-radius:2px;margin-bottom:6px;'></div>",
                unsafe_allow_html=True)

    for row_idx, atom in enumerate(display_atoms):
        original_element = atom["element"]
        original_wyckoff = atom["wyckoff"]
        cols = st.columns([0.35, 1.1, 0.85, 0.85, 0.85, 0.75, 0.5])

        with cols[0]:
            if use_unique:
                count = atom.get("wyckoff_count", 1)
                st.markdown(f"<div style='padding-top:6px;font-size:0.82rem;color:#888;'>{count}×</div>", unsafe_allow_html=True)
            else:
                st.markdown(f"<div style='padding-top:6px;font-size:0.82rem;color:#888;'>{row_idx+1}</div>", unsafe_allow_html=True)
        with cols[1]:
            new_element = st.selectbox(f"el_{row_idx}", options=ELEMENTS,
                index=ELEMENTS.index(atom["element"]) if atom["element"] in ELEMENTS else 0,
                key=f"se_el_{selected_file}_{row_idx}_{use_unique}", label_visibility="collapsed")
        with cols[2]:
            new_x = st.number_input(f"x_{row_idx}", value=float(atom["x"]), min_value=-1.0, max_value=2.0,
                step=0.001, format="%.5f", key=f"se_x_{selected_file}_{row_idx}_{use_unique}", label_visibility="collapsed")
        with cols[3]:
            new_y = st.number_input(f"y_{row_idx}", value=float(atom["y"]), min_value=-1.0, max_value=2.0,
                step=0.001, format="%.5f", key=f"se_y_{selected_file}_{row_idx}_{use_unique}", label_visibility="collapsed")
        with cols[4]:
            new_z = st.number_input(f"z_{row_idx}", value=float(atom["z"]), min_value=-1.0, max_value=2.0,
                step=0.001, format="%.5f", key=f"se_z_{selected_file}_{row_idx}_{use_unique}", label_visibility="collapsed")
        with cols[5]:
            new_occ = st.number_input(f"occ_{row_idx}", value=float(atom["occ"]), min_value=0.001, max_value=1.0,
                step=0.001, format="%.3f", key=f"se_occ_{selected_file}_{row_idx}_{use_unique}", label_visibility="collapsed")
        with cols[6]:
            st.markdown(f"<div style='padding-top:6px;font-size:0.82rem;color:#666;'>{atom['wyckoff']}</div>", unsafe_allow_html=True)

        changed_fields = {}
        if new_element != original_element: changed_fields["element"] = new_element
        if abs(new_x - atom["x"]) > 1e-7:  changed_fields["x"] = new_x
        if abs(new_y - atom["y"]) > 1e-7:  changed_fields["y"] = new_y
        if abs(new_z - atom["z"]) > 1e-7:  changed_fields["z"] = new_z
        if abs(new_occ - atom["occ"]) > 1e-5: changed_fields["occ"] = new_occ

        if changed_fields:
            if use_unique:
                updated_atoms = _propagate_wyckoff_change(updated_atoms, original_wyckoff, original_element, changed_fields)
            else:
                for i, a in enumerate(updated_atoms):
                    if (a["site_idx"] == atom["site_idx"] and a["element"] == original_element
                            and abs(a["x"] - atom["x"]) < 1e-5
                            and abs(a["y"] - atom["y"]) < 1e-5
                            and abs(a["z"] - atom["z"]) < 1e-5):
                        updated_atoms[i] = {**a, **changed_fields}
                        break

    return updated_atoms

EXACT_CELL_OPTION = "None (exact cell)"


def _cif_safe_structure(struct):
    """Copy carrying only numeric site properties.

    CifWriter(write_site_properties=True) formats every property as a float,
    so a text property such as the Wyckoff letter makes it raise.
    """
    safe = struct.copy()
    for site in safe:
        for key, value in list(site.properties.items()):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                del site.properties[key]
    return safe


def _cif_cell_parameters(cif_text):
    """(a, b, c, alpha, beta, gamma) as written in a CIF string."""
    vals = []
    for tag in ("length_a", "length_b", "length_c",
                "angle_alpha", "angle_beta", "angle_gamma"):
        m = re.search(rf"_cell_{tag}\s+([-\d.eE+]+)", cif_text)
        if not m:
            return None
        vals.append(float(m.group(1)))
    return tuple(vals)


def _warn_if_cif_cell_changed(cif_text, export_struct):
    """Say so when symmetrization wrote a different cell than the preview."""
    written = _cif_cell_parameters(cif_text)
    if not written:
        return
    lat = export_struct.lattice
    shown = (lat.a, lat.b, lat.c, lat.alpha, lat.beta, lat.gamma)
    if (max(abs(w - v) for w, v in zip(written[:3], shown[:3])) <= 1e-3
            and max(abs(w - v) for w, v in zip(written[3:], shown[3:])) <= 1e-2):
        return
    st.warning(
        f"⚠️ The chosen symprec symmetrized the structure, so the file "
        f"differs from the preview above: "
        f"a={written[0]:.4f} b={written[1]:.4f} c={written[2]:.4f} Å, "
        f"α={written[3]:.2f}° β={written[4]:.2f}° γ={written[5]:.2f}°. "
        f"Choose '{EXACT_CELL_OPTION}' to write the cell exactly as shown."
    )


def _build_download_content(export_struct, dl_format, selected_file):
    ordered = _get_ordered_structure(export_struct)
    ase_atoms = AseAtomsAdaptor.get_atoms(ordered)

    if dl_format == "CIF":
        symprec_cif = st.selectbox("Symmetry precision (symprec)",
            options=[EXACT_CELL_OPTION, 0.001, 0.01, 0.1, 1.0], index=0,
            format_func=str, key=f"se_cif_symprec_{selected_file}",
            help="'" + EXACT_CELL_OPTION + "' writes the cell and the sites "
                 "exactly as previewed. A numeric value lets pymatgen "
                 "symmetrize the structure first, which can change the "
                 "lattice parameters and their order.")
        sp_cif = None if symprec_cif == EXACT_CELL_OPTION else float(symprec_cif)
        file_content = CifWriter(_cif_safe_structure(export_struct),
                                 symprec=sp_cif,
                                 write_site_properties=True).__str__()
        if sp_cif is not None:
            _warn_if_cif_cell_changed(file_content, export_struct)
        dl_name, mime = "structure.cif", "chemical/x-cif"

    elif dl_format == "VASP (POSCAR)":
        col_v1, col_v2 = st.columns(2)
        use_fractional = col_v1.checkbox("Fractional coordinates", value=True, key=f"se_vasp_frac_{selected_file}")
        use_sd = col_v2.checkbox("Selective Dynamics (all atoms free)", value=False, key=f"se_vasp_sd_{selected_file}")
        if use_sd:
            ase_atoms.set_constraint(FixAtoms(indices=[]))
        out = StringIO()
        write(out, ase_atoms, format="vasp", direct=use_fractional, sort=True)
        file_content, dl_name, mime = out.getvalue(), "POSCAR", "text/plain"

    elif dl_format == "LAMMPS":
        col_l1, col_l2 = st.columns(2)
        atom_style = col_l1.selectbox("atom_style", ["atomic","charge","full"], index=0, key=f"se_lmp_style_{selected_file}")
        units       = col_l2.selectbox("units", ["metal","real","si"], index=0, key=f"se_lmp_units_{selected_file}")
        col_l3, col_l4 = st.columns(2)
        inc_masses  = col_l3.checkbox("Include masses", value=True, key=f"se_lmp_masses_{selected_file}")
        force_skew  = col_l4.checkbox("Force triclinic cell", value=False, key=f"se_lmp_skew_{selected_file}")
        out = StringIO()
        write(out, ase_atoms, format="lammps-data", atom_style=atom_style, units=units,
              masses=inc_masses, force_skew=force_skew)
        file_content, dl_name, mime = out.getvalue(), "structure.lmp", "text/plain"

    else:
        col_x1, _ = st.columns(2)
        xyz_type = col_x1.radio("Coordinate type",
            ["Cartesian (extended XYZ)", "Fractional"], index=0, key=f"se_xyz_type_{selected_file}")
        if xyz_type == "Fractional":
            lv = ordered.lattice.matrix
            lat_str = " ".join(f"{x:.6f}" for row in lv for x in row)
            lines = [str(len(ordered)), f'Lattice="{lat_str}" Properties=species:S:1:pos:R:3 fractional=T']
            for site in ordered:
                frac = site.frac_coords
                lines.append(f"{site.specie.symbol} {frac[0]:.6f} {frac[1]:.6f} {frac[2]:.6f}")
        else:
            lv = ordered.lattice.matrix
            lat_str = " ".join(f"{x:.6f}" for row in lv for x in row)
            lines = [str(len(ordered)), f'Lattice="{lat_str}" Properties=species:S:1:pos:R:3']
            for site in ordered:
                cart = ordered.lattice.get_cartesian_coords(site.frac_coords)
                lines.append(f"{site.specie.symbol} {cart[0]:.6f} {cart[1]:.6f} {cart[2]:.6f}")
        file_content, dl_name, mime = "\n".join(lines), "structure.xyz", "text/plain"

    return file_content, dl_name, mime

def _merge_uploaded_files(original, session_key="uploaded_files"):
    merged = list(original) if original else []
    existing_names = {f.name for f in merged}
    for f in st.session_state.get(session_key, []):
        if f.name not in existing_names:
            merged.append(f)
            existing_names.add(f.name)
    return merged

_SELECT_KEY = "se_select_structure"


def _step_structure(options, step):
    """Select the previous/next structure (wraps around at both ends)."""
    current = st.session_state.get(_SELECT_KEY)
    idx = options.index(current) if current in options else 0
    st.session_state[_SELECT_KEY] = options[(idx + step) % len(options)]


def run_structure_editor(uploaded_files):
    if not uploaded_files:
        return _merge_uploaded_files(uploaded_files)

    for key in ["se_selected_file", "se_current_structure", "se_atoms", "se_atoms_loaded"]:
        if key not in st.session_state:
            st.session_state[key] = None
    if "se_stored_orient" not in st.session_state:
        st.session_state["se_stored_orient"] = {"active": False}

    file_options = [f.name for f in uploaded_files]
    if len(file_options) > 1:
        # A structure that was removed meanwhile must not stay selected.
        if st.session_state.get(_SELECT_KEY) not in file_options:
            st.session_state.pop(_SELECT_KEY, None)
        sel_col, prev_col, next_col = st.columns(
            [12, 1, 1], vertical_alignment="bottom")
        with sel_col:
            selected_file = st.selectbox(
                "Select structure", file_options, key=_SELECT_KEY,
                help="Use the ← / → arrow keys on the keyboard (or the "
                     "◀ / ▶ buttons) to switch to the previous / next structure.")
        prev_col.button("◀", key="se_prev_structure", shortcut="Left",
                        on_click=_step_structure, args=(file_options, -1),
                        help="Previous structure (← key)", width="stretch")
        next_col.button("▶", key="se_next_structure", shortcut="Right",
                        on_click=_step_structure, args=(file_options, 1),
                        help="Next structure (→ key)", width="stretch")
    else:
        selected_file = file_options[0]

    # The same rule as in the diffraction module: unless "🔒 No symmetry
    # search" is on, the structure shown and edited here is the standardized
    # conventional cell, so the visualization matches the calculated pattern.
    as_is = use_structures_as_is()
    source = uploaded_files[file_options.index(selected_file)]
    fingerprint = structure_fingerprint(source)
    if (selected_file != st.session_state["se_selected_file"]
            or fingerprint != st.session_state.get("se_source_fingerprint")
            or st.session_state.get("se_loaded_as_is") != as_is):
        st.session_state["se_selected_file"]     = selected_file
        st.session_state["se_current_structure"] = None
        st.session_state["se_atoms"]             = None
        st.session_state["se_atoms_loaded"]      = False
        st.session_state["se_stored_orient"]     = {"active": False}
        # Drop every widget state belonging to this file (lattice inputs,
        # atom rows, export options). Streamlit gives a widget's stored state
        # precedence over the `value=` argument, so a leftover a/b/c/α/β/γ
        # would silently be exported instead of the cell now on screen.
        _keep = {"se_selected_file", "se_current_structure", "se_atoms",
                 "se_atoms_loaded", "se_stored_orient", "se_loaded_as_is",
                 "se_cell_changed"}
        for k in list(st.session_state.keys()):
            if (isinstance(k, str) and k.startswith("se_")
                    and k not in _keep and selected_file in k):
                del st.session_state[k]
        try:
            structure = load_structure(source)
            st.session_state["se_source_fingerprint"] = fingerprint
        except Exception as e:
            st.error(f"Could not load {selected_file}: {e}")
            return _merge_uploaded_files(uploaded_files)
        uploaded_cell = structure
        if not as_is:
            try:
                conv = get_full_conventional_structure_diffra(structure)
                try:            # keep the space group declared in the CIF
                    conv.properties.update(structure.properties or {})
                except Exception:
                    pass
                structure = conv
            except Exception:
                structure = uploaded_cell
        st.session_state["se_loaded_as_is"] = as_is
        st.session_state["se_cell_changed"] = (
            not as_is and _cell_was_changed(uploaded_cell, structure))
        st.session_state["se_current_structure"] = structure

    structure = st.session_state["se_current_structure"]
    if structure is None:
        return _merge_uploaded_files(uploaded_files)

    if as_is:
        st.caption("🔒 Showing the structure exactly as uploaded "
                   "(no symmetry search).")
    elif st.session_state.get("se_cell_changed"):
        st.caption(
            "🔄 Symmetry was detected — showing the standardized conventional "
            "cell, the same one used for the diffraction pattern. Enable "
            "**🔒 No symmetry search** in ⚙️ Diffraction Settings to keep the "
            "uploaded cell."
        )

    atoms   = st.session_state["se_atoms"]
    lat     = structure.lattice
    formula = structure.composition.reduced_formula

    def _build_export_struct():
        _lat_stored = st.session_state.get(f"se_lat_{selected_file}", {})
        _la  = _lat_stored.get("a",     structure.lattice.a)
        _lb  = _lat_stored.get("b",     structure.lattice.b)
        _lc  = _lat_stored.get("c",     structure.lattice.c)
        _lal = _lat_stored.get("alpha", structure.lattice.alpha)
        _lbe = _lat_stored.get("beta",  structure.lattice.beta)
        _lga = _lat_stored.get("gamma", structure.lattice.gamma)
        current_atoms = st.session_state.get("se_atoms") or _load_atoms_from_structure(structure)
        return _rebuild_structure_from_atoms(
            current_atoms,
            PmgLattice.from_parameters(_la, _lb, _lc, _lal, _lbe, _lga),
        )

    def _render_add_section(tab_suffix, compact=False):
        # compact: drawn in a narrow side column (next to the lattice
        # parameters), so everything is stacked instead of side by side.
        if not compact:
            st.markdown(
                "<hr style='border:none;height:2px;background:linear-gradient(to right,#8b0000,#e57373);"
                "border-radius:4px;margin:20px 0 14px 0;'>",
                unsafe_allow_html=True,
            )
        st.markdown("#### 📦 Add to Calculator")
        col_name, col_fmt = st.columns([3, 2] if compact else [2, 1], vertical_alignment="bottom")
        with col_name:
            custom_name = st.text_input(
                "Name for the modified structure:",
                value=f"MODIFIED_{formula}",
                key=f"se_name_{selected_file}_{tab_suffix}",
            )
            custom_name_cif = custom_name if custom_name.endswith(".cif") else custom_name + ".cif"
        with col_fmt:
            dl_fmt_add = st.selectbox(
                "Format (download only)",
                ["CIF", "VASP (POSCAR)", "LAMMPS", "XYZ"],
                key=f"se_dl_fmt_{selected_file}_{tab_suffix}",
            )
        build_ok, export_struct = False, None
        try:
            export_struct = _build_export_struct()
            lat_new = export_struct.lattice
            build_ok = True
            st.markdown(
                f"<div style='background:#f0fff4;border-radius:8px;padding:8px 14px;margin:8px 0;"
                f"font-size:0.88rem;color:#065f46;'>"
                f"<b>Preview:</b> {export_struct.composition.reduced_formula} · "
                f"{len(export_struct)} sites · "
                f"a={lat_new.a:.4f} b={lat_new.b:.4f} c={lat_new.c:.4f} Å · "
                f"V={lat_new.volume:.2f} Å³</div>",
                unsafe_allow_html=True,
            )
        except Exception as e:
            st.error(f"Cannot build structure: {e}")
        col_add, col_dl = (st.container(), st.container()) if compact else st.columns([1, 1])
        with col_add:
            if st.button("➕ Add to Calculator", type="primary",
                         key=f"se_add_{selected_file}_{tab_suffix}", disabled=not build_ok,
                         width="stretch" if compact else "content"):
                try:
                    # symprec=None: the calculator receives exactly the
                    # previewed cell; the diffraction module decides on its
                    # own whether to standardize it.
                    cif_content = CifWriter(_cif_safe_structure(export_struct),
                                            symprec=None,
                                            write_site_properties=True).__str__()
                    cif_file = io.BytesIO(cif_content.encode("utf-8"))
                    cif_file.name = custom_name_cif
                    if "uploaded_files" not in st.session_state:
                        st.session_state["uploaded_files"] = []
                    st.session_state["uploaded_files"] = [
                        f for f in st.session_state["uploaded_files"] if f.name != custom_name_cif]
                    st.session_state["uploaded_files"].append(cif_file)
                    if "full_structures" not in st.session_state:
                        st.session_state["full_structures"] = {}
                    st.session_state["full_structures"][custom_name_cif] = export_struct
                    st.success(f"\u2705 '{custom_name_cif}' added to the calculator!")
                except Exception as e:
                    st.error(f"Error adding structure: {e}")
        with col_dl:
            if build_ok and export_struct is not None:
                try:
                    # In the compact panel the CIF symmetry precision sits
                    # next to the download button; the options of the other
                    # formats need the full width and stay above it.
                    if compact and dl_fmt_add == "CIF":
                        opt_col, btn_col = st.columns(2, vertical_alignment="bottom")
                    else:
                        opt_col = btn_col = st.container()
                    with opt_col:
                        fc, dn, mime = _build_download_content(
                            export_struct, dl_fmt_add, f"{selected_file}_{tab_suffix}"
                        )
                    if fc:
                        btn_col.download_button(
                            label=f"\u2b07\ufe0f Download {dl_fmt_add}",
                            data=fc, file_name=dn, mime=mime,
                            key=f"se_dl_{selected_file}_{tab_suffix}_{dl_fmt_add}",
                            type="primary" if compact else "secondary",
                            width="stretch" if compact else "content",
                        )
                except Exception as e:
                    st.error(f"Error preparing download: {e}")

    tab_viz, tab_sym, tab_lattice, tab_atoms, tab_export = st.tabs([
        "\U0001f52c Visualization",
        "\U0001f50d Symmetry",
        "\U0001f537 Lattice Parameters",
        "\u269b\ufe0f Atomic Sites",
        "\U0001f4be Export Structure",
    ])

    with tab_viz:
        render_atoms = atoms if atoms is not None else _load_atoms_from_structure(structure)
        stored_lat = st.session_state.get(f"se_lat_{selected_file}")
        try:
            if stored_lat:
                preview_lattice = PmgLattice.from_parameters(
                    stored_lat["a"], stored_lat["b"], stored_lat["c"],
                    stored_lat["alpha"], stored_lat["beta"], stored_lat["gamma"])
                preview_struct = _rebuild_structure_from_atoms(render_atoms, preview_lattice)
            else:
                preview_struct = structure
        except Exception:
            preview_struct = structure

        if rust_ui.AVAILABLE:
            rust_ui.highlight_switch("use_rust_viewer")
        fast = rust_ui.AVAILABLE and st.toggle(
            "Rust viewer & atom editor", value=True, key="use_rust_viewer",
            help="Turn on to drag atoms and compare live diffraction patterns. Turn off for advanced coordination and supercells.")
        if fast:
            if st.session_state.pop("se_edit_applied", False):
                st.success("Edits applied. Use Add to Calculator to calculate a new pattern, "
                           "or Export Structure to save. Wyckoff labels have been cleared.")
            system = None
            if not as_is:
                try:
                    system = SpacegroupAnalyzer(structure).get_crystal_system()
                except Exception:
                    st.caption("Lattice symmetry unavailable. All parameters are independent.")
            rust_ui.render_editor(render_atoms, preview_struct.lattice, selected_file, ELEMENTS, system)

    def advanced_view():
        viz_left, viz_right = st.columns([1, 3])
        with viz_left:
            _size_col, _cellw_col = st.columns(2)
            base_atom_size = _size_col.slider("Atom size", 1, 30, 10, key=f"se_atom_size_{selected_file}")
            cell_thickness = _cellw_col.slider(
                "Cell line thickness", 0, 10, 2, key=f"se_cell_thick_{selected_file}")
            _lv_col, _arr_col = st.columns(2)
            show_lv     = _lv_col.checkbox("Show lattice vectors & cell", value=True,  key=f"se_show_lv_{selected_file}")
            hide_abc    = _arr_col.checkbox("Hide a, b, c arrows", value=False, key=f"se_hide_abc_{selected_file}",
                                            disabled=not show_lv)
            use_ortho   = st.checkbox("Orthographic projection",     value=False, key=f"se_ortho_{selected_file}")
            show_labels = st.checkbox("Show atom labels",            value=False, key=f"se_labels_{selected_file}")
            show_asym   = st.checkbox("Show asymmetric unit only",   value=False, key=f"se_asym_{selected_file}")

            # Completing the boundary atoms adds periodic images, which are by
            # definition not part of the asymmetric unit — the two views
            # contradict each other, so the corner filling is switched off and
            # locked while the asymmetric unit is shown. The user's own choice
            # is put back when they leave that view.
            _fill_key = f"se_fill_corners_{selected_file}"
            _fill_saved_key = f"{_fill_key}_before_asym"
            if show_asym:
                if _fill_saved_key not in st.session_state:
                    st.session_state[_fill_saved_key] = st.session_state.get(_fill_key, True)
                st.session_state[_fill_key] = False
            elif _fill_saved_key in st.session_state:
                st.session_state[_fill_key] = st.session_state.pop(_fill_saved_key)

            fill_corners = st.checkbox(
                "🧊 Complete atoms on cell corners/edges/faces",
                value=True, key=_fill_key, disabled=show_asym,
                help=("Not available while only the asymmetric unit is shown — "
                      "the completed corners/edges/faces are periodic images of "
                      "the asymmetric-unit atoms."
                      if show_asym else
                      "Draw the periodic images of boundary atoms on all "
                      "equivalent corners, edges, and faces of the cell (VESTA-like)."),
            )

            st.caption("Repeat unit cell")
            _rx, _ry, _rz = st.columns(3)
            repeat = tuple(
                int(col.number_input(lbl, min_value=1, max_value=5, value=1, step=1,
                                     key=f"se_repeat_{lbl.lower()}_{selected_file}"))
                for col, lbl in zip((_rx, _ry, _rz), ("X", "Y", "Z"))
            )

            st.markdown(
                "<div style='height:1px;background:#e2e8f0;margin:8px 0;'></div>",
                unsafe_allow_html=True,
            )
            show_poly = st.checkbox(
                "🔷 Coordination polyhedra", value=False, key=f"se_poly_{selected_file}")
            poly_settings = None
            if show_poly:
                _poly_els = sorted({a["element"] for a in render_atoms})
                _def_c, _def_l = _default_poly_elements(_poly_els)
                _lig_opts = _poly_els + [ANY_ELEMENT]
                _ck, _lk = f"se_poly_center_{selected_file}", f"se_poly_ligand_{selected_file}"
                if st.session_state.get(_ck) not in _poly_els:
                    st.session_state[_ck] = _def_c
                if st.session_state.get(_lk) not in _lig_opts:
                    st.session_state[_lk] = _def_l
                _pc1, _pc2 = st.columns(2)
                poly_center = _pc1.selectbox("Central atom", _poly_els, key=_ck)
                poly_ligand = _pc2.selectbox("Neighbours", _lig_opts, key=_lk)
                _pm_col, _pv_col, _po_col = st.columns([1.4, 1, 1], vertical_alignment="bottom")
                poly_method = _pm_col.selectbox(
                    "Neighbour search", NEIGHBOR_METHODS, key=f"se_poly_method_{selected_file}",
                    help="**Nearest shell**: neighbours up to the chosen multiple of "
                         "the shortest distance; the shell ends at the largest jump "
                         "(≥ 12 %) in the sorted distances.  \n"
                         "**Fixed cutoff**: all neighbours closer than the cutoff.  \n"
                         "**Automatic (CrystalNN)**: pymatgen's CrystalNN (Voronoi-"
                         "based weights), slower on large cells.")
                if poly_method == "Nearest shell":
                    poly_value = _pv_col.number_input(
                        "Window (×)", min_value=1.05, max_value=3.0,
                        value=DEFAULT_SHELL_WINDOW, step=0.05, format="%.2f",
                        key=f"se_poly_window_{selected_file}",
                        help="Search window as a multiple of the shortest distance "
                             "to a neighbour.")
                elif poly_method == "Fixed cutoff":
                    poly_value = _pv_col.number_input(
                        "Cutoff (Å)", min_value=0.5, max_value=8.0, value=3.0, step=0.1,
                        format="%.2f", key=f"se_poly_cutoff_{selected_file}")
                else:
                    poly_value = 0.0
                    _pv_col.caption("no parameter")
                poly_opacity = _po_col.slider("Opacity", 0.1, 1.0, 0.5, 0.05,
                                              key=f"se_poly_opacity_{selected_file}",
                                              help="Opacity of the polyhedra.")

                # Draw all polyhedra, or only those around the chosen atoms.
                _center_sites = [s for s in _sites_for_coordination(render_atoms)
                                 if s[0] == poly_center]
                # With the boundary atoms completed, every drawn copy of a
                # corner/edge/face atom can be picked on its own.
                _center_images = []          # (label, image frac)
                for k, (_, x, y, z) in enumerate(_center_sites, start=1):
                    _imgs = _expand_boundary_frac((x, y, z)) if fill_corners else [(x, y, z)]
                    for _im in _imgs:
                        _center_images.append(
                            (f"{poly_center} #{k} ({_im[0]:.3f}, {_im[1]:.3f}, {_im[2]:.3f})",
                             tuple(float(v) for v in _im)))
                _show_opts = [lbl for lbl, _ in _center_images]
                _sk = f"se_poly_show_multi_{selected_file}"
                # drop atoms that no longer exist (other element / edited structure)
                st.session_state[_sk] = [o for o in st.session_state.get(_sk, [])
                                         if o in _show_opts]
                _ms_col, _keep_col = st.columns([2, 1], vertical_alignment="bottom")
                _show_choice = _ms_col.multiselect(
                    "Show polyhedra only around", _show_opts, key=_sk,
                    placeholder=f"All {poly_center} atoms",
                    help="Leave empty to draw the polyhedra around all central "
                         "atoms, or add one or more atoms (fractional "
                         "coordinates in brackets) to draw only theirs.")
                poly_only = (tuple(_center_images[_show_opts.index(o)][1]
                                   for o in _show_choice)
                             or None)
                poly_settings = (poly_center, poly_ligand, poly_method, float(poly_value),
                                 poly_opacity, poly_only)

                # Kept sets stay in the view while another one is set up
                # (e.g. Ti–O octahedra together with Sr–O cuboctahedra).
                _kept_key = f"se_poly_kept_{selected_file}"
                _kept = st.session_state.setdefault(_kept_key, [])
                _already = poly_settings in _kept
                _keep_col.button("📌 Keep these polyhedra", key=f"se_poly_keep_{selected_file}",
                          on_click=_keep_poly_set, args=(_kept_key, poly_settings),
                          disabled=_already, width="stretch", type="primary", wrap=True,
                          help=("These polyhedra are already kept." if _already else
                                "Keep the polyhedra shown now in the view, then choose "
                                "another central atom (or other settings) to add "
                                "more polyhedra next to them."))
                if _kept:
                    st.caption("Kept polyhedra:")
                    for _i, _ks in enumerate(_kept):
                        _kc1, _kc2 = st.columns([5, 1], vertical_alignment="center")
                        _kc1.markdown(
                            f"<span style='font-size:0.85rem;'>"
                            f"<span style='color:{jmol_colors.get(_ks[0], '#9ca3af')};'>◆</span> "
                            f"{_poly_set_label(_ks)}</span>", unsafe_allow_html=True)
                        _kc2.button("✕", key=f"se_poly_unkeep_{selected_file}_{_i}",
                                    on_click=_unkeep_poly_set, args=(_kept_key, _i),
                                    help="Remove these polyhedra", type="primary")
            st.markdown(
                "<div style='height:1px;background:#e2e8f0;margin:8px 0;'></div>",
                unsafe_allow_html=True,
            )
            show_bonds = st.checkbox("🔗 Bonds", value=False, key=f"se_bonds_{selected_file}")
            if show_bonds:
                bonds_pbc = st.checkbox(
                    "Extend bonds across periodic boundaries",
                    value=True, key=f"se_bonds_pbc_{selected_file}",
                )
                show_bond_lengths = st.checkbox(
                    "Show bond lengths",
                    value=False, key=f"se_bond_lengths_{selected_file}",
                )
                bond_tol = st.slider(
                    "Bond tolerance (× covalent radii sum)",
                    min_value=0.80, max_value=1.50, value=1.15, step=0.01,
                    key=f"se_bond_tol_{selected_file}",
                )
                bond_r = st.slider(
                    "Bond radius (Å)",
                    min_value=0.02, max_value=0.25, value=0.08, step=0.01,
                    key=f"se_bond_r_{selected_file}",
                )
            else:
                bonds_pbc, bond_tol, bond_r = True, 1.15, 0.08
                show_bond_lengths = False
            st.markdown(
                "<div style='height:1px;background:#e2e8f0;margin:8px 0;'></div>",
                unsafe_allow_html=True,
            )

            orientation_result = _orientation_controls(
                key_suffix=f"se_{selected_file}",
                lattice_matrix=_vesta_lattice(preview_struct.lattice).matrix,
            )
            _pl      = preview_struct.lattice
            _density = float(str(preview_struct.density).split()[0])
            _atom_density = preview_struct.composition.num_atoms / _pl.volume
            _cif_sg = _displayed_space_group(preview_struct, structure,
                                             selected_file)
            _cif_sg_line = f"Space group: {_cif_sg}<br>" if _cif_sg else ""
            st.markdown(
                f"<div style='background:#f0f4ff;border-radius:8px;padding:9px 12px;margin-top:10px;"
                f"font-size:0.82rem;color:#333;line-height:1.7;'>"
                f"<b style='color:#1e3a8a;font-size:0.95rem;'>{preview_struct.composition.reduced_formula}</b> "
                f"{identify_structure_type(preview_struct)}<br>"
                f"{_cif_sg_line}"
                f"{len(preview_struct)} sites<br>"
                f"a={_pl.a:.4f} b={_pl.b:.4f} c={_pl.c:.4f} \u00c5<br>"
                f"\u03b1={_pl.alpha:.2f}\u00b0 \u03b2={_pl.beta:.2f}\u00b0 \u03b3={_pl.gamma:.2f}\u00b0<br>"
                f"V={_pl.volume:.2f} \u00c5\u00b3 &nbsp; "
                f"\u03c1={_density:.3f} g/cm\u00b3 &nbsp; "
                f"n={_atom_density:.4f} atoms/\u00c5\u00b3"
                f"</div>",
                unsafe_allow_html=True,
            )

        if show_asym:
            try:
                sga = SpacegroupAnalyzer(preview_struct, symprec=0.1)
                sym_data = sga.get_symmetry_dataset()
                equiv = sym_data.equivalent_atoms
                seen = set()
                asym_atoms = []
                for atom in render_atoms:
                    si = atom["site_idx"]
                    rep = int(equiv[si]) if si < len(equiv) else si
                    if rep not in seen:
                        seen.add(rep)
                        asym_atoms.append(atom)
                viz_atoms = asym_atoms
                st.caption(f"Asymmetric unit: {len(viz_atoms)} of {len(render_atoms)} sites shown.")
            except Exception as e:
                st.caption(f"⚠️ Could not determine asymmetric unit: {e}")
                viz_atoms = render_atoms
        else:
            viz_atoms = render_atoms

        # Kept polyhedra sets first, then the one being set up now (unless it
        # is identical to a kept one).
        poly_data = None
        if poly_settings is not None:
            _all_sets = list(st.session_state.get(f"se_poly_kept_{selected_file}", []))
            if poly_settings not in _all_sets:
                _all_sets.append(poly_settings)
            _sites_c = _sites_for_coordination(render_atoms)
            _lat_c = tuple(map(tuple, _vesta_lattice(preview_struct.lattice).matrix.tolist()))
            poly_data = []
            for _pc, _pl_el, _pm, _pv, _po, _ponly in _all_sets:
                try:
                    with st.spinner("Analysing coordination environments…"):
                        _poly_result = _cached_coordination(_sites_c, _lat_c, _pc, _pl_el, _pm, _pv)
                    poly_data.append({"result": _poly_result, "center": _pc, "ligand": _pl_el,
                                      "method": _pm, "value": _pv,
                                      "opacity": _po, "only": _ponly})
                except Exception as _poly_exc:
                    viz_right.error(f"Coordination analysis of {_pc}–{_pl_el} failed: {_poly_exc}")

        with viz_right:
            _render_py3dmol(
                atoms=viz_atoms, structure=preview_struct,
                base_atom_size=base_atom_size, show_lattice_vectors=show_lv,
                show_abc_arrows=not hide_abc,
                use_orthographic=use_ortho, show_atom_labels=show_labels,
                orientation_result=orientation_result,
                show_bonds=show_bonds, bonds_pbc=bonds_pbc,
                bond_tolerance=bond_tol, bond_radius=bond_r,
                show_bond_lengths=show_bond_lengths,
                roll_key=f"orient_roll_deg_se_{selected_file}",
                show_partial_occ=True, fill_boundary=fill_corners,
                repeat=repeat, polyhedra=poly_data,
                cell_radius=cell_thickness * 0.01,
            )
            if poly_data:
                # one table per distinct analysis (the atom selection does
                # not change the table)
                _seen_tables = set()
                for _pd in poly_data:
                    _tkey = (_pd["center"], _pd["ligand"], _pd["method"], _pd["value"])
                    if _tkey not in _seen_tables:
                        _seen_tables.add(_tkey)
                        _render_coordination_table(_pd)

    if not fast:
        with tab_viz:
            advanced_view()

    with tab_sym:
        st.markdown(
            "<div style='background:#eef2ff;border-left:4px solid #6366f1;border-radius:6px;"
            "padding:9px 14px;margin-bottom:14px;font-size:0.9rem;'>"
            "Determine the space group, point group, and crystal system for every uploaded structure. "
            "Increase the tolerance for structures with slight distortions from ideal symmetry.</div>",
            unsafe_allow_html=True,
        )
        sym_c1, sym_c2 = st.columns([1, 2])
        with sym_c1:
            sym_tol = st.number_input(
                "Symmetry tolerance (Å)",
                min_value=1e-5, max_value=1.0, value=0.01, step=0.001, format="%.5f",
                key="se_sym_tol_all",
                help="Distance tolerance (symprec) passed to SpacegroupAnalyzer.",
            )
        with sym_c2:
            st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
            run_sym = st.button(
                "\U0001f9ee Determine symmetries for all structures",
                type="primary", key="se_sym_run_all", width="stretch",
            )

        if run_sym:
            all_files = _merge_uploaded_files(uploaded_files)
            rows = []
            errors = []
            refined_cifs = []
            progress = st.progress(0.0, text="Analyzing structures...")
            for i, f in enumerate(all_files):
                name = f.name
                try:
                    full = st.session_state.get("full_structures", {}).get(name)
                    s = full if full is not None else load_structure(f)
                    sga = SpacegroupAnalyzer(s, symprec=float(sym_tol))
                    sg_sym = sga.get_space_group_symbol()
                    sg_num = sga.get_space_group_number()
                    crys_sys = sga.get_crystal_system()
                    pg = sga.get_point_group_symbol()
                    try:
                        hall = sga.get_hall()
                    except Exception:
                        hall = "—"
                    try:
                        n_ops = len(sga.get_symmetry_operations())
                    except Exception:
                        n_ops = "—"
                    rows.append({
                        "File": name,
                        "Formula": s.composition.reduced_formula,
                        "Sites": len(s),
                        "Space group": f"{sg_sym} (#{sg_num})",
                        "Crystal system": crys_sys,
                        "Point group": pg,
                        "Hall symbol": hall,
                        "Sym. operations": n_ops,
                    })
                    try:
                        refined = sga.get_refined_structure()
                        cif_str = CifWriter(
                            refined, symprec=float(sym_tol),
                            write_site_properties=True
                        ).__str__()
                        base = name.rsplit(".", 1)[0]
                        refined_cifs.append(
                            (f"{base}_refined_sg{sg_num}.cif", cif_str)
                        )
                    except Exception as e:
                        errors.append((name, f"refined CIF: {e}"))
                except Exception as e:
                    errors.append((name, str(e)))
                    rows.append({
                        "File": name,
                        "Formula": "—",
                        "Sites": "—",
                        "Space group": "Error",
                        "Crystal system": "—",
                        "Point group": "—",
                        "Hall symbol": "—",
                        "Sym. operations": "—",
                    })
                progress.progress((i + 1) / max(len(all_files), 1),
                                  text=f"Analyzed {i + 1}/{len(all_files)}")
            progress.empty()

            if rows:
                df_sym = pd.DataFrame(rows)
                st.dataframe(df_sym, width="stretch", hide_index=True)
                csv_bytes = df_sym.to_csv(index=False).encode("utf-8")
                dl_c1, dl_c2 = st.columns(2)
                with dl_c1:
                    st.download_button(
                        "⬇️ Download symmetry summary (CSV)",
                        data=csv_bytes,
                        file_name=f"symmetry_summary_symprec_{sym_tol:.5f}.csv",
                        mime="text/csv",
                        key="se_sym_csv_dl",
                        type="primary",
                        width="stretch",
                    )
                with dl_c2:
                    if len(refined_cifs) == 1:
                        fname, cif_str = refined_cifs[0]
                        st.download_button(
                            "⬇️ Download refined CIF",
                            data=cif_str.encode("utf-8"),
                            file_name=fname,
                            mime="chemical/x-cif",
                            key="se_sym_cif_dl",
                            type="primary",
                            width="stretch",
                        )
                    elif len(refined_cifs) > 1:
                        import zipfile
                        zip_buf = io.BytesIO()
                        with zipfile.ZipFile(zip_buf, "w",
                                             zipfile.ZIP_DEFLATED) as zf:
                            for fname, cif_str in refined_cifs:
                                zf.writestr(fname, cif_str)
                        st.download_button(
                            f"⬇️ Download refined CIFs (ZIP, {len(refined_cifs)} files)",
                            data=zip_buf.getvalue(),
                            file_name=f"refined_cifs_symprec_{sym_tol:.5f}.zip",
                            mime="application/zip",
                            key="se_sym_cif_zip_dl",
                            type="primary",
                            width="stretch",
                        )
                    else:
                        st.button(
                            "⬇️ Download refined CIF",
                            disabled=True, width="stretch",
                            help="No refined structures available.",
                            key="se_sym_cif_dl_disabled",
                        )
                st.markdown("<br><br><br>", unsafe_allow_html=True)
            if errors:
                with st.expander(f"⚠️ {len(errors)} structure(s) could not be analyzed"):
                    for name, msg in errors:
                        st.write(f"**{name}**: {msg}")

    with tab_lattice:
        lat_col, add_col = st.columns([3, 2])
        with lat_col, st.container(border=True):
            new_a, new_b, new_c, new_alpha, new_beta, new_gamma, lat_key = _lattice_section(structure, selected_file)
        # Stored before the add panel is drawn, so its preview and the added
        # structure use the values just entered.
        previous_lattice = st.session_state.get(lat_key)
        st.session_state[lat_key] = {
            "a": new_a, "b": new_b, "c": new_c,
            "alpha": new_alpha, "beta": new_beta, "gamma": new_gamma,
        }
        if previous_lattice and previous_lattice != st.session_state[lat_key]:
            st.rerun()
        with add_col, st.container(border=True):
            _render_add_section("lat", compact=True)
        st.markdown("<br><br>", unsafe_allow_html=True)

    with tab_atoms:
        load_atoms_check = st.checkbox(
            "\U0001f4e5 Load & edit atomic positions",
            value=bool(st.session_state.get("se_atoms_loaded")),
            key=f"se_load_atoms_cb_{selected_file}",
        )
        if load_atoms_check and not st.session_state.get("se_atoms_loaded"):
            st.session_state["se_atoms"] = st.session_state.get("se_atoms") or _load_atoms_from_structure(structure)
            st.session_state["se_atoms_loaded"] = True
        if not load_atoms_check and st.session_state.get("se_atoms_loaded"):
            st.session_state["se_atoms_loaded"] = False

        if st.session_state.get("se_atoms_loaded"):
            atoms = st.session_state["se_atoms"]
            if atoms is None:
                atoms = _load_atoms_from_structure(structure)
                st.session_state["se_atoms"] = atoms
            atoms_col, add_col = st.columns([3, 2])
            with atoms_col, st.container(border=True):
                updated_atoms = _atoms_section(atoms, structure, selected_file)
            # Stored before the add panel is drawn, so its preview and the
            # added structure include the edits just made.
            st.session_state["se_atoms"] = updated_atoms
            if updated_atoms != atoms:
                st.rerun()
            with add_col, st.container(border=True):
                _render_add_section("atoms", compact=True)
            st.markdown("<br><br>", unsafe_allow_html=True)

    with tab_export:
        st.markdown(
            "<div style='background:#fff8e1;border-left:4px solid #f59e0b;border-radius:6px;"
            "padding:9px 14px;margin-bottom:16px;font-size:0.9rem;'>"
            "Download the current structure (combining any lattice and atomic edits) in your chosen format.</div>",
            unsafe_allow_html=True,
        )
        try:
            export_struct_exp = _build_export_struct()
            _ln = export_struct_exp.lattice
            st.markdown(
                f"<div style='background:#f0fff4;border-radius:8px;padding:8px 14px;margin-bottom:14px;"
                f"font-size:0.88rem;color:#065f46;'>"
                f"<b>Structure to export:</b> {export_struct_exp.composition.reduced_formula} · "
                f"{len(export_struct_exp)} sites · "
                f"a={_ln.a:.4f} b={_ln.b:.4f} c={_ln.c:.4f} \u00c5 · "
                f"V={_ln.volume:.2f} \u00c5\u00b3</div>",
                unsafe_allow_html=True,
            )
            dl_format_exp = st.selectbox(
                "Download format", ["CIF", "VASP (POSCAR)", "LAMMPS", "XYZ"],
                key=f"se_dl_fmt_exp_{selected_file}",
            )
            try:
                fc_exp, dn_exp, mime_exp = _build_download_content(
                    export_struct_exp, dl_format_exp, f"{selected_file}_exp"
                )
                if fc_exp:
                    st.download_button(
                        label=f"\u2b07\ufe0f Download {dl_format_exp}",
                        data=fc_exp, file_name=dn_exp, mime=mime_exp,
                        key=f"se_dl_exp_{selected_file}_{dl_format_exp}",
                        type="primary",
                    )
            except Exception as e:
                st.error(f"Error preparing download: {e}")
        except Exception as e:
            st.error(f"Cannot build structure for export: {e}")
        st.markdown("<br><br>", unsafe_allow_html=True)

    return _merge_uploaded_files(uploaded_files)
