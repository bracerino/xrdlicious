use xrd_ui::{
    cif, crystal::*, editor::Editor, geometry::PolyhedraSet, plot::Plot, powder, symmetry,
};

const STO: &str = include_str!("../../examples/SrTiO3.cif");
const TI: &str = include_str!("../../example_structures_experiment/Ti_hcp.cif");
const BTO: &str = include_str!("../../example_structures_experiment/BaTiO3_tetra.cif");

#[test]
fn expand_and_round_trip() {
    for (text, n) in [(STO, 5), (TI, 2), (BTO, 5)] {
        let c = cif::parse(text).unwrap();
        assert_eq!(c.sites.len(), n);
        let copy = cif::parse(&c.cif()).unwrap();
        assert_eq!(c.cell, copy.cell);
        for (a, b) in c.sites.iter().zip(copy.sites) {
            assert_eq!(a.species, b.species);
            for j in 0..3 {
                assert!((a.f[j] - b.f[j]).abs() < 1e-8)
            }
        }
    }
    let missing=STO.split("loop_\n_space_group_symop").next().unwrap().to_string()+"loop_\n_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\nO 0 0 0";
    assert!(cif::parse(&missing).is_err());
}
#[test]
fn pymatgen_reference() {
    // pymatgen 2026.5.4, primitive=False, same 2θ limits and wavelength.
    for (text, count, angle, intensity, nd) in [
        (STO, 13, 26.476376297, 3.955138200, 5.127856424),
        (TI, 12, 41.631170649, 25.117968662, 21.057930453),
        (BTO, 30, 25.731356687, 9.876198524, 0.867737872),
    ] {
        let c = cif::parse(text).unwrap();
        for (neutron, expected) in [(false, intensity), (true, nd)] {
            let p = powder::pattern(&c, 1.7889, neutron, 20., 125.).unwrap();
            assert_eq!(p.len(), count);
            assert!((p[0][0] - angle).abs() < 1e-7);
            assert!((p[0][1] - expected).abs() < 1e-7);
        }
    }
}
#[test]
fn skew_drag_and_undo() {
    let mut m = cif::parse(STO).unwrap();
    m.cell = [3., 4., 5., 79., 84., 116.];
    let mut e = Editor::default();
    e.load(m.clone()).unwrap();
    e.selected = Some(1);
    e.rotate(1.3, 0.32);
    let pos = |e: &mut Editor| {
        let scene =
            serde_json::to_value(e.scene(640., 480., 1., true, None, None).unwrap()).unwrap();
        let site = scene["points"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p[0] == 1)
            .unwrap();
        serde_json::from_value::<Vec3>(site[1].clone()).unwrap()
    };
    let before = pos(&mut e);
    assert!(e
        .dragged(1244., -300., true)
        .unwrap()
        .iter()
        .all(|v| (0.0..1.0).contains(v)));
    m.sites[1].f = e.dragged(42., -12., false).unwrap();
    e.change(m.clone()).unwrap();
    let after = pos(&mut e);
    for j in 0..3 {
        assert!((after[j] - before[j] - [42., -12., 0.][j]).abs() < 1e-8)
    }
    e.history(false);
    assert_eq!(e.crystal().unwrap().sites[1].f, [0.5; 3]);
    e.history(true);
    assert_eq!(&m, e.crystal().unwrap());
    m.sites[1].f = [1., 0., 0.];
    assert!(e.change(m).is_err());
}
#[test]
fn dense_peaks_and_zoom() {
    let mut p = Plot::default();
    let mut line: Vec<_> = (0..1_000_000).map(|i| [i as f64, 1.]).collect();
    line[500_003][1] = 100.;
    line[500_002][1] = -10.;
    p.load(vec![line]).unwrap();
    let visible = p.visible(800);
    let v = &visible[0];
    assert!(v.contains(&500_003) && v.contains(&500_002));
    assert!(v.len() <= 3204);
    assert!(v.windows(2).all(|p| p[0] < p[1]));
    assert_eq!(p.nearest(500_003.1), [Some(500_003)]);
    let range = p.navigate(0.01, 0.5, 0.);
    assert!(range[0] > 490_000. && range[1] < 510_000.);
    assert_eq!(p.navigate(0., 0., 0.), [0., 999_999.]);
}

#[test]
fn live_pattern_matches_full_rebuild() {
    let mut preview = powder::Preview::default();
    let mut c = cif::parse(STO).unwrap();
    let mut compare = |c: &Crystal, neutron: bool| {
        let live = preview.intensities(c, 1.7889, neutron, 20., 125.).unwrap();
        let full = powder::Preview::default()
            .intensities(c, 1.7889, neutron, 20., 125.)
            .unwrap();
        assert_eq!(live.len(), full.len());
        for (a, b) in live.iter().zip(full) {
            assert_eq!(a[0], b[0]);
            assert!((a[1] - b[1]).abs() < 1e-8 * b[1].max(1.));
        }
    };
    for neutron in [false, true] {
        compare(&c, neutron);
        c.sites[1].species = vec![("Fe".into(), 0.55), ("Ti".into(), 0.25)];
        for i in 1..50 {
            c.sites[1].f[0] = i as f64 / 100.;
            compare(&c, neutron);
        }
        c.cell[2] = 4.055;
        compare(&c, neutron);
        c.sites.remove(0);
        compare(&c, neutron);
    }
}

#[test]
fn periodic_coordination_and_bonds() {
    let mut e = Editor::default();
    let mut m = cif::parse(STO).unwrap();
    e.load(m.clone()).unwrap();
    e.settings.tolerance = Some(1.15);
    e.settings.polyhedra = vec![PolyhedraSet {
        center: "Ti".into(),
        ligand: "O".into(),
        ..Default::default()
    }];
    let scene = e.scene(640., 480., 1., true, None, None).unwrap();
    assert_eq!(scene.geometry.faces.len(), 8);
    assert_eq!(scene.geometry.bonds.len(), 30);
    e.rotate(1.2, 0.3);
    let no_images = e.scene(640., 480., 1., false, None, None).unwrap();
    assert_eq!(no_images.geometry.faces.len(), 8);
    m.sites.remove(2);
    e.change(m).unwrap();
    let open = e.scene(640., 480., 1., true, None, None).unwrap().geometry;
    // One oxygen site less removes two opposite vertices.
    assert_eq!((open.shapes[0].kind, open.faces.len()), ("Square plane", 1));
}

#[test]
fn lattice_system_from_number_or_operations() {
    for (text, expected) in [(STO, "cubic"), (BTO, "tetragonal"), (TI, "hexagonal")] {
        assert_eq!(cif::parse_with_system(text).unwrap().1, expected);
        let no_number = text
            .lines()
            .filter(|l| !l.to_ascii_lowercase().contains("_number"))
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(cif::parse_with_system(&no_number).unwrap().1, expected);
    }
    let p1 = cif::parse(STO).unwrap().cif();
    assert_eq!(cif::parse_with_system(&p1).unwrap().1, "triclinic");
}

#[test]
fn cell_expansion_preserves_scale_until_refit() {
    let mut e = Editor::default();
    let mut m = cif::parse(STO).unwrap();
    e.load(m.clone()).unwrap();
    e.rotate(0., 0.);
    let edge = |e: &mut Editor, draft| {
        let c = e.scene(640., 480., 1., true, None, draft).unwrap().corners;
        c[1][0] - c[0][0]
    };
    let before = edge(&mut e, None);
    for v in &mut m.cell[..3] {
        *v *= 1.1;
    }
    let expanded = edge(&mut e, Some(m.cell));
    assert!((expanded / before - 1.1).abs() < 1e-10);
    assert_eq!(edge(&mut e, None), before);
    e.change(m.clone()).unwrap();
    assert_eq!(edge(&mut e, None), expanded);
    e.history(false);
    assert_eq!(edge(&mut e, None), before);
    e.history(true);
    e.fit(m.cell).unwrap();
    assert!((edge(&mut e, None) - before).abs() < 1e-8);
}

#[test]
fn filtered_geometry_and_periodic_contacts() {
    let mut e = Editor::default();
    e.load(cif::parse(STO).unwrap()).unwrap();
    e.settings.tolerance = Some(1.15);
    e.settings.bond_pair = ["O".into(), "Ti".into()];
    e.settings.polyhedra = vec![PolyhedraSet {
        center: "Ti".into(),
        ligand: "O".into(),
        ..Default::default()
    }];
    let scene = |e: &mut Editor, images| e.scene(640., 480., 1., images, None, None).unwrap();
    let full = scene(&mut e, true);
    assert_eq!(full.geometry.bonds.len(), 6);
    assert_eq!(full.geometry.faces.len(), 8);
    for [a, b] in full.geometry.bonds {
        let length = ((a[0] - b[0]) / full.scale)
            .hypot((a[1] - b[1]) / full.scale)
            .hypot(a[2] - b[2]);
        assert!((length - 1.95295).abs() < 1e-8);
    }
    assert_eq!(scene(&mut e, false).geometry.bonds.len(), 3);
    e.settings.extend = true;
    let extended = scene(&mut e, false);
    assert_eq!(extended.geometry.bonds.len(), 9);
    assert_eq!(extended.geometry.outer.len(), 6);
    e.settings.polyhedra[0].atoms = vec![(0, 0)];
    assert!(scene(&mut e, true).geometry.faces.is_empty());
    e.settings.polyhedra[0].atoms = vec![(1, 0)];
    e.settings.polyhedra[0].fixed = true;
    e.settings.polyhedra[0].cutoff = Some(1.9);
    assert!(scene(&mut e, true).geometry.faces.is_empty());
    e.settings.polyhedra[0].cutoff = Some(2.1);
    assert_eq!(scene(&mut e, true).geometry.faces.len(), 8);
    e.settings.polyhedra[0].ligand = "Sr".into();
    assert!(scene(&mut e, true).geometry.faces.is_empty());
}

#[test]
fn site_breaks_centering_in_a_previously_empty_range() {
    let mut crystal = cif::parse(include_str!("centred.cif")).unwrap();
    for neutron in [false, true] {
        let mut preview = powder::Preview::default();
        let mut first = |c: &Crystal| preview.intensities(c, 1.7889, neutron, 33., 36.).unwrap();
        assert!(first(&crystal).is_empty());
        crystal.sites.push(Site {
            species: vec![("O".into(), 1.)],
            f: [0.23, 0.31, 0.42],
        });
        let peaks = first(&crystal);
        assert_eq!(peaks.len(), 1);
        assert!((peaks[0][0] - 2. * (1.7889_f64 / 6.).asin().to_degrees()).abs() < 1e-8);
        crystal.sites.last_mut().unwrap().species[0].1 = 0.5;
        assert!((first(&crystal)[0][1] / peaks[0][1] - 0.25).abs() < 1e-10);
        crystal.sites.pop();
        assert!(first(&crystal).is_empty());
    }
}

#[test]
fn lattice_edits_follow_reflections() {
    let original = cif::parse(STO).unwrap();
    let beam = (1.7889, false, 20., 125.);
    let mut c = powder::Comparator::default();
    let same = c
        .compare(Some(original.clone()), &original, beam, true)
        .unwrap();
    let labels: Vec<_> = same.reference.iter().map(|s| s.2.as_str()).collect();
    assert_eq!(&labels[..5], ["(100)", "(110)", "(111)", "(200)", "(210)"]);
    assert!(labels.contains(&"(300) (221)") || labels.contains(&"(221) (300)"));
    assert!(same.same_cell && same.rows.iter().all(|r| r.original == r.edited));

    // Uniform expansion only shifts peaks. One further peak enters the range.
    let mut model = original.clone();
    model.cell[..3].fill(4.1);
    let moved = c.compare(None, &model, beam, true).unwrap();
    assert!(moved.tracked);
    let both = |r: &&powder::Row| r.original.0.is_some() && r.edited.0.is_some();
    assert_eq!(moved.rows.iter().filter(both).count(), 13);
    assert_eq!(moved.rows.len(), 14);
    let extra = moved.rows.iter().find(|r| r.original.0.is_none()).unwrap();
    assert!(extra.outside);
    let positions = c.compare(None, &model, beam, false).unwrap();
    assert_eq!(positions.rows.len(), 27);

    // A tetragonal strain splits (110). The shares add up to the original.
    model.cell = original.cell;
    model.cell[2] = 4.05;
    let split = c.compare(None, &model, beam, true).unwrap();
    let parent = split.reference[1].0;
    let parts: Vec<_> = split
        .rows
        .iter()
        .filter(|r| r.original.0 == Some(parent))
        .collect();
    let names: Vec<_> = parts.iter().map(|r| r.hkl.as_str()).collect();
    assert_eq!(names, ["(101)", "(110)"]);
    let sum: f64 = parts.iter().map(|r| r.original.1).sum();
    assert!((sum / split.reference[1].1 - 1.).abs() < 1e-10);
    for side in [|r: &powder::Row| r.original.1, |r: &powder::Row| r.edited.1] {
        assert!(split.rows.iter().all(|r| side(r).is_finite()));
    }
    let total: f64 = split.rows.iter().map(|r| r.edited.1).sum();
    let peaks: f64 = split.edited.iter().map(|s| s.1).sum();
    assert!((total / peaks - 1.).abs() < 1e-4);

    let hcp = cif::parse(TI).unwrap();
    let ti = c.compare(Some(hcp.clone()), &hcp, beam, true).unwrap();
    let labels: Vec<_> = ti.edited.iter().map(|s| s.2.as_str()).collect();
    assert_eq!(
        &labels[..6],
        ["(100)", "(002)", "(101)", "(102)", "(110)", "(103)"]
    );
    assert!(c
        .compare(None, &hcp, (1.5, false, 20., 125.), true)
        .is_err());
}

#[test]
fn surroundings_views_and_distortion() {
    let mut e = Editor::default();
    let mut m = cif::parse(STO).unwrap();
    e.load(m.clone()).unwrap();
    e.selected = Some(1);
    let near = e.surroundings(None, None, None).unwrap();
    assert_eq!((near[0].element.as_str(), near[0].count), ("O", 6));
    assert!((near[0].distance - 1.95295).abs() < 1e-8 && !near[0].short);
    assert_eq!((near[1].element.as_str(), near[1].count), ("Sr", 8));
    let probe = Site {
        species: vec![("O".into(), 1.)],
        f: [0.5, 0.5, 0.6],
    };
    let close = e.surroundings(None, Some(probe.clone()), None).unwrap();
    assert!(close[0].short && close[0].element == "Ti" && close[0].count == 1);

    e.settings.polyhedra = vec![PolyhedraSet {
        center: "Ti".into(),
        ..Default::default()
    }];
    let scene = e.scene(640., 480., 1., true, None, None).unwrap();
    let shape = &scene.geometry.shapes[0];
    assert!(shape.site == 1 && (shape.mean - 1.95295).abs() < 1e-8);
    assert!(shape.variance.unwrap() < 1e-12);
    m.sites[1].f[0] = 0.55;
    e.change(m).unwrap();
    let scene = e.scene(640., 480., 1., true, None, None).unwrap();
    assert!(scene.geometry.shapes[0].variance.unwrap() > 1.);

    // Looking down an axis puts both of its ends at one screen position.
    let mut skew = e.crystal().unwrap().clone();
    skew.cell = [3., 4., 5., 79., 84., 116.];
    e.change(skew).unwrap();
    for axis in 0..3 {
        let toward = std::array::from_fn(|i| (i == axis) as u8 as f64);
        let up = std::array::from_fn(|i| (i == (axis + 2) % 3) as u8 as f64);
        e.camera = e.orient(toward, true, up, 0.).unwrap().0;
        let c = e.scene(640., 480., 1., true, None, None).unwrap().corners;
        let end = c[1 << axis];
        assert!((end[0] - c[0][0]).hypot(end[1] - c[0][1]) < 1e-6);
        assert!(end[2] > c[0][2]);
    }
}

#[test]
fn kept_polyhedra_and_atoms_beyond_the_cell() {
    let mut e = Editor::default();
    let mut m = cif::parse(STO).unwrap();
    e.load(m.clone()).unwrap();
    let set = |center: &str| PolyhedraSet {
        center: center.into(),
        ligand: "O".into(),
        ..Default::default()
    };
    e.settings.complete = true;
    e.settings.polyhedra = vec![set("Ti"), set("Sr")];
    e.settings.polyhedra[1].atoms = vec![(0, 0)];
    let view = |e: &mut Editor| e.scene(640., 480., 1., true, None, None).unwrap().geometry;
    // SrO12 cuboctahedron: 8 triangles and 6 squares. Only 3 of its 12
    // oxygens belong to the drawn cell.
    let g = view(&mut e);
    assert_eq!((g.polyhedra, g.faces.len()), (2, 8 + 14));
    assert_eq!(g.faces.iter().filter(|f| f.len() == 4).count(), 6);
    assert_eq!(g.shapes[0].kind, "Octahedron");
    assert_eq!(
        (g.shapes[1].vertices, g.shapes[1].kind),
        (12, "Cuboctahedron")
    );
    assert_eq!(g.outer.len(), 9);
    // All eight corner copies share many of their outer atoms.
    e.settings.polyhedra[1].atoms.clear();
    let all = view(&mut e);
    assert_eq!(all.polyhedra, 9);
    let mut spots: Vec<_> = all
        .outer
        .iter()
        .map(|p| p.1.map(|v| (v * 1e4).round() as i64))
        .collect();
    spots.sort_unstable();
    spots.dedup();
    assert_eq!(spots.len(), all.outer.len());

    // Shift the origin so that the TiO6 octahedra sit on the corners.
    for s in &mut m.sites {
        s.f = s.f.map(|v| (v + 0.5).rem_euclid(1.));
    }
    e.change(m).unwrap();
    e.settings.polyhedra = vec![set("Ti")];
    e.settings.tolerance = Some(1.15);
    e.settings.bond_pair = ["Ti".into(), "O".into()];
    let g = view(&mut e);
    // 12 edge oxygens are inside. Each corner has 3 more outside.
    assert_eq!((g.polyhedra, g.outer.len(), g.bonds.len()), (8, 24, 48));
    e.settings.extend = true;
    assert_eq!(view(&mut e).bonds.len(), 48);
    e.settings.complete = false;
    e.settings.extend = false;
    let g = view(&mut e);
    assert_eq!((g.polyhedra, g.outer.len(), g.bonds.len()), (8, 0, 24));
}

#[test]
fn orientation_matches_the_classic_view() {
    let mut e = Editor::default();
    let mut m = cif::parse(STO).unwrap();
    m.cell = [3., 4., 5., 79., 84., 116.];
    e.load(m.clone()).unwrap();
    let rows = basis(m.cell).unwrap();
    let (hkl, uvw) = ([1., -2., 1.], [1., 1., 1.]);
    let (camera, d) = e.orient(hkl, false, uvw, 0.).unwrap();
    // The normal of (hkl) faces the viewer, so vectors in the plane have no
    // depth. [111] lies in the plane and points up (negative screen y).
    let screen = |c: Basis, f| {
        let v = cart(rows, f);
        c.map(|row| dot(row, v))
    };
    let up = screen(camera, uvw);
    assert!(up[0].abs() < 1e-9 && up[1] < 0. && up[2].abs() < 1e-9);
    // One step in h along a advances by one plane spacing.
    assert!((screen(camera, [1., 0., 0.])[2] - d).abs() < 1e-9);
    // Right-handed on screen: right × up points at the viewer.
    let [x, y, z] = camera;
    let up = y.map(|v| -v);
    let cross = [
        x[1] * up[2] - x[2] * up[1],
        x[2] * up[0] - x[0] * up[2],
        x[0] * up[1] - x[1] * up[0],
    ];
    assert!((dot(cross, z) - 1.).abs() < 1e-12);
    let (rolled, _) = e.orient(hkl, false, uvw, 90.).unwrap();
    let right = screen(rolled, uvw);
    assert!(right[0] > 0. && right[1].abs() < 1e-9);
    assert!(e.orient([0.; 3], false, uvw, 0.).is_err());
}

#[test]
fn symmetry_after_edits() {
    let sto = cif::parse(STO).unwrap();
    let s = symmetry::find(&sto, 0.01).unwrap();
    assert_eq!((s.number, s.system, s.orbits.len()), (221, "cubic", 3));
    assert_eq!(s.orbits[2].sites.len(), 3);
    assert_eq!(s.ideal, sto);
    for (text, number) in [(TI, 194), (BTO, 99)] {
        assert_eq!(
            symmetry::find(&cif::parse(text).unwrap(), 0.01)
                .unwrap()
                .number,
            number
        );
    }
    // Moving Ti along c leaves P4mm. A second species lowers it further.
    let mut m = sto.clone();
    m.sites[1].f[2] = 0.52;
    assert_eq!(symmetry::find(&m, 0.01).unwrap().number, 99);
    assert_eq!(symmetry::find(&m, 0.2).unwrap().number, 221);
    assert_eq!(symmetry::find(&m, 0.2).unwrap().ideal, sto);
    m.sites[1].species = vec![("Ti".into(), 0.5), ("Fe".into(), 0.5)];
    assert_eq!(symmetry::find(&m, 0.01).unwrap().number, 99);

    // Snap small deviations back, in the same setting and site order.
    let mut noisy = sto.clone();
    noisy.cell[1] += 0.002;
    noisy.sites[1].f = [0.5008, 0.4995, 0.5004];
    noisy.sites[4].f[0] += 0.0007;
    let s = symmetry::find(&noisy, 0.02).unwrap();
    assert_eq!(s.number, 221);
    assert!(s.largest_shift > 1e-3 && s.largest_shift < 0.01);
    assert_eq!(symmetry::find(&s.ideal, 1e-5).unwrap().number, 221);
    let [a, b, c, ..] = s.ideal.cell;
    assert!(a == b && b == c);
}

#[test]
fn equivalent_sites_follow() {
    let number = |c: &Crystal| symmetry::find(c, 1e-4).unwrap().number;
    let sto = cif::parse(STO).unwrap();
    let mut e = Editor::default();
    e.load(sto.clone()).unwrap();
    e.selected = Some(2);
    assert!(e.replaced(sto.sites[2].clone(), true).is_err());
    e.group = Some(symmetry::find(&sto, 0.01).unwrap().group);
    // All three oxygens change element. Ti cannot leave its fixed point.
    let f = Site {
        species: vec![("F".into(), 1.)],
        ..sto.sites[2].clone()
    };
    let m = e.replaced(f, true).unwrap();
    assert!(m.sites[2..].iter().all(|s| s.species[0].0 == "F") && number(&m) == 221);
    e.selected = Some(1);
    let mut ti = sto.sites[1].clone();
    ti.f = [0.55, 0.5, 0.5];
    assert_eq!(e.replaced(ti, true).unwrap(), sto);
    // A general position gives 48 sites, near the centre of an edge 3 or so.
    let h = |f| Site {
        species: vec![("H".into(), 1.)],
        f,
    };
    let m = e.added(h([0.11, 0.23, 0.37]), true).unwrap();
    assert_eq!((m.sites.len() - 5, number(&m)), (48, 221));
    let m = e.added(h([0.51, 0.01, 0.02]), true).unwrap();
    assert_eq!((m.sites.len() - 5, m.sites[5].f), (3, [0.5, 0., 0.]));
    assert_eq!(number(&m), 221);
    // Move one of 6 sites on an axis off it. It stays on the axis.
    let m = e.added(h([0.3, 0., 0.]), true).unwrap();
    assert_eq!(m.sites.len(), 11);
    e.change(m.clone()).unwrap();
    e.selected = Some(5);
    let moved = e.replaced(h([0.34, 0.03, -0.02]), true).unwrap();
    assert!((moved.sites[5].f[0] - 0.34).abs() < 1e-9 && moved.sites[5].f[1].abs() < 1e-9);
    assert_eq!(number(&moved), 221);
    let m = e.known().unwrap().remove(&m, 7).unwrap();
    assert_eq!(m, sto);
    // A tetragonal strain leaves 16 of the 48 operations.
    let mut strained = e.crystal().unwrap().clone();
    strained.cell[2] = 4.1;
    e.change(strained).unwrap();
    assert_eq!(e.known().unwrap().operations.len(), 16);
}
