// Display geometry in Cartesian Å. Projection happens only after finding
// neighbours, so rotating or zooming cannot change a bond or coordination.
use crate::crystal::*;
use serde::{Deserialize, Serialize};
use std::{
    array::from_fn,
    collections::{HashMap, HashSet},
    sync::LazyLock,
};

// Same radii and fallback as the advanced viewer.
static RADII: LazyLock<HashMap<String, f64>> =
    LazyLock::new(|| serde_json::from_str(include_str!("../data/covalent_radii.json")).unwrap());

#[derive(Default, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub tolerance: Option<f64>,
    pub bond_pair: [String; 2],
    pub extend: bool,
    pub all_contacts: bool,
    pub polyhedra: Vec<PolyhedraSet>,
    // Draw the vertices of polyhedra that lie outside the cell.
    pub complete: bool,
}

// Several sets can be shown together, such as TiO6 and SrO12.
#[derive(Clone, Default, Deserialize)]
#[serde(default)]
pub struct PolyhedraSet {
    pub center: String,
    pub ligand: String,
    // Site and ordinal of its drawn copy. Empty means every centre.
    pub atoms: Vec<(usize, usize)>,
    pub fixed: bool,
    pub cutoff: Option<f64>,
    pub window: Option<f64>,
}

#[derive(Default, Serialize)]
pub struct Geometry {
    pub bonds: Vec<[Vec3; 2]>,
    pub bond_sites: Vec<[usize; 2]>,
    // Periodic neighbours beyond the drawn cell, needed by bonds or polyhedra.
    pub outer: Vec<(usize, Vec3)>,
    pub faces: Vec<Vec<Vec3>>,
    // Central site and set of each face.
    pub face_sites: Vec<(usize, usize)>,
    pub polyhedra: usize,
    pub shapes: Vec<Shape>,
    // Neighbour count within the cutoff for centres without a polyhedron.
    pub coordination: Vec<(usize, usize)>,
    pub limited: bool,
}

#[derive(Debug, Serialize)]
pub struct Shape {
    pub set: usize,
    pub site: usize,
    pub vertices: usize,
    pub kind: &'static str,
    pub mean: f64,
    // Bond-angle variance in deg², for octahedra.
    pub variance: Option<f64>,
}

fn sub(a: Vec3, b: Vec3) -> Vec3 {
    from_fn(|i| a[i] - b[i])
}
fn add(a: Vec3, b: Vec3) -> Vec3 {
    from_fn(|i| a[i] + b[i])
}
fn bin(p: Vec3, side: f64) -> [i64; 3] {
    p.map(|v| (v / side).floor() as i64)
}

// Distance, vector from the centre and site index, sorted by distance.
type Contact = (f64, Vec3, usize);

fn name(vertices: &[Vec3], faces: usize, octahedral: bool) -> &'static str {
    let opposed = || {
        vertices.iter().all(|&a| {
            vertices.iter().any(|&b| {
                let d = add(a, b);
                dot(d, d) < 0.1 * dot(a, a)
            })
        })
    };
    match (vertices.len(), faces) {
        (3, 1) => "Triangle",
        (4, 1) => "Square plane",
        (4, 4) => "Tetrahedron",
        (5, 5) => "Square pyramid",
        (5, 6) => "Trigonal bipyramid",
        (6, _) if octahedral => "Octahedron",
        (6, 5) => "Trigonal prism",
        (8, 6) => "Cube",
        (12, 14) if opposed() => "Cuboctahedron",
        (12, 14) => "Anticuboctahedron",
        _ => "Polyhedron",
    }
}

// Six neighbours arranged as three nearly antipodal pairs.
fn octahedron(shell: &mut [Contact]) -> Option<[[Vec3; 2]; 3]> {
    if shell.len() != 6 {
        return None;
    }
    let mut pairs = [[[0.; 3]; 2]; 3];
    for (i, pair) in pairs.iter_mut().enumerate() {
        let j = 2 * i;
        let (r, a, _) = shell[j];
        let cosine = |k: usize| dot(a, shell[k].1) / (r * shell[k].0);
        let k = (j + 1..6).min_by(|&u, &v| cosine(u).total_cmp(&cosine(v)))?;
        if cosine(k) > -0.78 {
            return None;
        }
        shell.swap(j + 1, k);
        *pair = [a, shell[j + 1].1];
    }
    for i in 0..3 {
        for j in 0..i {
            for a in pairs[i] {
                for b in pairs[j] {
                    if dot(a, b).abs() > 0.60 * (dot(a, a) * dot(b, b)).sqrt() {
                        return None;
                    }
                }
            }
        }
    }
    Some(pairs)
}

// Robinson bond-angle variance over the twelve cis angles.
fn distortion(pairs: &[[Vec3; 2]; 3]) -> f64 {
    let length = |v: Vec3| dot(v, v).sqrt();
    let mut sum = 0.;
    for i in 0..3 {
        for j in 0..i {
            for a in pairs[i] {
                for b in pairs[j] {
                    let cosine = dot(a, b) / (length(a) * length(b));
                    sum += (cosine.clamp(-1., 1.).acos().to_degrees() - 90.).powi(2);
                }
            }
        }
    }
    sum / 11.
}

#[derive(Debug, Serialize)]
pub struct Neighbour {
    pub element: String,
    pub distance: f64,
    pub count: usize,
    // Shorter than 60% of the summed covalent radii at overlapping occupancy.
    pub short: bool,
}

// Closest periodic neighbours of a position within 4 Å, grouped by distance.
pub fn neighbours(
    sites: &[Site],
    lattice: Basis,
    f: Vec3,
    species: &[(String, f64)],
    own: Option<usize>,
) -> Vec<Neighbour> {
    const CUTOFF: f64 = 4.;
    let main = |s: &[(String, f64)]| {
        s.iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .and_then(|(el, _)| RADII.get(el).copied())
            .unwrap_or(1.5)
    };
    let total = |s: &[(String, f64)]| s.iter().map(|x| x.1).sum::<f64>();
    let reach = reciprocal(lattice).map(|v| CUTOFF * dot(v, v).sqrt());
    if reach.iter().any(|&r| r > 10.) {
        return vec![];
    }
    let mut found: Vec<Neighbour> = vec![];
    for (j, site) in sites.iter().enumerate() {
        let d = sub(site.f, f);
        let lower: [i32; 3] = from_fn(|i| (-reach[i] - d[i]).ceil() as i32);
        let upper: [i32; 3] = from_fn(|i| (reach[i] - d[i]).floor() as i32);
        let limit = 0.6 * (main(species) + main(&site.species));
        for a in lower[0]..=upper[0] {
            for b in lower[1]..=upper[1] {
                for c in lower[2]..=upper[2] {
                    let v = cart(lattice, add(d, [a, b, c].map(f64::from)));
                    let distance = dot(v, v).sqrt();
                    if distance > CUTOFF || (own == Some(j) && distance < 1e-6) {
                        continue;
                    }
                    let element: Vec<_> = site.species.iter().map(|x| x.0.as_str()).collect();
                    found.push(Neighbour {
                        element: element.join("/"),
                        distance,
                        count: 1,
                        short: distance < limit && total(species) + total(&site.species) > 1.000001,
                    });
                }
            }
        }
    }
    found.sort_by(|a, b| a.distance.total_cmp(&b.distance));
    let mut groups: Vec<Neighbour> = vec![];
    for n in found {
        if let Some(g) = groups.iter_mut().find(|g| {
            g.element == n.element && g.short == n.short && n.distance - g.distance < 0.002
        }) {
            g.count += 1;
        } else if groups.len() < 4 {
            groups.push(n);
        } else {
            break;
        }
    }
    groups
}

// Vertices of any polyhedron: everything within the cutoff, or the shell up
// to the largest gap (at least 12%) inside the search window.
fn shell_size(shell: &[Contact], settings: &PolyhedraSet) -> usize {
    if settings.fixed || shell.is_empty() {
        return shell.len();
    }
    let reach = shell[0].0 * settings.window.unwrap_or(1.45) + 1e-6;
    let n = shell.partition_point(|p| p.0 <= reach);
    let gap = |i: &usize| shell[*i].0 / shell[i - 1].0;
    match (1..n).max_by(|a, b| gap(a).total_cmp(&gap(b)).then(b.cmp(a))) {
        Some(i) if gap(&i) > 1.12 => i,
        _ => n,
    }
}

// Convex hull as ordered polygons, so flat faces have no diagonals. Shells
// are small enough to test every plane through three vertices.
fn hull(points: &[Vec3]) -> Vec<Vec<Vec3>> {
    let n = points.len();
    let mut found: Vec<(u32, Vec3)> = vec![];
    if !(3..=32).contains(&n) {
        return vec![];
    }
    let size = points.iter().map(|&p| dot(p, p)).fold(0., f64::max).sqrt();
    for i in 0..n {
        for j in i + 1..n {
            for k in j + 1..n {
                let normal = cross(sub(points[j], points[i]), sub(points[k], points[i]));
                let length = dot(normal, normal).sqrt();
                if length < 1e-6 * size * size {
                    continue;
                }
                let normal = normal.map(|v| v / length);
                let height: Vec<_> = points
                    .iter()
                    .map(|&p| dot(sub(p, points[i]), normal))
                    .collect();
                let flat = 2e-3 * size;
                if height.iter().any(|&h| h > flat) && height.iter().any(|&h| h < -flat) {
                    continue;
                }
                let mask = (0..n)
                    .filter(|&m| height[m].abs() <= flat)
                    .fold(0, |mask, m| mask | 1 << m);
                if !found.iter().any(|f| f.0 & mask == mask) {
                    found.retain(|f| f.0 & mask != f.0);
                    found.push((mask, normal));
                }
            }
        }
    }
    found
        .into_iter()
        .map(|(mask, normal)| {
            let mut ring: Vec<Vec3> = (0..n)
                .filter(|m| mask >> m & 1 == 1)
                .map(|m| points[m])
                .collect();
            let count = ring.len() as f64;
            let middle = ring
                .iter()
                .fold([0.; 3], |a, &b| add(a, b))
                .map(|v| v / count);
            let u = sub(ring[0], middle);
            let v = cross(normal, u);
            let angle = |p: &Vec3| {
                let d = sub(*p, middle);
                dot(d, v).atan2(dot(d, u))
            };
            ring.sort_by(|a, b| angle(a).total_cmp(&angle(b)));
            ring
        })
        .collect()
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    from_fn(|i| a[(i + 1) % 3] * b[(i + 2) % 3] - a[(i + 2) % 3] * b[(i + 1) % 3])
}

// Visit all periodic images of a fractional difference within the cutoff.
fn images(lattice: Basis, reach: Vec3, d: Vec3, cutoff: f64, mut visit: impl FnMut(f64, Vec3)) {
    let lower: [i32; 3] = from_fn(|i| (-reach[i] - d[i]).ceil() as i32);
    let upper: [i32; 3] = from_fn(|i| (reach[i] - d[i]).floor() as i32);
    for a in lower[0]..=upper[0] {
        for b in lower[1]..=upper[1] {
            for c in lower[2]..=upper[2] {
                let v = cart(lattice, add(d, [a, b, c].map(f64::from)));
                let r = dot(v, v).sqrt();
                if r <= cutoff {
                    visit(r, v);
                }
            }
        }
    }
}

// Compare drawn positions. The offset keeps symmetric coordinates away from
// the rounding boundary.
fn spot(p: Vec3) -> [i64; 3] {
    p.map(|v| (v * 1e3 + 0.3711).round() as i64)
}

pub fn overlays(
    sites: &[Site],
    lattice: Basis,
    displayed: &[(usize, Vec3)],
    primary: &[Vec3],
    settings: &Settings,
) -> Geometry {
    let mut out = Geometry::default();
    if settings.tolerance.is_none() && settings.polyhedra.is_empty() {
        return out;
    }
    let tolerance = settings.tolerance.unwrap_or(0.);
    let matches = |i: usize, symbol: &str| {
        symbol.is_empty() || sites[i].species.iter().any(|(s, _)| s == symbol)
    };
    let radii: Vec<_> = sites
        .iter()
        .map(|s| {
            let (el, _) = s.species.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
            RADII.get(el).copied().unwrap_or(1.5)
        })
        .collect();
    let [a, b] = &settings.bond_pair;
    let bonded = |s: usize, t: usize, d: f64| {
        d <= (radii[s] + radii[t]) * tolerance
            && ((matches(s, a) && matches(t, b)) || (matches(t, a) && matches(s, b)))
    };
    let dual = reciprocal(lattice);
    let span = |cutoff: f64| dual.map(|v| cutoff * dot(v, v).sqrt());
    let inside: HashSet<_> = displayed.iter().map(|&(_, p)| spot(p)).collect();
    let mut outer = HashSet::new();
    let mut joined = HashSet::new();

    for (index, set) in settings.polyhedra.iter().enumerate() {
        let cutoff = set.cutoff.unwrap_or(3.6).clamp(0.5, 8.);
        let reach = span(cutoff);
        let wanted = |i: usize| {
            matches(i, &set.center) && (set.atoms.is_empty() || set.atoms.iter().any(|a| a.0 == i))
        };
        let centers: Vec<_> = (0..sites.len()).filter(|&i| wanted(i)).collect();
        let mut meshes = HashMap::new();
        if centers.len() * sites.len() > 2_000_000 || reach.iter().any(|&r| r > 8.) {
            out.limited = true;
            return out;
        }
        for site in centers {
            let mut shell: Vec<Contact> = vec![];
            for j in (0..sites.len()).filter(|&j| matches(j, &set.ligand)) {
                let d = sub(primary[j], primary[site]);
                images(lattice, reach, d, cutoff, |r, v| {
                    if r > 0.1 {
                        shell.push((r, v, j));
                    }
                });
            }
            shell.sort_by(|a, b| a.0.total_cmp(&b.0));
            let count = shell.len();
            shell.truncate(shell_size(&shell, set));
            let six = octahedron(&mut shell.clone());
            let vertices: Vec<_> = shell.iter().map(|p| p.1).collect();
            let faces = hull(&vertices);
            if faces.is_empty() {
                out.coordination.push((site, count));
                continue;
            }
            out.shapes.push(Shape {
                set: index,
                site,
                vertices: shell.len(),
                kind: name(&vertices, faces.len(), six.is_some()),
                mean: shell.iter().map(|p| p.0).sum::<f64>() / shell.len() as f64,
                variance: six.map(|p| distortion(&p)),
            });
            meshes.insert(site, (shell, faces));
        }
        let mut copy = (usize::MAX, 0);
        for &(site, center) in displayed {
            copy = (site, if copy.0 == site { copy.1 + 1 } else { 0 });
            let Some((shell, faces)) = meshes.get(&site) else {
                continue;
            };
            if !set.atoms.is_empty() && !set.atoms.contains(&copy) {
                continue;
            }
            if out.faces.len() + faces.len() > 20_000 {
                out.limited = true;
                return out;
            }
            out.polyhedra += 1;
            for face in faces {
                out.faces
                    .push(face.iter().map(|&p| add(center, p)).collect());
                out.face_sites.push((site, index));
            }
            if !settings.complete {
                continue;
            }
            for &(r, v, j) in shell {
                let end = add(center, v);
                if inside.contains(&spot(end)) {
                    continue;
                }
                if outer.insert(spot(end)) {
                    out.outer.push((j, end));
                }
                if bonded(site, j, r) && joined.insert((spot(center), spot(end))) {
                    out.bonds.push([center, end]);
                    out.bond_sites.push([site, j]);
                }
            }
        }
    }
    if settings.tolerance.is_none() {
        return out;
    }

    let side = (2. * tolerance * radii.iter().copied().fold(0., f64::max)).max(0.5);
    let mut grid: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
    let mut contacts = vec![];
    let mut nearest = vec![f64::INFINITY; sites.len()];
    let mut record = |s: usize, t: usize, p: Vec3, q: Vec3, d: f64, extra: bool| {
        if bonded(s, t, d) {
            nearest[s] = nearest[s].min(d);
            nearest[t] = nearest[t].min(d);
            contacts.push((s, t, p, q, d, extra));
        }
        contacts.len() <= 10_000
    };
    let mut checked = 0;
    for (i, &(s, p)) in displayed.iter().enumerate() {
        let [x, y, z] = bin(p, side);
        for n in 0..27 {
            let shift = [n / 9 - 1, n / 3 % 3 - 1, n % 3 - 1];
            let near = [
                x.saturating_add(shift[0]),
                y.saturating_add(shift[1]),
                z.saturating_add(shift[2]),
            ];
            for &j in grid.get(&near).into_iter().flatten() {
                let (t, q) = displayed[j];
                let d = sub(p, q);
                let r = dot(d, d).sqrt();
                checked += 1;
                if checked > 3_000_000 || (r > 0.1 && !record(s, t, p, q, r, false)) {
                    out.limited = true;
                    return out;
                }
            }
        }
        grid.entry([x, y, z]).or_default().push(i);
    }
    if settings.extend {
        let reach = span(side);
        if sites.len() > 1500 || reach.iter().any(|&r| r > 8.) {
            out.limited = true;
            return out;
        }
        let mut previous = usize::MAX;
        for &(s, p) in displayed {
            // Start from the first copy of each site only.
            if std::mem::replace(&mut previous, s) == s {
                continue;
            }
            for (t, &f) in primary.iter().enumerate() {
                let mut complete = true;
                images(lattice, reach, sub(f, primary[s]), side, |r, v| {
                    let q = add(p, v);
                    if r > 0.1 && !inside.contains(&spot(q)) {
                        complete &= record(s, t, p, q, r, true);
                    }
                });
                if !complete {
                    out.limited = true;
                    return out;
                }
            }
        }
    }
    for (s, t, p, q, d, extra) in contacts {
        let close = d <= nearest[s].max(nearest[t]) * tolerance.max(1.);
        if !(settings.all_contacts || close) || (extra && !joined.insert((spot(p), spot(q)))) {
            continue;
        }
        out.bonds.push([p, q]);
        out.bond_sites.push([s, t]);
        if extra && outer.insert(spot(q)) {
            out.outer.push((t, q));
        }
    }
    out
}
