// Powder sticks using the same tables, Lorentz factors and tolerances as
// pymatgen 2026.5.4 (MIT, see web/pymatgen-LICENSE.txt).
use crate::{crystal::*, Result};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::sync::LazyLock;

// Degrees 2θ, and the fraction of each pattern's own maximum.
const MERGE: f64 = 1e-5;
const VISIBLE: f64 = 1e-5;

static XRAY: LazyLock<HashMap<String, Vec<[f64; 2]>>> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../data/atomic_scattering_params.json")).unwrap()
});
static LENGTHS: LazyLock<HashMap<String, f64>> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../data/neutron_scattering_length.json")).unwrap()
});

struct Atom {
    f: Vec3,
    weight: f64,
    z: f64,
    terms: &'static [[f64; 2]],
}

fn scatterers(site: &Site, neutron: bool, sign: f64, atoms: &mut Vec<Atom>) -> Result<()> {
    for (el, occ) in &site.species {
        let missing = || format!("No scattering data for {el}");
        let (z, terms) = if neutron {
            (*LENGTHS.get(el).ok_or_else(missing)?, &[][..])
        } else {
            (
                number(el).ok_or_else(missing)? as f64,
                XRAY.get(el).ok_or_else(missing)?.as_slice(),
            )
        };
        atoms.push(Atom {
            f: site.f,
            weight: occ * sign,
            z,
            terms,
        });
    }
    Ok(())
}

// Conventional representative: fewest negative indices, then the largest.
fn family(hkl: [i32; 3], symmetry: &[[[i32; 3]; 3]]) -> [i32; 3] {
    symmetry
        .iter()
        .map(|m| m.map(|row| (0..3).map(|i| row[i] * hkl[i]).sum::<i32>()))
        .max_by_key(|v| (v.iter().filter(|&&x| x >= 0).count(), *v))
        .unwrap_or(hkl)
}

pub fn elements() -> Vec<&'static str> {
    let mut all: Vec<_> = XRAY.keys().map(String::as_str).collect();
    all.retain(|el| number(el).is_some());
    all.sort_by_key(|el| number(el));
    all
}

struct Reflection {
    hkl: Vec3,
    index: [i32; 3],
    family: [i32; 3],
    angle: f64,
    s2: f64,
    correction: f64,
    amplitude: [f64; 2],
}

impl Reflection {
    fn sum(&self, atoms: &[Atom]) -> [f64; 2] {
        let [mut re, mut im] = self.amplitude;
        for a in atoms {
            let form = a.z
                - 41.78214
                    * self.s2
                    * a.terms
                        .iter()
                        .map(|[a, b]| a * (-b * self.s2).exp())
                        .sum::<f64>();
            let (sin, cos) = (std::f64::consts::TAU * dot(a.f, self.hkl)).sin_cos();
            re += a.weight * form * cos;
            im += a.weight * form * sin;
        }
        [re, im]
    }
}

#[derive(Default)]
pub struct Preview {
    reference: Option<Crystal>,
    beam: (f64, bool, f64, f64),
    reflections: Vec<Reflection>,
}

struct Peak {
    angle: f64,
    intensity: f64,
    members: Range<usize>,
}

// Visible peaks, and the contribution of every enumerated reflection.
struct Pattern {
    peaks: Vec<Peak>,
    each: Vec<f64>,
    floor: f64,
}

impl Preview {
    // At fixed lattice and wavelength, only the changed sites' complex
    // amplitudes need recomputing. Always use an immutable reference to
    // prevent rounding errors accumulating over thousands of drag frames.
    fn evaluate(&mut self, c: &Crystal, beam: (f64, bool, f64, f64)) -> Result<Pattern> {
        let (wavelength, neutron, lo, hi) = beam;
        let mut delta = vec![];
        let reference = self.reference.as_ref().filter(|old| {
            self.beam == beam && old.cell == c.cell && old.sites.len() == c.sites.len()
        });
        if let Some(old) = reference {
            for (prev, next) in old.sites.iter().zip(&c.sites) {
                if prev != next {
                    scatterers(prev, neutron, -1., &mut delta)?;
                    scatterers(next, neutron, 1., &mut delta)?;
                }
            }
        }
        if reference.is_none() || delta.len() > c.sites.len().max(2) {
            self.reflections = enumerate(c, wavelength, neutron, lo, hi)?;
            self.reference = Some(c.clone());
            self.beam = beam;
            delta.clear();
        }
        // A window containing only extinctions has no usable maximum.
        // Do not normalize floating-point residuals from phase cancellation.
        let floor = (c.sites.len() as f64 * 1e-12).powi(2);
        let mut peaks: Vec<Peak> = vec![];
        let mut each = Vec::with_capacity(self.reflections.len());
        for (i, r) in self.reflections.iter().enumerate() {
            let [re, im] = r.sum(&delta);
            let power = re * re + im * im;
            let intensity = if power <= floor {
                0.
            } else {
                power * r.correction
            };
            each.push(intensity);
            if let Some(last) = peaks.last_mut().filter(|p| r.angle - p.angle < MERGE) {
                last.intensity += intensity;
                last.members.end = i + 1;
            } else {
                peaks.push(Peak {
                    angle: r.angle,
                    intensity,
                    members: i..i + 1,
                });
            }
        }
        let floor = peaks.iter().map(|p| p.intensity).fold(0., f64::max) * VISIBLE;
        // An empty preview is valid. An edit can activate the first peak
        // in this range or suppress the last one.
        peaks.retain(|p| p.intensity > floor);
        Ok(Pattern { peaks, each, floor })
    }

    pub fn intensities(
        &mut self,
        c: &Crystal,
        wavelength: f64,
        neutron: bool,
        lo: f64,
        hi: f64,
    ) -> Result<Vec<[f64; 2]>> {
        let pattern = self.evaluate(c, (wavelength, neutron, lo, hi))?;
        Ok(pattern
            .peaks
            .iter()
            .map(|p| [p.angle, p.intensity])
            .collect())
    }

    fn label(&self, pattern: &Pattern, members: impl Iterator<Item = usize>) -> String {
        let mut families: Vec<([i32; 3], f64)> = vec![];
        for i in members {
            let family = self.reflections[i].family;
            match families.iter_mut().find(|f| f.0 == family) {
                Some(f) => f.1 += pattern.each[i],
                None => families.push((family, pattern.each[i])),
            }
        }
        families.sort_by(|a, b| b.1.total_cmp(&a.1));
        let least = families.iter().map(|f| f.1).sum::<f64>() * 0.01;
        let names: Vec<_> = families
            .iter()
            .enumerate()
            .filter(|(i, f)| *i == 0 || f.1 > least)
            .map(|(_, (hkl, _))| {
                let separator = if hkl.iter().all(|v| (0..10).contains(v)) {
                    ""
                } else {
                    " "
                };
                format!("({})", hkl.map(|v| v.to_string()).join(separator))
            })
            .collect();
        match names.len() {
            0..=3 => names.join(" "),
            n => format!("{} +{}", names[..3].join(" "), n - 3),
        }
    }

    fn sticks(&self, pattern: &Pattern) -> Vec<Stick> {
        pattern
            .peaks
            .iter()
            .map(|p| {
                let label = self.label(pattern, p.members.clone());
                Stick(p.angle, p.intensity, label)
            })
            .collect()
    }
}

#[derive(Clone, Serialize)]
pub struct Stick(pub f64, pub f64, pub String);

#[derive(Debug, Serialize)]
pub struct Row {
    pub hkl: String,
    // Angle and unscaled intensity. No angle means no visible peak.
    pub original: (Option<f64>, f64),
    pub edited: (Option<f64>, f64),
    // The missing partner lies outside the angular range, not extinct.
    pub outside: bool,
}

#[derive(Serialize)]
pub struct Comparison {
    pub reference: Vec<Stick>,
    pub edited: Vec<Stick>,
    pub rows: Vec<Row>,
    pub same_cell: bool,
    pub tracked: bool,
}

#[derive(Default)]
pub struct Comparator {
    original: Option<(Crystal, Preview, Pattern, Vec<Stick>)>,
    edited: Preview,
}

impl Comparator {
    // With an unchanged cell, positions identify the peaks. Once the lattice
    // changes, follow each hkl instead so that a shift is not reported as
    // one lost and one new peak.
    pub fn compare(
        &mut self,
        original: Option<Crystal>,
        model: &Crystal,
        beam: (f64, bool, f64, f64),
        track: bool,
    ) -> Result<Comparison> {
        if let Some(crystal) = original {
            self.original = None;
            crystal.validate()?;
            let mut preview = Preview::default();
            let pattern = preview.evaluate(&crystal, beam)?;
            let sticks = preview.sticks(&pattern);
            self.original = Some((crystal, preview, pattern, sticks));
        }
        let (crystal, before, old, reference) = self
            .original
            .as_ref()
            .ok_or("Load the original pattern first")?;
        if before.beam != beam {
            return Err("Recalculate the original pattern for these settings".into());
        }
        model.validate()?;
        let new = self.edited.evaluate(model, beam)?;
        let edited = self.edited.sticks(&new);
        let same_cell = (0..6).all(|i| (crystal.cell[i] - model.cell[i]).abs() < 1e-9);
        let tracked = track && !same_cell;
        let rows = if tracked {
            by_index((before, old), (&self.edited, &new))
        } else {
            by_position(reference, &edited)
        };
        Ok(Comparison {
            reference: reference.clone(),
            edited,
            rows,
            same_cell,
            tracked,
        })
    }
}

fn by_position(a: &[Stick], b: &[Stick]) -> Vec<Row> {
    let (mut i, mut j) = (0, 0);
    let mut rows = vec![];
    while i < a.len() || j < b.len() {
        let angle = |s: &[Stick], k: usize| s.get(k).map_or(f64::INFINITY, |p| p.0);
        let t = angle(a, i).min(angle(b, j));
        let take = |s: &[Stick], k: &mut usize| {
            let p = s.get(*k).filter(|p| p.0 - t < MERGE)?.clone();
            *k += 1;
            Some(p)
        };
        let (p, q) = (take(a, &mut i), take(b, &mut j));
        let side = |s: &Option<Stick>| (s.as_ref().map(|p| p.0), s.as_ref().map_or(0., |p| p.1));
        rows.push(Row {
            original: side(&p),
            edited: side(&q),
            hkl: q.or(p).map_or(String::new(), |p| p.2),
            outside: false,
        });
    }
    rows
}

// Partition the reflections by the pair of peaks they belong to. If a peak
// splits, each component is compared with its own share of the original.
fn by_index(old: (&Preview, &Pattern), new: (&Preview, &Pattern)) -> Vec<Row> {
    const HIDDEN: usize = usize::MAX - 1;
    const OUTSIDE: usize = usize::MAX;
    let owners = |(preview, pattern): (&Preview, &Pattern)| {
        let mut owner = vec![HIDDEN; preview.reflections.len()];
        for (i, p) in pattern.peaks.iter().enumerate() {
            owner[p.members.clone()].fill(i);
        }
        owner
    };
    let (from, to) = (owners(old), owners(new));
    let mut remaining: HashMap<[i32; 3], usize> = old
        .0
        .reflections
        .iter()
        .enumerate()
        .map(|(i, r)| (r.index, i))
        .collect();
    let mut groups: BTreeMap<(usize, usize), [Vec<usize>; 2]> = BTreeMap::new();
    for (j, r) in new.0.reflections.iter().enumerate() {
        let i = remaining.remove(&r.index);
        let group = groups
            .entry((i.map_or(OUTSIDE, |i| from[i]), to[j]))
            .or_default();
        group[0].extend(i);
        group[1].push(j);
    }
    for &i in remaining.values() {
        groups.entry((from[i], OUTSIDE)).or_default()[0].push(i);
    }
    let mut rows = vec![];
    for ((p, q), [before, after]) in groups {
        let side = |pattern: &Pattern, peak: usize, members: &[usize]| {
            let sum = members.iter().map(|&i| pattern.each[i]).sum::<f64>();
            let visible = pattern.peaks.get(peak).filter(|_| sum > pattern.floor);
            (visible.map(|p| p.angle), sum)
        };
        let original = side(old.1, p, &before);
        let edited = side(new.1, q, &after);
        if original.0.is_none() && edited.0.is_none() {
            continue;
        }
        rows.push(Row {
            hkl: if edited.0.is_some() {
                new.0.label(new.1, after.into_iter())
            } else {
                old.0.label(old.1, before.into_iter())
            },
            original,
            edited,
            outside: p == OUTSIDE || q == OUTSIDE,
        });
    }
    let angle = |r: &Row| r.edited.0.or(r.original.0).unwrap_or(0.);
    rows.sort_by(|a, b| angle(a).total_cmp(&angle(b)));
    rows
}

fn enumerate(
    c: &Crystal,
    wavelength: f64,
    neutron: bool,
    lo: f64,
    hi: f64,
) -> Result<Vec<Reflection>> {
    if !(0.0 < wavelength && lo >= 0. && hi > lo && hi < 180.) {
        return Err("Use a positive wavelength and 0 ≤ min < max < 180°".into());
    }
    let dual = reciprocal(basis(c.cell)?);
    let radius = 2. * (hi / 2.).to_radians().sin() / wavelength;
    let [h, k, l] = [0, 1, 2].map(|i| (radius * c.cell[i] + 1e-8).floor() as i32);
    let count = [h, k, l]
        .iter()
        .map(|&n| 2. * n as f64 + 1.)
        .product::<f64>();
    let mut atoms = vec![];
    for s in &c.sites {
        scatterers(s, neutron, 1., &mut atoms)?;
    }
    if count > 1e6 || count * 0.5 * atoms.len() as f64 > 8e6 {
        return Err("Reduce the angular range or use the full app for this cell".into());
    }
    let symmetry = lattice_symmetry(basis(c.cell)?);
    let mut reflections = vec![];
    for a in 0..=h {
        for b in -k..=k {
            for d in -l..=l {
                // Real scattering factors give equal intensities for ±hkl.
                if (a, b, d) <= (0, 0, 0) {
                    continue;
                }
                let hkl = [a as f64, b as f64, d as f64];
                let g = cart(dual, hkl);
                let s2 = dot(g, g) / 4.;
                let theta = (wavelength * s2.sqrt()).asin();
                let angle = 2. * theta.to_degrees();
                if !angle.is_finite() || angle < lo || angle > hi {
                    continue;
                }
                let pol = if neutron {
                    1.
                } else {
                    1. + (2. * theta).cos().powi(2)
                };
                let correction = 2. * pol / (theta.sin().powi(2) * theta.cos());
                let mut r = Reflection {
                    hkl,
                    index: [a, b, d],
                    family: family([a, b, d], &symmetry),
                    angle,
                    s2,
                    correction,
                    amplitude: [0.; 2],
                };
                r.amplitude = r.sum(&atoms);
                reflections.push(r);
            }
        }
    }
    reflections.sort_unstable_by(|a, b| a.angle.total_cmp(&b.angle));
    Ok(reflections)
}

pub fn pattern(
    c: &Crystal,
    wavelength: f64,
    neutron: bool,
    lo: f64,
    hi: f64,
) -> Result<Vec<[f64; 2]>> {
    let mut peaks = Preview::default().intensities(c, wavelength, neutron, lo, hi)?;
    if peaks.is_empty() {
        return Err("No peaks in this range".into());
    }
    let max = peaks.iter().map(|p| p[1]).fold(0., f64::max);
    for p in &mut peaks {
        p[1] *= 100. / max;
    }
    Ok(peaks)
}
