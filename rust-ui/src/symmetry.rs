// Space-group search with moyo, and edits that keep the operations found.
use crate::{crystal::*, Result};
use moyo::base::{Cell as MoyoCell, Lattice};
use moyo::MoyoDataset;
use serde::{Deserialize, Serialize};
use std::array::from_fn;

type Rotation = [[i32; 3]; 3];

// Fractional coordinates of the working cell, x' = Wx + w.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Group {
    pub tolerance: f64,
    pub operations: Vec<(Rotation, Vec3)>,
}

#[derive(Debug, Serialize)]
pub struct Orbit {
    pub species: String,
    // Multiplicity in the conventional cell with the Wyckoff letter.
    pub wyckoff: String,
    pub site_symmetry: String,
    pub sites: Vec<usize>,
}

#[derive(Debug, Serialize)]
pub struct Symmetry {
    pub number: i32,
    pub symbol: String,
    pub system: &'static str,
    pub orbits: Vec<Orbit>,
    pub group: Group,
    // The input snapped to the exact symmetry, in the same cell setting.
    pub ideal: Crystal,
    pub largest_shift: f64,
    pub cell_change: f64,
}

fn system(number: i32) -> &'static str {
    match number {
        ..=2 => "triclinic",
        3..=15 => "monoclinic",
        16..=74 => "orthorhombic",
        75..=142 => "tetragonal",
        143..=167 => "trigonal",
        168..=194 => "hexagonal",
        _ => "cubic",
    }
}

fn apply((w, t): &(Rotation, Vec3), f: Vec3) -> Vec3 {
    from_fn(|i| t[i] + (0..3).map(|j| w[i][j] as f64 * f[j]).sum::<f64>())
}
fn minus(a: Vec3, b: Vec3) -> Vec3 {
    from_fn(|i| a[i] - b[i])
}
fn length(m: Basis, f: Vec3) -> f64 {
    let v = cart(m, f);
    dot(v, v).sqrt()
}

pub fn find(c: &Crystal, tolerance: f64) -> Result<Symmetry> {
    c.validate()?;
    if !(1e-6..=0.5).contains(&tolerance) {
        return Err("Use a tolerance between 0.000001 and 0.5 Å".into());
    }
    let rows = basis(c.cell)?;
    // Sites are equivalent only with the same elements and occupancies.
    let mut kinds: Vec<Vec<(String, i64)>> = vec![];
    let numbers: Vec<i32> = c
        .sites
        .iter()
        .map(|s| {
            let mut kind: Vec<_> = s
                .species
                .iter()
                .map(|(el, o)| (el.clone(), (o * 1e4).round() as i64))
                .collect();
            kind.sort();
            let known = kinds.iter().position(|k| *k == kind);
            known.unwrap_or_else(|| {
                kinds.push(kind);
                kinds.len() - 1
            }) as i32
        })
        .collect();
    let positions = c.sites.iter().map(|s| s.f.into()).collect();
    let cell = MoyoCell::new(Lattice::from_basis(rows), positions, numbers);
    let data = MoyoDataset::with_default(&cell, tolerance)
        .map_err(|e| format!("Symmetry search failed ({e:?}). Try another tolerance."))?;
    let group = Group {
        tolerance: data.symprec.max(tolerance),
        operations: data
            .operations
            .iter()
            .map(|o| (o.rotation_as_array(), o.translation_as_array()))
            .collect(),
    };

    // Map the refined conventional cell back to the setting of the input.
    let linear = data.std_linear_as_array();
    let origin = data.std_origin_shift_as_array();
    let inverse = reciprocal(linear);
    // reciprocal() returns the rows of the inverse transpose.
    let to_std = |f: Vec3| -> Vec3 {
        let d = minus(f, origin);
        from_fn(|i| (0..3).map(|j| inverse[j][i] * d[j]).sum())
    };
    let from_std = |f: Vec3| -> Vec3 {
        from_fn(|i| origin[i] + (0..3).map(|j| linear[i][j] * f[j]).sum::<f64>())
    };
    let std_rows = data.std_cell.lattice.basis_as_array();
    let mut ideal = c.clone();
    for (site, number) in ideal.sites.iter_mut().zip(&cell.numbers) {
        let raw = to_std(site.f);
        let (distance, target) = data
            .std_cell
            .positions_as_arrays()
            .into_iter()
            .zip(&data.std_cell.numbers)
            .filter(|(_, n)| *n == number)
            .map(|(p, _)| {
                let d = minus(raw, p);
                let near: Vec3 = from_fn(|i| p[i] + d[i].round());
                (length(std_rows, minus(raw, near)), near)
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .ok_or("Could not map the refined positions")?;
        if distance > 5. * group.tolerance.max(1e-3) {
            return Err("Could not map the refined positions".into());
        }
        site.f = from_std(target);
    }
    // The origin is free. Refinement spreads a displacement over all sites,
    // so choose the origin that leaves the most sites where they were.
    let moves: Vec<_> = ideal
        .sites
        .iter()
        .zip(&c.sites)
        .map(|(new, old)| minus(new.f, old.f))
        .collect();
    let unmoved = |t: Vec3| {
        let still = |m: &&Vec3| length(rows, minus(**m, t)) < 1e-6;
        moves.iter().filter(still).count()
    };
    let origin = moves
        .iter()
        .take(200)
        .map(|&t| (unmoved(t), t))
        .fold((unmoved([0.; 3]).max(1), [0.; 3]), |a, b| {
            if b.0 > a.0 {
                b
            } else {
                a
            }
        })
        .1;
    let mut largest_shift = 0_f64;
    for (site, old) in ideal.sites.iter_mut().zip(&c.sites) {
        site.f = minus(site.f, origin).map(clean);
        largest_shift = largest_shift.max(length(rows, minus(site.f, old.f)));
    }
    ideal.cell = average_cell(c.cell, &group)?;
    let cell_change = (0..6)
        .map(|i| (ideal.cell[i] - c.cell[i]).abs())
        .fold(0., f64::max);

    let conventional = data.std_cell.num_atoms() as f64 / c.sites.len() as f64;
    let mut orbits: Vec<(usize, Orbit)> = vec![];
    for (i, &key) in data.orbits.iter().enumerate() {
        match orbits.iter_mut().find(|o| o.0 == key) {
            Some((_, o)) => o.sites.push(i),
            None => {
                let names: Vec<_> = c.sites[i].species.iter().map(|s| s.0.as_str()).collect();
                let orbit = Orbit {
                    species: names.join("/"),
                    wyckoff: data.wyckoffs[i].to_string(),
                    site_symmetry: data.site_symmetry_symbols[i].clone(),
                    sites: vec![i],
                };
                orbits.push((key, orbit));
            }
        }
    }
    let orbits = orbits
        .into_iter()
        .map(|(_, mut o)| {
            let n = (o.sites.len() as f64 * conventional).round();
            o.wyckoff = format!("{n}{}", o.wyckoff);
            o
        })
        .collect();
    Ok(Symmetry {
        number: data.number,
        symbol: data.hm_symbol,
        system: system(data.number),
        orbits,
        group,
        ideal,
        largest_shift,
        cell_change,
    })
}

// Remove the last-digit noise of the basis changes, such as 0.49999999999.
fn clean(v: f64) -> f64 {
    let r = (v * 1e10).round() / 1e10;
    let twelfths = (r * 24.).round() / 24.;
    if (r - twelfths).abs() < 2e-10 {
        twelfths
    } else {
        r
    }
}

// Average the metric tensor over the rotations.
fn average_cell(cell: Cell, group: &Group) -> Result<Cell> {
    let rows = basis(cell)?;
    let metric: Basis = from_fn(|i| from_fn(|j| dot(rows[i], rows[j])));
    let mut sum = [[0.; 3]; 3];
    for (w, _) in &group.operations {
        for (i, row) in sum.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                for (k, wk) in w.iter().enumerate() {
                    for (l, wl) in w.iter().enumerate() {
                        *value += (wk[i] * wl[j]) as f64 * metric[k][l];
                    }
                }
            }
        }
    }
    let n = group.operations.len().max(1) as f64;
    let side: Vec3 = from_fn(|i| (sum[i][i] / n).sqrt());
    let angle = |i: usize, j: usize| {
        (sum[i][j] / n / (side[i] * side[j]))
            .clamp(-1., 1.)
            .acos()
            .to_degrees()
    };
    let ideal = [
        side[0],
        side[1],
        side[2],
        angle(1, 2),
        angle(0, 2),
        angle(0, 1),
    ];
    // Keep the digits the user entered when nothing really changed.
    Ok(from_fn(|i| {
        if (ideal[i] - cell[i]).abs() < 1e-9 {
            cell[i]
        } else {
            (ideal[i] * 1e9).round() / 1e9
        }
    }))
}

impl Group {
    // Drop operations that a changed lattice no longer allows.
    pub fn restrict(&mut self, cell: Cell) -> Result<()> {
        let rows = basis(cell)?;
        self.operations.retain(|(w, _)| {
            let image: Basis = from_fn(|i| cart(rows, from_fn(|k| w[k][i] as f64)));
            (0..3).all(|i| {
                (0..3).all(|j| {
                    let size = length(rows, unit(i)) * length(rows, unit(j));
                    (dot(image[i], image[j]) - dot(rows[i], rows[j])).abs() < 1e-3 * size
                })
            })
        });
        Ok(())
    }

    // Sites equivalent to one site, each with an operation that maps onto it
    // and the lattice translation between the two. Also the operations that
    // leave the site in place.
    #[allow(clippy::type_complexity)]
    fn orbit(
        &self,
        c: &Crystal,
        i: usize,
    ) -> Result<(Vec<(usize, usize, Vec3)>, Vec<(usize, Vec3)>)> {
        let rows = basis(c.cell)?;
        let near = 2. * self.tolerance + 1e-4;
        let (mut others, mut fixed) = (vec![], vec![]);
        for (k, op) in self.operations.iter().enumerate() {
            let image = apply(op, c.sites[i].f);
            let found = c.sites.iter().enumerate().find_map(|(j, s)| {
                let d = minus(image, s.f);
                let shift = d.map(f64::round);
                (s.species == c.sites[i].species && length(rows, minus(d, shift)) < near)
                    .then_some((j, shift))
            });
            match found {
                Some((j, shift)) if j == i => fixed.push((k, shift)),
                Some((j, shift)) if others.iter().all(|o: &(usize, usize, Vec3)| o.0 != j) => {
                    others.push((j, k, shift))
                }
                _ => (),
            }
        }
        Ok((others, fixed))
    }

    // Replace a site together with its equivalents. A site on a rotation
    // axis or mirror stays on it.
    pub fn edit(&self, c: &Crystal, i: usize, site: &Site) -> Result<Crystal> {
        let (others, fixed) = self.orbit(c, i)?;
        let f = self.average(site.f, &fixed);
        let mut out = c.clone();
        out.sites[i] = Site { f, ..site.clone() };
        for (j, k, shift) in others {
            out.sites[j] = Site {
                f: minus(apply(&self.operations[k], f), shift),
                ..site.clone()
            };
        }
        Ok(out)
    }

    fn average(&self, f: Vec3, fixed: &[(usize, Vec3)]) -> Vec3 {
        if fixed.is_empty() {
            return f;
        }
        let mut sum = [0.; 3];
        for (k, shift) in fixed {
            let p = minus(apply(&self.operations[*k], f), *shift);
            sum = from_fn(|i| sum[i] + p[i]);
        }
        sum.map(|v| clean(v / fixed.len() as f64))
    }

    pub fn remove(&self, c: &Crystal, i: usize) -> Result<Crystal> {
        let (others, _) = self.orbit(c, i)?;
        let mut index = 0;
        let mut out = c.clone();
        out.sites.retain(|_| {
            let keep = index != i && others.iter().all(|o| o.0 != index);
            index += 1;
            keep
        });
        Ok(out)
    }

    // Add a site and all its equivalents. Positions almost on a symmetry
    // element snap onto it instead of giving a cluster of close atoms.
    pub fn add(&self, c: &Crystal, site: &Site) -> Result<Crystal> {
        const SNAP: f64 = 0.35;
        let rows = basis(c.cell)?;
        let fixed: Vec<_> = self
            .operations
            .iter()
            .enumerate()
            .filter_map(|(k, op)| {
                let d = minus(apply(op, site.f), site.f);
                let shift = d.map(f64::round);
                (length(rows, minus(d, shift)) < SNAP).then_some((k, shift))
            })
            .collect();
        let f = self.average(site.f, &fixed);
        let mut out = c.clone();
        let first = out.sites.len();
        out.sites.push(Site { f, ..site.clone() });
        for op in &self.operations {
            let image = apply(op, f);
            let repeated = out.sites[first..].iter().any(|s| {
                let d = minus(image, s.f);
                length(rows, minus(d, d.map(f64::round))) < 0.05
            });
            if !repeated {
                out.sites.push(Site {
                    f: image.map(|v| clean(v - v.floor())),
                    ..site.clone()
                });
            }
        }
        Ok(out)
    }
}

fn unit(i: usize) -> Vec3 {
    from_fn(|j| (i == j) as u8 as f64)
}
