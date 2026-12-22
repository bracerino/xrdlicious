use crate::geometry::{neighbours, overlays, Geometry, Neighbour};
use crate::{crystal::*, symmetry::Group, Result};
use serde::Serialize;
use std::array::from_fn;

#[derive(Default)]
pub struct Editor {
    pub model: Option<Crystal>,
    undo: Vec<Crystal>,
    redo: Vec<Crystal>,
    pub selected: Option<usize>,
    // Screen right, screen down and towards the viewer.
    pub camera: Basis,
    pub group: Option<Group>,
    scale: f64,
    fit_radius: f64,
    pub settings: crate::geometry::Settings,
}

#[derive(Serialize)]
pub struct Scene {
    pub corners: [Vec3; 8],
    pub geometry: Geometry,
    pub scale: f64,
    // Fractional positions of all sites while dragging.
    drag_position: Option<Vec<Vec3>>,
    // Back to front. Periodic copies share the same site id.
    // The last value counts the copies of a site.
    points: Vec<(usize, Vec3, usize)>,
    selected: Option<usize>,
    undo: bool,
    redo: bool,
}

fn cell_corners(m: Basis) -> [Vec3; 8] {
    from_fn(|i| cart(m, from_fn(|j| ((i >> j) & 1) as f64 - 0.5)))
}

impl Editor {
    pub fn load(&mut self, c: Crystal) -> Result<()> {
        c.validate()?;
        let cell = c.cell;
        *self = Self {
            model: Some(c),
            ..Self::default()
        };
        self.rotate(-0.52, 0.34);
        self.fit(cell)
    }
    // Fit only on load or a deliberate reset. Re-fitting each frame would
    // cancel uniform lattice expansion in the orthographic projection.
    pub fn fit(&mut self, cell: Cell) -> Result<()> {
        self.fit_radius = cell_corners(basis(cell)?)
            .iter()
            .map(|&v| dot(v, v))
            .fold(0., f64::max)
            .sqrt();
        Ok(())
    }
    pub fn crystal(&self) -> Result<&Crystal> {
        self.model
            .as_ref()
            .ok_or_else(|| "Load a structure first".into())
    }
    pub fn change(&mut self, model: Crystal) -> Result<()> {
        model.validate()?;
        if self.crystal()? != &model {
            if self.undo.len() >= 40 {
                self.undo.remove(0);
            }
            self.undo.push(self.model.replace(model).unwrap());
            self.redo.clear();
            let cell = self.crystal()?.cell;
            if let Some(group) = &mut self.group {
                group.restrict(cell)?;
            }
        }
        Ok(())
    }
    pub fn history(&mut self, redo: bool) {
        let (from, to) = if redo {
            (&mut self.redo, &mut self.undo)
        } else {
            (&mut self.undo, &mut self.redo)
        };
        if let Some(model) = from.pop() {
            to.push(self.model.replace(model).unwrap());
            self.selected = None;
            self.group = None;
        }
    }
    pub fn rotate(&mut self, yaw: f64, pitch: f64) {
        let (s, c) = yaw.sin_cos();
        let (u, v) = pitch.sin_cos();
        self.camera = [[c, 0., s], [s * u, -v, -c * u], [-s * v, -u, c * v]];
    }
    // The normal of (hkl), or a lattice vector, points at the viewer and
    // [uvw] points up. A positive roll turns the crystal
    // clockwise, like the classic viewer.
    pub fn orient(&self, toward: Vec3, direct: bool, up: Vec3, roll: f64) -> Result<(Basis, f64)> {
        let rows = basis(self.crystal()?.cell)?;
        let length = |v: Vec3| dot(v, v).sqrt();
        if length(toward) == 0. || length(up) == 0. {
            return Err("Use at least one index other than zero".into());
        }
        let normal = cart(if direct { rows } else { reciprocal(rows) }, toward);
        let n = normal.map(|v| v / length(normal));
        let project = |v: Vec3| -> Vec3 { from_fn(|i| v[i] - dot(v, n) * n[i]) };
        let mut raised = project(cart(rows, up));
        if length(raised) < 1e-8 * length(cart(rows, up)) {
            raised = [[0., 1., 0.], [1., 0., 0.]]
                .map(project)
                .into_iter()
                .find(|&v| length(v) > 1e-6)
                .ok_or("Choose another upward direction")?;
        }
        let y = raised.map(|v| v / length(raised));
        let side = |a: Vec3, b: Vec3| -> Vec3 {
            from_fn(|i| a[(i + 1) % 3] * b[(i + 2) % 3] - a[(i + 2) % 3] * b[(i + 1) % 3])
        };
        let (s, c) = roll.to_radians().sin_cos();
        let turned = side(n, y);
        let y: Vec3 = from_fn(|i| c * y[i] + s * turned[i]);
        Ok(([side(y, n), y.map(|v| -v), n], 1. / length(normal)))
    }
    // The working structure with the selected site replaced. With a symmetry
    // group, equivalent sites follow.
    pub fn replaced(&self, site: Site, together: bool) -> Result<Crystal> {
        let c = self.crystal()?;
        let i = self.selected.ok_or("Select a site")?;
        if together {
            return self.known()?.edit(c, i, &site);
        }
        let mut out = c.clone();
        out.sites[i] = site;
        Ok(out)
    }
    pub fn site(&self, f: Vec3) -> Result<Site> {
        let old = self
            .selected
            .and_then(|i| self.model.as_ref()?.sites.get(i))
            .ok_or("Select a site")?;
        Ok(Site { f, ..old.clone() })
    }
    pub fn known(&self) -> Result<&Group> {
        self.group
            .as_ref()
            .ok_or_else(|| "The symmetry is still being determined. Try again.".into())
    }
    pub fn added(&self, site: Site, together: bool) -> Result<Crystal> {
        if together {
            return self.known()?.add(self.crystal()?, &site);
        }
        let mut out = self.crystal()?.clone();
        out.sites.push(site);
        Ok(out)
    }
    // Surroundings of the selected site, or of a site still being placed.
    pub fn surroundings(
        &self,
        moved: Option<Vec3>,
        probe: Option<Site>,
        draft: Option<Cell>,
    ) -> Result<Vec<Neighbour>> {
        let c = self.crystal()?;
        let lattice = basis(draft.unwrap_or(c.cell))?;
        let own = self.selected.filter(|_| probe.is_none());
        let site = probe.or_else(|| own.and_then(|i| c.sites.get(i).cloned()));
        Ok(site.map_or(vec![], |s| {
            neighbours(&c.sites, lattice, moved.unwrap_or(s.f), &s.species, own)
        }))
    }
    // Orthographic dragging fixes camera depth. Invert first the rotation,
    // then the (generally non-orthogonal) crystallographic basis.
    pub fn dragged(&self, dx: f64, dy: f64, wrap: bool) -> Result<Vec3> {
        let c = self.crystal()?;
        let site = self
            .selected
            .and_then(|i| c.sites.get(i))
            .ok_or("Select a site")?;
        self.displace(site.f, dx, dy, wrap)
    }
    // A site being placed has no committed index yet.
    pub fn displace(&self, f: Vec3, dx: f64, dy: f64, wrap: bool) -> Result<Vec3> {
        if self.scale <= 0. {
            return Err("View is not ready".into());
        }
        let delta = cart(self.camera, [dx / self.scale, dy / self.scale, 0.]);
        let dual = reciprocal(basis(self.crystal()?.cell)?);
        Ok(from_fn(|i| {
            let x = f[i] + dot(delta, dual[i]);
            if wrap {
                x.rem_euclid(1.)
            } else {
                x
            }
        }))
    }
    pub fn scene(
        &mut self,
        width: f64,
        height: f64,
        zoom: f64,
        images: bool,
        offset: Option<Crystal>,
        draft: Option<Cell>,
    ) -> Result<Scene> {
        let m = basis(draft.unwrap_or(self.crystal()?.cell))?;
        let camera = self.camera;
        let corners = cell_corners(m);
        self.scale = 0.43 * width.min(height) * zoom / self.fit_radius;
        let project = |v: Vec3| {
            [
                width / 2. + self.scale * dot(camera[0], v),
                height / 2. + self.scale * dot(camera[1], v),
                dot(camera[2], v),
            ]
        };
        let mut points = vec![];
        let mut primary = vec![];
        for (i, s) in self.crystal()?.sites.iter().enumerate() {
            let f = offset.as_ref().map_or(s.f, |c| c.sites[i].f);
            primary.push(f);
            let mut mask = 0;
            if images {
                for j in 0..3 {
                    if s.f[j].abs() < 1e-6 || (s.f[j] - 1.).abs() < 1e-6 {
                        mask |= 1 << j;
                    }
                }
            }
            for n in 0..=mask {
                if n & !mask != 0 {
                    continue;
                }
                let v = from_fn(|j| {
                    f[j] - 0.5
                        + if (n >> j) & 1 == 0 {
                            0.
                        } else if s.f[j] < 0.5 {
                            1.
                        } else {
                            -1.
                        }
                });
                points.push((i, cart(m, v)));
            }
        }
        let mut geometry = overlays(&self.crystal()?.sites, m, &points, &primary, &self.settings);
        let mut copy = (usize::MAX, 0);
        let mut points: Vec<_> = points
            .into_iter()
            .map(|(i, v)| {
                copy = (i, if copy.0 == i { copy.1 + 1 } else { 0 });
                (i, project(v), copy.1)
            })
            .collect();
        for bond in &mut geometry.bonds {
            *bond = bond.map(project);
        }
        for (_, p) in &mut geometry.outer {
            *p = project(*p);
        }
        for face in &mut geometry.faces {
            for p in face {
                *p = project(*p);
            }
        }
        points.sort_unstable_by(|a, b| a.1[2].total_cmp(&b.1[2]));
        Ok(Scene {
            corners: corners.map(project),
            scale: self.scale,
            geometry,
            drag_position: offset.map(|c| c.sites.iter().map(|s| s.f).collect()),
            points,
            selected: self.selected,
            undo: !self.undo.is_empty(),
            redo: !self.redo.is_empty(),
        })
    }
}
