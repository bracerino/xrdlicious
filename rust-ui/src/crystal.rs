use crate::Result;
use serde::{Deserialize, Serialize};
use std::array::from_fn;

pub type Vec3 = [f64; 3];
pub type Basis = [Vec3; 3];
pub type Cell = [f64; 6];

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Site {
    pub species: Vec<(String, f64)>,
    pub f: Vec3,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Crystal {
    pub cell: Cell,
    pub sites: Vec<Site>,
}

pub fn number(element: &str) -> Option<usize> {
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og"
    .split_whitespace().position(|s|s==element).map(|i|i+1)
}

// Integer basis changes that preserve the lattice metric. Applied to hkl
// they generate every reflection with the same d-spacing by symmetry.
pub fn lattice_symmetry(rows: Basis) -> Vec<[[i32; 3]; 3]> {
    let metric: Basis = from_fn(|i| from_fn(|j| dot(rows[i], rows[j])));
    let product = |a: [i32; 3], b: [i32; 3]| {
        let a = a.map(f64::from);
        dot(cart(metric, a), b.map(f64::from))
    };
    let same = |a, b, i: usize, j: usize| {
        (product(a, b) - metric[i][j]).abs() < 1e-5 * (metric[i][i] * metric[j][j]).sqrt()
    };
    let images: [Vec<[i32; 3]>; 3] = from_fn(|i| {
        (0..125)
            .map(|n| [n / 25 - 2, n / 5 % 5 - 2, n % 5 - 2])
            .filter(|&v| same(v, v, i, i))
            .collect()
    });
    let mut found = vec![];
    for &a in &images[0] {
        for &b in images[1].iter().filter(|&&b| same(a, b, 0, 1)) {
            for &c in &images[2] {
                if same(a, c, 0, 2) && same(b, c, 1, 2) {
                    found.push([a, b, c]);
                }
            }
        }
    }
    found
}

pub fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn cart(rows: Basis, f: Vec3) -> Vec3 {
    from_fn(|i| f[0] * rows[0][i] + f[1] * rows[1][i] + f[2] * rows[2][i])
}
pub fn reciprocal(rows: Basis) -> Basis {
    from_fn(|i| {
        let a = rows[(i + 1) % 3];
        let b = rows[(i + 2) % 3];
        let normal = from_fn(|j| a[(j + 1) % 3] * b[(j + 2) % 3] - b[(j + 1) % 3] * a[(j + 2) % 3]);
        let volume = dot(normal, rows[i]);
        normal.map(|v| v / volume)
    })
}
pub fn basis([a, b, c, alpha, beta, gamma]: Cell) -> Result<Basis> {
    if ![a, b, c].iter().all(|&x| x > 0.0 && x <= 1e5)
        || ![alpha, beta, gamma].iter().all(|&x| x > 0. && x < 180.)
    {
        return Err("Invalid lengths or angles".into());
    }
    let (sg, cg) = gamma.to_radians().sin_cos();
    let x = beta.to_radians().cos();
    let y = (alpha.to_radians().cos() - x * cg) / sg;
    let z = (1. - x * x - y * y).sqrt();
    if !z.is_finite() || sg * z < 1e-8 {
        return Err("These angles do not form a unit cell".into());
    }
    Ok([[a, 0., 0.], [b * cg, b * sg, 0.], [c * x, c * y, c * z]])
}

impl Crystal {
    pub fn validate(&self) -> Result<()> {
        basis(self.cell)?;
        if self.sites.is_empty() {
            return Err("A structure needs at least one site".into());
        }
        let mut occupied = std::collections::HashSet::new();
        for site in &self.sites {
            if site.species.is_empty()
                || site
                    .species
                    .iter()
                    .any(|(s, o)| number(s).is_none() || *o <= 0.)
                || site.species.iter().map(|(_, o)| o).sum::<f64>() > 1.000001
            {
                return Err("Check element symbols and occupancies (total must be ≤ 1)".into());
            }
            if !occupied.insert(
                site.f
                    .map(|v| ((v.rem_euclid(1.) * 1e7).round() as i64) % 10_000_000),
            ) {
                return Err("Two sites coincide. Move one or use a mixed site.".into());
            }
        }
        Ok(())
    }

    pub fn cif(&self) -> String {
        let [a, b, c, al, be, ga] = self.cell;
        let mut out=format!("data_XRDlicious\n_space_group_name_H-M_alt 'P 1'\n_space_group_IT_number 1\n_cell_length_a {a}\n_cell_length_b {b}\n_cell_length_c {c}\n_cell_angle_alpha {al}\n_cell_angle_beta {be}\n_cell_angle_gamma {ga}\nloop_\n_space_group_symop_operation_xyz\n'x,y,z'\nloop_\n_atom_site_label\n_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n_atom_site_occupancy\n");
        for (i, s) in self.sites.iter().enumerate() {
            let [x, y, z] = s.f;
            for (el, occ) in &s.species {
                out += &format!("{el}{} {el} {x:.10} {y:.10} {z:.10} {occ}\n", i + 1);
            }
        }
        out
    }
}
