// Browser import for single-block, fractional-coordinate CIFs. Require
// explicit operations for non-P1 cells instead of guessing the setting.
use crate::{crystal::*, Result};
use std::collections::HashMap;

fn tokens(text: &str) -> Result<Vec<String>> {
    let mut fields = Vec::new();
    let mut multiline = false;
    for line in text.lines() {
        if line.starts_with(';') {
            multiline = !multiline;
            if multiline {
                fields.push(String::new())
            }
            continue;
        }
        if multiline {
            continue;
        }
        let mut rest = line.trim_start();
        while let Some(c) = rest.chars().next() {
            if c == '#' {
                break;
            }
            if c == '\'' || c == '"' {
                rest = &rest[1..];
                let end = rest
                    .match_indices(c)
                    .find(|(i, _)| {
                        rest[i + 1..].starts_with(char::is_whitespace) || i + 1 == rest.len()
                    })
                    .ok_or("Unterminated CIF quote")?
                    .0;
                fields.push(rest[..end].to_string());
                rest = rest[end + 1..].trim_start();
            } else {
                let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
                fields.push(rest[..end].to_string());
                rest = rest[end..].trim_start();
            }
        }
    }
    Ok(fields)
}

fn value(s: &str) -> Result<f64> {
    s.split('(')
        .next()
        .unwrap()
        .parse::<f64>()
        .ok()
        .filter(|x| x.is_finite())
        .ok_or_else(|| format!("Invalid CIF number {s}"))
}

fn transform(op: &str, xyz: Vec3) -> Result<Vec3> {
    let mut out = [0.; 3];
    let parts: Vec<_> = op.split(',').collect();
    if parts.len() != 3 {
        return Err(format!("Unsupported operation {op}"));
    }
    for (i, p) in parts.iter().enumerate() {
        if p.is_empty() {
            return Err("Empty symmetry component".into());
        }
        for term in p.replace('-', "+-").split('+').filter(|s| !s.is_empty()) {
            let sign = if term.starts_with('-') { -1. } else { 1. };
            out[i] += sign
                * match term.trim_start_matches('-') {
                    "x" => xyz[0],
                    "y" => xyz[1],
                    "z" => xyz[2],
                    t => {
                        if let Some((a, b)) = t.split_once('/') {
                            value(a)? / value(b)?
                        } else {
                            value(t)?
                        }
                    }
                };
        }
        if !out[i].is_finite() {
            return Err("Invalid symmetry translation".into());
        }
        out[i] = out[i].rem_euclid(1.);
        if (out[i] - 1.).abs() < 1e-8 {
            out[i] = 0.;
        }
    }
    Ok(out)
}

pub fn parse(text: &str) -> Result<Crystal> {
    Ok(parse_with_system(text)?.0)
}

// CIFs may omit the international number but still give the full point
// operations. Count distinct rotations modulo inversion and translations.
fn crystal_system(ops: &[String]) -> Result<&'static str> {
    let mut rotations = std::collections::HashSet::new();
    for op in ops {
        let origin = transform(op, [0.; 3])?;
        let mut matrix = [[0i32; 3]; 3];
        for i in 0..3 {
            let mut probe = [0.; 3];
            probe[i] = 0.1;
            let v = transform(op, probe)?;
            for j in 0..3 {
                let d = v[j] - origin[j];
                matrix[i][j] = ((d - d.round()) * 10.).round() as i32;
            }
        }
        let [a, b, c] = matrix;
        let det = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0]);
        if det.abs() != 1 {
            return Err("Invalid symmetry rotation".into());
        }
        rotations.insert(matrix.map(|row| row.map(|x| x * det)));
    }
    let trace = |m: &&[[i32; 3]; 3]| m[0][0] + m[1][1] + m[2][2];
    let thirds = rotations.iter().filter(|m| trace(m) == 0).count();
    Ok(if thirds > 2 {
        "cubic"
    } else if rotations.iter().any(|m| trace(&m) == 2) {
        "hexagonal"
    } else if thirds == 2 {
        "trigonal"
    } else if rotations.iter().any(|m| trace(&m) == 1) {
        "tetragonal"
    } else if rotations.len() >= 4 {
        "orthorhombic"
    } else if rotations.len() == 2 {
        "monoclinic"
    } else {
        "triclinic"
    })
}

pub fn parse_with_system(text: &str) -> Result<(Crystal, &'static str)> {
    let mut tags = HashMap::new();
    let mut ops = vec![];
    let mut atoms = vec![];
    let fields = tokens(text)?;
    let mut it = fields.iter().peekable();
    let mut blocks = 0;
    while let Some(field) = it.next() {
        let key = field.to_ascii_lowercase();
        if key.starts_with("data_") {
            blocks += 1;
            if blocks > 1 {
                return Err("Use the full app for multi-block CIF files".into());
            }
        } else if key.starts_with('_') {
            tags.insert(key, it.next().ok_or("Missing tag value")?.as_str());
        } else if key == "loop_" {
            let mut keys = vec![];
            while it.peek().is_some_and(|s| s.starts_with('_')) {
                keys.push(it.next().unwrap().to_ascii_lowercase())
            }
            if keys.is_empty() {
                return Err("Empty CIF loop".into());
            }
            let col = |tag: &str| keys.iter().position(|k| k == tag);
            while let Some(s) = it.peek() {
                if s.starts_with('_')
                    || s.eq_ignore_ascii_case("loop_")
                    || s.eq_ignore_ascii_case("stop_")
                    || s.to_ascii_lowercase().starts_with("data_")
                {
                    break;
                }
                let row: Vec<_> = it.by_ref().take(keys.len()).collect();
                if row.len() != keys.len() {
                    return Err("Incomplete CIF row".into());
                }
                if let Some(i) =
                    col("_space_group_symop_operation_xyz").or(col("_symmetry_equiv_pos_as_xyz"))
                {
                    ops.push(row[i].to_ascii_lowercase().replace(' ', ""));
                }
                if let Some(x) = col("_atom_site_fract_x") {
                    let el = col("_atom_site_type_symbol")
                        .or(col("_atom_site_label"))
                        .ok_or("Missing element")?;
                    let symbol: String = row[el]
                        .chars()
                        .take_while(char::is_ascii_alphabetic)
                        .collect();
                    let f = [
                        value(row[x])?,
                        value(row[col("_atom_site_fract_y").ok_or("Missing y")?])?,
                        value(row[col("_atom_site_fract_z").ok_or("Missing z")?])?,
                    ];
                    let occ = col("_atom_site_occupancy")
                        .map(|i| value(row[i]))
                        .transpose()?
                        .unwrap_or(1.);
                    atoms.push((symbol, occ, f));
                }
            }
        }
    }
    if ops.len() <= 1 {
        let mut p1 = false;
        for tag in [
            "_space_group_it_number",
            "_symmetry_int_tables_number",
            "_space_group_name_h-m_alt",
            "_symmetry_space_group_name_h-m",
        ] {
            if let Some(s) = tags.get(tag) {
                if !matches!(s.to_ascii_lowercase().replace(' ', "").as_str(), "1" | "p1") {
                    return Err(
                        "Missing symmetry operations. Open this CIF in the full app.".into(),
                    );
                }
                p1 = true;
            }
        }
        if ops.is_empty() && !p1 {
            return Err("No explicit symmetry. Use the full app to resolve this cell.".into());
        }
        if ops.is_empty() {
            ops.push("x,y,z".into())
        }
    }
    let get = |tag: &str| value(tags.get(tag).ok_or_else(|| format!("Missing {tag}"))?);
    let cell = [
        get("_cell_length_a")?,
        get("_cell_length_b")?,
        get("_cell_length_c")?,
        get("_cell_angle_alpha")?,
        get("_cell_angle_beta")?,
        get("_cell_angle_gamma")?,
    ];
    if atoms.len().saturating_mul(ops.len()) > 200_000 {
        return Err("Cell too large for browser import".into());
    }
    let mut sites: Vec<Site> = vec![];
    let mut positions = HashMap::new();
    for (el, occ, xyz) in atoms {
        // Like pymatgen, restore thirds truncated by CIF writers before
        // applying symmetry. Never alter explicitly edited P1 coordinates.
        let xyz = xyz.map(|x| {
            let ideal = (x * 3.).round() / 3.;
            if ops.len() > 1 && (x - ideal).abs() < 1e-4 && ideal.fract() != 0. {
                ideal
            } else {
                x
            }
        });
        let mut seen = std::collections::HashSet::new();
        for op in &ops {
            let f = transform(op, xyz)?;
            let key = f.map(|v| (v * 1e6).round() as i64 % 1_000_000);
            if !seen.insert(key) {
                continue;
            }
            let index = *positions.entry(key).or_insert_with(|| {
                sites.push(Site { species: vec![], f });
                sites.len() - 1
            });
            sites[index].species.push((el.clone(), occ));
        }
    }
    let c = Crystal { cell, sites };
    c.validate()?;
    let system = match tags
        .get("_space_group_it_number")
        .or(tags.get("_symmetry_int_tables_number"))
        .and_then(|n| n.parse::<u16>().ok())
    {
        Some(1..=2) => "triclinic",
        Some(3..=15) => "monoclinic",
        Some(16..=74) => "orthorhombic",
        Some(75..=142) => "tetragonal",
        Some(143..=167) => "trigonal",
        Some(168..=194) => "hexagonal",
        Some(195..=230) => "cubic",
        _ => crystal_system(&ops)?,
    };
    Ok((c, system))
}
