pub mod cif;
pub mod crystal;
pub mod editor;
pub mod geometry;
pub mod plot;
pub mod powder;
pub mod symmetry;

use crystal::*;
use serde::Deserialize;
use serde_json::{json, Value};
type Result<T> = std::result::Result<T, String>;

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Command {
    Load {
        model: Crystal,
    },
    Fit {
        cell: Cell,
    },
    Import {
        text: String,
    },
    Export,
    Select {
        index: Option<usize>,
    },
    Scene {
        width: f64,
        height: f64,
        zoom: f64,
        images: bool,
        camera: Basis,
        #[serde(default)]
        together: bool,
        drag: Option<[f64; 2]>,
        draft: Option<Cell>,
        probe: Option<Site>,
        #[serde(flatten)]
        settings: Box<geometry::Settings>,
    },
    Move {
        dx: f64,
        dy: f64,
        wrap: bool,
        #[serde(default)]
        together: bool,
    },
    Displace {
        f: Vec3,
        dx: f64,
        dy: f64,
    },
    // Preview an edit without committing it.
    Draft {
        site: Site,
        add: bool,
        together: bool,
    },
    Edit {
        site: Site,
        #[serde(default)]
        together: bool,
    },
    Add {
        site: Site,
        #[serde(default)]
        together: bool,
    },
    Remove {
        #[serde(default)]
        together: bool,
    },
    Replace {
        model: Crystal,
    },
    Orient {
        toward: Vec3,
        // A lattice vector [uvw] instead of the plane normal (hkl).
        direct: bool,
        up: Vec3,
        roll: f64,
    },
    // Run in a separate worker. Its operations come back through SetGroup.
    Symmetry {
        model: Crystal,
        tolerance: f64,
    },
    SetGroup {
        group: Option<symmetry::Group>,
    },
    Elements,
    Compare {
        // Sent once per beam setting. Later edits reuse it.
        original: Option<Crystal>,
        model: Crystal,
        wavelength: f64,
        neutron: bool,
        lo: f64,
        hi: f64,
        track: bool,
    },
    Lattice {
        cell: Cell,
    },
    History {
        redo: bool,
    },
    Preview {
        model: Crystal,
        wavelength: f64,
        neutron: bool,
        lo: f64,
        hi: f64,
    },
    Powder {
        wavelength: f64,
        neutron: bool,
        lo: f64,
        hi: f64,
    },
    Plot {
        lines: Vec<Vec<plot::Point>>,
        bounds: Option<plot::Point>,
    },
    View {
        width: usize,
        factor: f64,
        anchor: f64,
        shift: f64,
    },
    Nearest {
        x: f64,
    },
}
#[derive(Default)]
struct Workspace {
    editor: editor::Editor,
    plot: plot::Plot,
    preview: powder::Preview,
    comparator: powder::Comparator,
}
impl Workspace {
    fn run(&mut self, cmd: Command) -> Result<Value> {
        use Command::*;
        let e = &mut self.editor;
        match cmd {
            Load { model } => e.load(model)?,
            Fit { cell } => {
                e.fit(cell)?;
                return Ok(Value::Null);
            }
            Import { text } => {
                let (model, system) = cif::parse_with_system(&text)?;
                e.load(model)?;
                return Ok(json!({"model":e.model,"system":system,"selected":null}));
            }
            Export => return Ok(json!(e.crystal()?.cif())),
            Select { index } => {
                if index.is_some_and(|i| i >= e.model.as_ref().map_or(0, |m| m.sites.len())) {
                    return Err("Unknown site".into());
                }
                e.selected = index;
            }
            Scene {
                width,
                height,
                zoom,
                images,
                camera,
                together,
                drag,
                draft,
                probe,
                settings,
            } => {
                e.settings = *settings;
                e.camera = camera;
                let offset = drag
                    .map(|[dx, dy]| {
                        let f = e.dragged(dx, dy, false)?;
                        e.replaced(e.site(f)?, together)
                    })
                    .transpose()?;
                let moved = offset.as_ref().zip(e.selected).map(|(c, i)| c.sites[i].f);
                let mut scene = json!(e.scene(width, height, zoom, images, offset, draft)?);
                scene["nearest"] = json!(e.surroundings(moved, probe, draft)?);
                return Ok(scene);
            }
            Displace { f, dx, dy } => return Ok(json!(e.displace(f, dx, dy, false)?)),
            Move {
                dx,
                dy,
                wrap,
                together,
            } => {
                let f = e.dragged(dx, dy, false)?;
                let mut m = e.replaced(e.site(f)?, together)?;
                if wrap {
                    let old = e.crystal()?;
                    for (new, old) in m.sites.iter_mut().zip(&old.sites) {
                        if new.f != old.f {
                            new.f = new.f.map(|v| v.rem_euclid(1.));
                        }
                    }
                }
                e.change(m)?;
            }
            Draft {
                site,
                add,
                together,
            } => {
                let m = if add {
                    e.added(site, together)?
                } else {
                    e.replaced(site, together)?
                };
                return Ok(json!(m));
            }
            Edit { site, together } => {
                let m = e.replaced(site, together)?;
                e.change(m)?;
            }
            Add { site, together } => {
                let index = e.crystal()?.sites.len();
                let m = e.added(site, together)?;
                e.change(m)?;
                e.selected = Some(index);
            }
            Remove { together } => {
                let i = e.selected.ok_or("Select a site")?;
                let mut m = e.crystal()?.clone();
                if together {
                    m = e.known()?.remove(&m, i)?;
                } else {
                    m.sites.remove(i);
                }
                e.change(m)?;
                e.selected = None;
            }
            Replace { model } => {
                e.change(model)?;
                e.selected = None;
                e.group = None;
            }
            Orient {
                toward,
                direct,
                up,
                roll,
            } => {
                let (camera, spacing) = e.orient(toward, direct, up, roll)?;
                return Ok(json!({"camera": camera, "spacing": spacing}));
            }
            Symmetry { model, tolerance } => {
                return Ok(json!(symmetry::find(&model, tolerance)?));
            }
            SetGroup { group } => {
                e.group = group;
                return Ok(Value::Null);
            }
            Elements => return Ok(json!(powder::elements())),
            Compare {
                original,
                model,
                wavelength,
                neutron,
                lo,
                hi,
                track,
            } => {
                let beam = (wavelength, neutron, lo, hi);
                return Ok(json!(self
                    .comparator
                    .compare(original, &model, beam, track)?));
            }
            Lattice { cell } => {
                let mut m = e.crystal()?.clone();
                m.cell = cell;
                e.change(m)?;
            }
            History { redo } => e.history(redo),
            Preview {
                model,
                wavelength,
                neutron,
                lo,
                hi,
            } => {
                model.validate()?;
                return Ok(json!(self
                    .preview
                    .intensities(&model, wavelength, neutron, lo, hi)?));
            }
            Powder {
                wavelength,
                neutron,
                lo,
                hi,
            } => {
                return Ok(json!(powder::pattern(
                    e.crystal()?,
                    wavelength,
                    neutron,
                    lo,
                    hi
                )?))
            }
            Plot { lines, bounds } => {
                self.plot.load(lines)?;
                if let Some(bounds) = bounds {
                    self.plot.set_range(bounds);
                }
                return Ok(Value::Null);
            }
            View {
                width,
                factor,
                anchor,
                shift,
            } => {
                let range = self.plot.navigate(factor, anchor, shift);
                return Ok(json!({"range":range,"indices":self.plot.visible(width)}));
            }
            Nearest { x } => return Ok(json!(self.plot.nearest(x))),
        }
        Ok(json!({"model":e.model,"selected":e.selected}))
    }
}

// One instance per workspace. The host writes a UTF-8 request into input()
// and reads the response before the next call. Rust owns both buffers.
#[derive(Default)]
struct Bridge {
    workspace: Workspace,
    input: Vec<u8>,
    output: Vec<u8>,
}
thread_local! {static BRIDGE:std::cell::RefCell<Bridge>=std::cell::RefCell::default();}
#[no_mangle]
pub extern "C" fn input(size: usize) -> *mut u8 {
    BRIDGE.with_borrow_mut(|b| {
        b.input.resize(size, 0);
        b.input.as_mut_ptr()
    })
}
#[no_mangle]
pub extern "C" fn run() -> *const u8 {
    BRIDGE.with_borrow_mut(|b| {
        let response = serde_json::from_slice(&b.input)
            .map_err(|e| e.to_string())
            .and_then(|cmd| b.workspace.run(cmd));
        b.output = serde_json::to_vec(&response).unwrap();
        b.output.as_ptr()
    })
}
#[no_mangle]
pub extern "C" fn length() -> usize {
    BRIDGE.with_borrow(|b| b.output.len())
}
