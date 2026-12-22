"""Compare the shipped WASM against pymatgen, including every peak after editing."""
import json
from pathlib import Path
import subprocess

import numpy as np
from pymatgen.analysis.diffraction.neutron import NDCalculator
from pymatgen.analysis.diffraction.xrd import XRDCalculator
from pymatgen.core import Lattice, Structure

root = Path(__file__).resolve().parents[2]
inputs = [root / "examples/SrTiO3.cif",
          root / "example_structures_experiment/Ti_hcp.cif",
          root / "example_structures_experiment/BaTiO3_tetra.cif",
          root / "rust-ui/tests/centred.cif"]
cases = []
for path in inputs:
    crystal = Structure.from_file(path, primitive=False)
    for calculator in (XRDCalculator, NDCalculator):
        angle = (20, 125)
        beam = calculator(wavelength=1.7889)

        def peaks(structure):
            expected = beam.get_pattern(structure, scaled=False, two_theta_range=angle)
            return np.column_stack([expected.x, expected.y]).tolist()

        added = crystal.copy()
        added.append("O", [0.23, 0.31, 0.42])
        moved = added.copy()
        moved.replace(-1, "O", [0.198, 0.216, 0.45])
        substituted = moved.copy()
        substituted.replace(-1, "Fe")
        partial = substituted.copy()
        partial.replace(-1, {"Fe": 0.65})
        resized = partial.copy()
        resized.lattice = Lattice.from_parameters(
            moved.lattice.a * 1.03, *moved.lattice.parameters[1:])
        edited = crystal.copy()
        edited.replace(0, {"Fe": 0.65}, [0.198, 0.216, 0.45])
        cases.append(dict(name=path.stem, text=path.read_text(), neutron=calculator is NDCalculator,
                          original=peaks(crystal), added=peaks(added), moved=peaks(moved),
                          substituted=peaks(substituted), partial=peaks(partial),
                          resized=peaks(resized), deleted=peaks(crystal), edited=peaks(edited)))

script = """
const fs=require('node:fs');
const instance = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync('web/xrd_ui.wasm')));
const w=instance.exports;
function run(request) {
    const bytes=Buffer.from(JSON.stringify(request));
    const input=w.input(bytes.length);
    new Uint8Array(w.memory.buffer,input,bytes.length).set(bytes);
    const start=w.run();
    const result=JSON.parse(Buffer.from(w.memory.buffer,start,w.length()));
    if (result.Err) throw Error(result.Err);
    return result.Ok;
}
const results=JSON.parse(fs.readFileSync(0,'utf8')).map(({text,neutron})=>{
    let {model}=run({op:'import',text});
    const calculate=()=>run({op:'preview',model,wavelength:1.7889,lo:20,hi:125,neutron});
    const change=cmd=>{model=run(cmd).model;return calculate();};
    const original=calculate();
    const added=change({op:'add',site:{species:[['O',1]],f:[0.23,0.31,0.42]}});
    const site={species:[['Fe',0.65]],f:[0.198,0.216,0.45]};
    const moved=change({op:'edit',site:{...site,species:[['O',1]]}});
    const substituted=change({op:'edit',site:{...site,species:[['Fe',1]]}});
    const partial=change({op:'edit',site});
    const resized=change({op:'lattice',cell:[model.cell[0]*1.03,...model.cell.slice(1)]});
    run({op:'history',redo:false});
    run({op:'select',index:model.sites.length-1});
    const deleted=change({op:'remove'});
    run({op:'select',index:0});
    return {original,added,moved,substituted,partial,resized,deleted,edited:change({op:'edit',site})};
});
console.log(JSON.stringify(results));
"""
results = json.loads(subprocess.check_output(
    ["node", "-e", script], cwd=root / "rust-ui", text=True, input=json.dumps(cases)))
for case, actual in zip(cases, results, strict=True):
    print(case["name"], "ND" if case["neutron"] else "XRD",
          len(actual["original"]), "→", len(actual["added"]), "peaks after adding O")
    assert actual.keys() == case.keys() - {"text", "name", "neutron"}
    for stage in actual:
        np.testing.assert_allclose(actual[stage], case[stage], rtol=1e-7, atol=1e-7)
assert len(results[-2]["added"]) > len(results[-2]["original"])
assert len(results[0]["added"]) == len(results[0]["original"])
assert not np.allclose(results[0]["added"], results[0]["original"])
print(f"Verified all peaks in {sum(map(len, results))} patterns.")

# General triclinic cells with mixed sites, before and after an edit of both
# the lattice and the atoms. Also check that each index gives its own angle
# and that the comparison rows account for the whole visible pattern.
rng = np.random.default_rng(5)
elements = ["O", "Fe", "Ti", "H", "Pb", "Na", "Cl", "U", "Ni"]
requests, expected = [], []
while len(requests) < 24:
    n = len(requests)
    cell = np.array([*rng.uniform(2.5, 6, 3), *rng.uniform(65, 115, 3)])
    sites = [dict(f=rng.uniform(0, 1, 3).tolist(),
                  species=[[str(el), float(occ)] for el, occ in
                           zip(rng.choice(elements, 2, replace=False), rng.uniform(0.1, 0.5, 2))])
             for _ in range(rng.integers(1, 5))]
    models = [dict(cell=cell.tolist(), sites=sites),
              dict(cell=(cell * [1.02, 1, 0.99, 1.01, 1, 1]).tolist(),
                   sites=[*sites, dict(f=[0.23, 0.31, 0.42], species=[["O", 1.]])])]
    lattices = [Lattice.from_parameters(*m["cell"]) for m in models]
    if not all(np.isfinite(lat.matrix).all() and lat.volume > 15 for lat in lattices):
        continue
    wavelength, (lo, hi) = float(rng.uniform(1.2, 2)), [(5, 90), (0, 60), (60, 150), (30, 34)][n % 4]
    beam = (NDCalculator if n % 2 else XRDCalculator)(wavelength=wavelength)
    pair = []
    for model, lattice in zip(models, lattices):
        crystal = Structure(lattice, [dict(s["species"]) for s in model["sites"]],
                            [s["f"] for s in model["sites"]])
        try:
            pattern = beam.get_pattern(crystal, scaled=False, two_theta_range=(lo, hi))
            pair.append(np.column_stack([pattern.x, pattern.y]))
        except ValueError:  # pymatgen cannot normalize an empty range
            pair.append(np.empty((0, 2)))
    expected.append((pair, lattices, wavelength))
    requests.append(dict(op="compare", original=models[0], model=models[1], wavelength=wavelength,
                         neutron=bool(n % 2), lo=lo, hi=hi, track=True))
runner = script[:script.index("const results=")] + (
    "console.log(JSON.stringify(JSON.parse(fs.readFileSync(0,'utf8')).map(run)));")
answers = json.loads(subprocess.check_output(
    ["node", "-e", runner], cwd=root / "rust-ui", text=True, input=json.dumps(requests)))
count = 0
for answer, (pair, lattices, wavelength) in zip(answers, expected, strict=True):
    assert answer["tracked"]
    for sticks, side, reference, lattice in zip(
            (answer["reference"], answer["edited"]), ("original", "edited"), pair, lattices):
        values = np.array([s[:2] for s in sticks]).reshape(-1, 2)
        np.testing.assert_allclose(values, reference, rtol=1e-6, atol=1e-7)
        for angle, _, label in sticks:
            first = label[1:label.index(")")]
            hkl = [int(v) for v in (first.split() if " " in first else first)]
            theta = np.degrees(np.arcsin(wavelength / 2 / lattice.d_hkl(hkl)))
            assert abs(2 * theta - angle) < 1e-4, (label, angle)
        total = sum(row[side][1] for row in answer["rows"])
        assert np.isclose(total, reference[:, 1].sum(), rtol=1e-3)
        assert {row[side][0] for row in answer["rows"]} - {None} == {s[0] for s in sticks}
        count += len(sticks)
print(f"Verified {count} indexed peaks in {2 * len(requests)} triclinic patterns.")

# Space groups, orbits and snapped structures against spglib, for the example
# structures and for displaced, substituted, strained and noisy versions.
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer  # noqa: E402

structures = []
for path in sorted([*root.glob("examples/*.cif"), *root.glob("example_structures_experiment/*.cif")]):
    try:
        structures.append((path.stem, Structure.from_file(path, primitive=False)))
    except ValueError:
        print("Skipped", path.name)
cell = Structure.from_file(root / "examples/SrTiO3.cif", primitive=False)
structures.append(("SrTiO3 2x2x1", cell * (2, 2, 1)))
structures.append(("SrTiO3 skewed", Structure(
    Lattice(np.array([[1, 0, 0], [1, 1, 0], [0, 0, 1]]) @ cell.lattice.matrix), cell.species,
    cell.cart_coords, coords_are_cartesian=True)))
tests = []
for name, base in structures:
    if len(base) > 400:
        continue
    moved, mixed, strained, noisy = (base.copy() for _ in range(4))
    moved.translate_sites([0], [0, 0, 0.03], to_unit_cell=False)
    mixed.replace(len(mixed) - 1, {"Mn": 0.4, "V": 0.6})
    strained.lattice = Lattice(strained.lattice.matrix * [1, 1, 1.03])
    noisy.translate_sites(range(len(noisy)), [0.11, 0.07, 0.03], to_unit_cell=False)
    noisy.perturb(0.0004)
    for label, item in dict(base=base, moved=moved, mixed=mixed, strained=strained, noisy=noisy).items():
        tests.append((f"{name} {label}", item))
requests = [dict(op="symmetry", tolerance=0.01, model=dict(
    cell=list(s.lattice.parameters),
    sites=[dict(f=site.frac_coords.tolist(), species=[[e.symbol, float(o)] for e, o in site.species.items()])
           for site in s])) for _, s in tests]
answers = json.loads(subprocess.check_output(
    ["node", "-e", runner], cwd=root / "rust-ui", text=True, input=json.dumps(requests)))
groups, different = set(), []
for (name, structure), answer in zip(tests, answers, strict=True):
    analyzer = SpacegroupAnalyzer(structure, symprec=0.01)
    number = analyzer.get_space_group_number()
    data = analyzer.get_symmetry_dataset()
    if answer["number"] != number:
        different.append((name, answer["number"], number))
        continue
    groups.add(number)
    orbits = {tuple(o["sites"]) for o in answer["orbits"]}
    classes = np.asarray(data.crystallographic_orbits)
    assert orbits == {tuple(np.flatnonzero(classes == k).tolist()) for k in set(classes)}, name
    # The snapped structure has the group even at a very strict tolerance.
    ideal = answer["ideal"]
    snapped = Structure(Lattice.from_parameters(*ideal["cell"]), [dict(s["species"]) for s in ideal["sites"]],
                        [s["f"] for s in ideal["sites"]])
    strict = SpacegroupAnalyzer(snapped, symprec=1e-5).get_space_group_number()
    assert strict == number, (name, strict, number)
    assert answer["largest_shift"] < 0.02, (name, answer["largest_shift"])
assert not different, different
print(f"Verified symmetry of {len(tests)} structures in {len(groups)} space groups.")
