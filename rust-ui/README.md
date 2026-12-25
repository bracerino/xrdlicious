# Rust workspace

XRDlicious uses one WebAssembly module in the full Streamlit calculator and on the static site. The full calculator keeps the Python packages, sidebar, tabs and advanced analysis tools. The browser handles interactive projection, editing, powder previews, zooming and selecting points for display. JavaScript connects the Rust module to HTML controls and Canvas.

![SrTiO₃ expanded from 3.9059 Å to 4.1 Å, showing the bonds and TiO₆ octahedron. Original and edited powder sticks share one scale.](live-preview.png)

## Editing a structure

1. Open **Visualization → Rust viewer & atom editor → Edit atoms**. Drag empty space to rotate the cell. Select an atom or use the site list, then drag the atom. The camera depth stays fixed. Rotate first to change the plane of motion or enter fractional coordinates for an exact displacement.
2. Watch **Live powder pattern**. Blue circles mark the cell loaded into the editor. Orange diamonds mark the current edit. Both patterns use the original maximum as 100. Click **Original** or **Edited** to hide or restore a pattern. Choose XRD or ND, a source such as Cobalt or Copper Kα1 or their Kα average (or type any wavelength in Å), and the angular range in degrees. The full app initializes the preview from its diffraction controls. Preview controls affect only the preview.
3. Edit the element, occupancy or any of the six lattice parameters. On a mixed site select the species to edit. Coordinates apply to all species sharing the site. The preview responds while typing. Press Enter or leave the field to record one undo step. The panel lists the nearest neighbours of the site and warns about very short contacts, also while placing a new atom. **Delete atom** removes the selected atom and its periodic copies. For a mixed site, **Delete site** removes all its species. The editor keeps up to 40 changes. **Revert all** returns to the structure as loaded, also after **Apply edits**. Ctrl+Z, Ctrl+Shift+Z and Delete work outside the input fields.
4. Choose **Add site**. A new oxygen atom appears beside the cell with a dashed outline. Set the element and occupancy, then drag the atom into the cell, click a position, or enter fractional coordinates. To adjust depth, rotate the cell and drag again. The powder preview includes the proposed site as you position it. **Place atom** commits one undoable change. **Cancel** or Escape discards the proposal. Leave **Wrap into cell on placement** checked to bring out-of-cell coordinates into the primary cell.
5. In the full calculator, enter a **New structure name** and click **Apply edits**. The edited structure is added as a new file and is included in the calculations. The open structure stays unchanged. The viewer keeps your edits, so you can continue and add further variants. A name already in use gets a number, such as `_2`. Select the new structure at the top of the page to use **Atomic Sites**, **Lattice Parameters** and **Export Structure** with it. Use **No symmetry search** to preserve its cell in the calculation. The direct **↓ CIF** export writes an explicit P1 cell. Save before closing the browser tab.

**Keep lattice symmetry** links equivalent lengths and angles for the recognized starting cell. For example, changing *a* in a cubic cell updates *b* and *c*. Clear the checkbox to edit independently. The six fields are independent for triclinic cells, unknown systems and **No symmetry search**. Moving a site moves all its displayed periodic copies. Other symmetry-related sites stay in place unless **Edit equivalent atoms together** is on, so an edit can break space-group symmetry.

The viewer keeps a fixed scale as you edit the cell. Arrow steps are 0.001 Å for lengths and 0.01° for angles. The readout in the upper left shows the difference from the original cell, including changes smaller than one pixel. Use **Reset view** to fit the current cell and restore the starting orientation.

### Symmetry after edits

The badge in the upper left of the viewer shows the space group. It is determined again after every edit, for example `Pm-3m (221) → P4mm (99)` when Ti moves along *c* in SrTiO₃. Click it to open the **Symmetry** tab.

- **Tolerance** is the largest deviation in Å that still counts as symmetric.
- **Apply … to the structure** moves the atoms and the cell onto the exact symmetry found, in the current cell setting. The tab shows the largest shift first. **Keep lattice symmetry** then follows the new crystal system. Undo restores the previous structure.
- The table lists the independent sites with Wyckoff letters. Click a row to select the site.
- **Edit equivalent atoms together** in the **Atoms** tab applies moves, element changes, additions and deletions to all equivalent atoms. An atom on a rotation axis or mirror plane stays on it, and one at a fixed point cannot move.

The search uses [moyo](https://github.com/spglib/moyo) (MIT or Apache-2.0) and runs in its own browser worker.

### Choosing bonds and polyhedra

The panel beside the structure has the tabs **Atoms**, **Cell**, **Symmetry**, **Bonds**, **Polyhedra** and **View**. A green dot marks an overlay that is switched on. The **Bonds** and **Polyhedra** toolbar buttons switch the overlays and open their tab. Both overlays are geometric estimates. They do not affect diffraction.

- **Bonds** filters contacts by element pair in either order. The cutoff multiplies the sum of covalent radii. By default contacts also have to be close to the nearest neighbour of either endpoint. **Include all contacts within the cutoff** removes that second test. Adjust the radius, show distances in Å, or extend bonds to atoms outside the cell. The viewer omits overlapping labels.
- **Polyhedra** keeps a list, such as Ti–O and Sr–O. Click an entry to edit its settings, use its checkbox to hide it, or × to remove it. **Add polyhedra around another atom** adds an entry.
- **All atoms** draws a polyhedron around every atom of the central element. With **Only chosen atoms**, tick atoms in the list or click them in the structure. Each drawn copy of a corner, edge or face atom can be chosen separately.
- **Nearest shell** limits the distances to the window times the shortest one. **Fixed cutoff** uses every neighbour within the chosen radius. Every shape is drawn as the convex hull of the shell.
- **Show connected atoms outside the cell** draws the periodic neighbours that complete each polyhedron, slightly transparent. The view zooms out once if they need room.

The table lists the shape and mean distance of each centre, and the bond-angle variance over the twelve cis angles for octahedra. If nothing is found it shows the neighbour counts within the cutoff. Atoms, bonds and faces are drawn in depth order.

### Orientation

Use the **a**, **b** and **c** buttons to look along a lattice vector. **Crystallographic orientation** in the **View** tab works like the classic viewer: the normal of the plane (h k l) faces you and [u v w] points up. It has the a\*, b\* and c\* presets, a roll angle, the d-spacing and the orientation matrix.

Turn the Rust viewer off for the supercell, CrystalNN and shape-matching controls.

## Exploring a powder pattern

In the live preview, hover to read the cursor coordinates and nearby data. Drag a rectangle to zoom both axes. Drag horizontally to zoom just the angle range with automatic intensity scaling. Shift-drag to pan or use the wheel to zoom around the pointer. Double-click to reset the axes.

### Why adding an atom can leave the peak count unchanged

At fixed lattice parameters and wavelength, changing the atoms changes the [structure factors](https://dictionary.iucr.org/Structure_factor). Several reflections can still have the same powder angle. A new peak can appear if the change breaks a cancellation, or raises an intensity above the display threshold. Each pattern retains intensities above 0.001% of its own maximum. Both are then plotted on a common scale. If the starting range contains no peaks, the edited maximum sets the scale.

The live header shows original and edited peak counts for the calculation range. The summary and **Compare peak values** follow the visible angles. Orange triangles mark new peaks and blue triangles mark lost peaks. Click a table row to zoom to it. **↓ CSV** saves every row in view. **Weak peaks** switches between relative intensity 0–10 and the full scale. **Reset axes** restores the full pattern.

With an unchanged cell, positions match within 0.00001°. After a lattice change the comparison follows each reflection instead, and reports Δ2θ together with peaks that entered or left the angular range. If a peak splits, its original intensity is divided between the components according to the reflections in each. Turn **Follow shifted peaks** off to compare by position only.

**hkl** labels the peaks where there is room. The tooltip and table show the same indices. Each label represents all reflections equivalent under the symmetry of the lattice. Several labels on one peak are listed by decreasing intensity.

To reproduce the [comparison example](peak-comparison.png), import [the test cell](tests/centred.cif) in the standalone workspace and use XRD, 1.7889 Å, 20–125°. Add O with occupancy 1 at fractional coordinates (0.23, 0.31, 0.42). The count increases from 4 to 7. The same edit in the SrTiO₃ example changes intensities while retaining 13 peak positions. The iron cell is a numerical test of centring cancellation.

The powder diffraction section of the full calculator uses Plotly. The interactive data plot offers a **Fast Rust chart** for long measurements. Custom layouts and nonmonotonic lines use Plotly automatically.

## What the preview computes

The preview evaluates single-wavelength powder sticks at the current cell, including partial occupancies, scattering factors, multiplicities and the X-ray or neutron Lorentz correction. It uses the scattering data bundled with pymatgen 2026.5.4 under its [MIT license](web/pymatgen-LICENSE.txt). The full Python calculation remains the place for multiple radiation lines, broadening, displacement, texture, Debye–Waller factors, background processing, fitting and quantitative analysis.

A dedicated worker keeps a reference set of complex structure factors for a fixed cell, radiation and angular range. A site change subtracts its original contribution and adds its new contribution. Changes of lattice, beam or site count require rebuilding the reflection set. Only the latest pending edit is kept during a drag. Large cells can update more slowly. The browser limits enumeration to one million bounding-box candidates and eight million candidate–species evaluations after pairing opposite reflections. Reduce the upper angle or use the full calculator if the preview reaches a limit.

## Running and rebuilding

The full app can use the checked-in `web/xrd_ui.wasm` directly. Follow the Python setup in the [main README](../README.md) and run `python -m streamlit run app.py`. If the module is missing the Python app falls back to the original viewers.

To rebuild with a current stable Rust toolchain, run these commands from the repository root. Commit the regenerated WebAssembly module with changes to the Rust source when deploying the Python app.

```sh
rustup target add wasm32-unknown-unknown
python3 rust-ui/build.py
python3 -m http.server 8113 --bind 127.0.0.1 --directory rust-ui/target/site
```

Open [the standalone workspace](http://127.0.0.1:8113/). This static version starts with the measured SrTiO₃ example. Remove its experimental trace before comparing your own samples. It supports single-block fractional-coordinate CIFs with explicit symmetry operations or declared P1, two-column numeric data, interactive editing, P1 CIF export, XRD and ND sticks, overlays, PNG and peak-list downloads. For ambiguous symmetry or other formats use the full calculator. Links to the hosted calculator and (P)RDF app open separate sessions. Files stay local to the static page and are not passed to those services.

## GitHub Pages

[GitHub Pages serves static files](https://docs.github.com/en/pages/getting-started-with-github-pages/what-is-github-pages). The full calculator needs a Python host such as Streamlit Community Cloud or a local installation. To publish the browser version after pushing the changes, set **Settings → Pages → Source** to **GitHub Actions** and run **Actions → Browser build and GitHub Pages → Run workflow** on the intended branch. The [workflow](../.github/workflows/pages.yml) tests the site and deploys only the staged static directory on manual dispatch. The deployment job reports the Pages URL. A deployment replaces any existing Pages site in that repository.

## Windows x64

Run **Actions → Windows installer → Run workflow** on GitHub. Download the **XRDlicious-Windows-x64** artifact from the completed job, extract it, and run `XRDlicious-Setup-x64.exe`. The [workflow](../.github/workflows/windows.yml) packages a private CPython 3.12 runtime, the scientific packages, the calculator and the Rust launcher. It installs and smoke-tests the package on the runner before uploading it. This build is unsigned.

The per-user installer adds **XRDlicious** and **XRDlicious (P)RDF** to the Start menu. Each opens a local calculator in your default browser. Close its console window to stop the server. Online databases and linked external apps still need internet access. Windows Settings can uninstall it.

## Tests

Run from the root with the Python environment activated. Numerical validation needs Node.js. The browser checks use the Node Playwright package and Chromium with the corresponding local server running.

```sh
cargo test --locked --release --manifest-path rust-ui/Cargo.toml
python rust-ui/tests/validate.py
node rust-ui/tests/bench.cjs
node rust-ui/tests/browser.cjs http://127.0.0.1:8113/
node rust-ui/tests/browser.cjs http://127.0.0.1:8501/ full
```

The benchmark includes request and response serialization. It excludes worker scheduling, browser paint and Python startup. The numerical test compares every peak position and unscaled intensity against pymatgen for four cells, using both X-rays and neutrons. The 64 patterns cover initial structures, addition, movement, element substitution, partial occupancy, lattice changes, deletion and a combined edit. A further 48 patterns use 24 random triclinic cells with mixed sites, before and after an edit. They also check the angle implied by every hkl label and the sum of the comparison rows.
