// Run with Playwright installed and the static site and/or Streamlit running.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");

async function chartChecks(page,root,live) {
  const panel=root.locator(live?"#live":"#graph");
  const canvas=panel.locator("canvas");
  await canvas.scrollIntoViewIfNeeded();
  await page.waitForTimeout(150);
  const rect=await canvas.boundingBox();
  const tip=panel.locator(".powder-tooltip");
  const image=()=>canvas.evaluate(c=>c.toDataURL());
  const before=await image();
  const move=(u,v)=>page.mouse.move(rect.x+rect.width*u,rect.y+rect.height*v);
  await move(0.5,0.42);
  await tip.waitFor({timeout:3000});
  assert.match(await tip.innerText(),/\d+\.\d+/);
  if(live){
    await page.mouse.move(rect.x+74+(37.79238-20)/105*(rect.width-98),rect.y+90);
    assert.match(await tip.innerText(),/Original[\s\S]*Edited/);
  }

  await move(0.29,0.19);
  await page.mouse.down();
  await move(0.7,0.65);
  assert(await panel.locator(".zoom-box").isVisible());
  await page.mouse.up();
  await page.waitForTimeout(120);
  assert((await image())!==before,"zoom changed chart");
  await panel.locator(live?"#liveFit":"#fit").click();
  await page.waitForTimeout(120);
  assert((await image())===before,"reset restored original axes");
}

async function addSite(page,root,canvas,image) {
  await tab(root,"Atoms");
  const before=await image();
  await root.locator("#add").click();
  const ghost=root.locator("#candidate");
  await ghost.scrollIntoViewIfNeeded();
  await page.waitForTimeout(200);
  const f=()=>root.locator("#coords input").evaluateAll(fields=>fields.map(i=>i.valueAsNumber));
  assert((await f()).some(v=>v<0 || v>1),"new atom starts outside the cell");
  await root.locator("#species input").first().fill("Fe");
  await root.locator("#species input").first().blur();
  await ghost.scrollIntoViewIfNeeded();
  const box=await canvas.boundingBox(), atom=await ghost.boundingBox();
  await page.mouse.move(atom.x+atom.width/2,atom.y+atom.height/2);
  await page.mouse.down();
  await page.mouse.move(box.x+box.width/2-36,box.y+box.height/2+27,{steps:6});
  await page.waitForTimeout(250);
  assert((await f()).every(v=>v>0 && v<1),"dragged the new site into the cell");
  assert((await image())!==before,"preview includes the proposed site before confirmation");
  assert.match(await root.locator("#peakSummary").innerText(),/Same positions[\s\S]*intensit/);
  await page.mouse.up();
  const finalPosition=await f();
  await root.locator("#place").click();
  assert.deepEqual(await f(),finalPosition);
  assert.equal(await root.locator("#species input").first().inputValue(),"Fe");
  assert.equal(await root.locator("#site option").count(),7);
  await root.locator("#undo").click();
  assert.equal(await root.locator("#site option").count(),6);
  await root.locator("#add").click();
  await ghost.scrollIntoViewIfNeeded();
  await page.waitForTimeout(100);
  const target=await canvas.boundingBox();
  await page.mouse.click(target.x+target.width/2+30,target.y+target.height/2+18);
  assert((await f()).every(v=>v>0 && v<1),"click to position a site");
  await root.locator("#coords input").first().fill("0.25");
  await page.keyboard.press("Escape");
  assert(await ghost.isHidden());
  assert.equal(await root.locator("#site option").count(),6);
  await page.waitForTimeout(230);
  assert((await image())===before,"cancel restores the original preview");
}

const tab=(root,name)=>root.locator("#tabs button",{hasText:name}).click();

async function checkGeometry(page,root,image) {
  const before=await image();
  const info=pattern=>root.locator("#geometryInfo").filter({hasText:pattern}).waitFor({timeout:3000});
  await tab(root,"Polyhedra");
  assert.equal(await root.locator("#center").inputValue(),"Ti");
  assert.equal(await root.locator("#ligand").inputValue(),"O");
  await info(/1 polyhedron/);
  await root.locator("#shapes").filter({hasText:/TiOctahedron1\.95\d+0\.00/}).waitFor({timeout:3000});
  await root.locator("#shellMethod").selectOption("fixed");
  await info(/1 polyhedron/);
  await root.locator("#shellMethod").selectOption("nearest");

  // A second set is added next to the first one.
  const set=n=>root.locator(".set").nth(n);
  await root.locator("#addSet").click();
  assert.equal(await root.locator(".set").count(),2);
  assert.equal(await root.locator("#center").inputValue(),"Sr");
  await info(/ 9 polyhedra/);
  await root.locator("#shapes").filter({hasText:/SrCuboctahedron/}).waitFor({timeout:3000});
  await root.locator("#scopeChosen").click();
  await info(/ 1 polyhedron/);
  assert.equal(await root.locator("#centerList input").count(),8);
  await root.locator("#centerList input").first().check();
  await info(/ 2 polyhedra/);
  await root.locator("#centerList input").last().check();
  await info(/ 3 polyhedra/);
  assert.match(await set(1).innerText(),/2 atoms/);
  if (process.env.POLY_IMAGE && root===page) await page.screenshot({path:process.env.POLY_IMAGE,fullPage:true});
  // Selecting a set for editing leaves both in the list and in view.
  await set(0).locator("button").first().click();
  assert.equal(await root.locator("#center").inputValue(),"Ti");
  assert.equal(await root.locator(".set").count(),2);
  await page.waitForTimeout(80);
  await info(/ 3 polyhedra/);
  await set(0).locator("input").uncheck();
  await info(/ 2 polyhedra/);
  await set(0).locator("input").check();
  await info(/ 3 polyhedra/);
  const picture=()=>root.locator("#canvas").evaluate(c=>c.toDataURL());
  const complete=await picture();
  await root.locator("#complete").uncheck();
  await page.waitForTimeout(80);
  assert((await picture())!==complete,"outer atoms can be hidden");
  await root.locator("#complete").check();

  // Clicking atoms chooses centres only in the "chosen atoms" mode.
  const canvas=root.locator("#canvas");
  const middle=async()=>{
    await canvas.scrollIntoViewIfNeeded();
    const box=await canvas.boundingBox();
    await page.mouse.click(box.x+box.width/2,box.y+box.height/2);
    await page.waitForTimeout(80);
  };
  await middle();
  await info(/ 3 polyhedra/);
  await root.locator("#scopeChosen").click();
  await info(/ 2 polyhedra/);
  await middle();
  await info(/ 3 polyhedra/);
  assert.match(await set(0).innerText(),/1 atom/);
  await root.locator("#scopeAll").click();
  await set(1).locator("button").last().click();
  assert.equal(await root.locator(".set").count(),1);
  await info(/ 1 polyhedron/);
  await root.locator("#reset").click();

  await tab(root,"Bonds");
  await root.locator("#bondA").selectOption("Ti");
  await root.locator("#bondB").selectOption("O");
  await info(/^6 bonds/);
  await root.locator("#lengths").check();
  await tab(root,"View");
  await root.locator("#images").uncheck();
  await info(/^6 bonds/);
  await tab(root,"Polyhedra");
  await root.locator("#complete").uncheck();
  await info(/^3 bonds/);
  await tab(root,"Bonds");
  await root.locator("#extend").check();
  await info(/^9 bonds/);
  await root.locator("#extend").uncheck();
  await root.locator("#lengths").uncheck();
  await tab(root,"Polyhedra");
  await root.locator("#complete").check();
  await tab(root,"View");
  await root.locator("#images").check();
  await page.waitForTimeout(100);
  assert.equal((await image())===before,true,"display settings leave diffraction unchanged");
  await tab(root,"Atoms");
}

async function wavelengthPresets(root) {
  const menu=root.locator("#waveSource"), wave=root.locator("#wave");
  const start=await wave.inputValue(), peaks=()=>root.locator("#status").innerText();
  const text=()=>menu.evaluate(m=>m.selectedOptions[0].text);
  await root.locator("#status").filter({hasText:/\d+ peaks/}).waitFor();
  assert.match(await text(),/^Cobalt/);
  const cobalt=await peaks();
  await menu.selectOption({label:"Molybdenum Kα1"});
  assert.equal(await wave.inputValue(),"0.7093");
  for (let i=0;i<60 && (await peaks())===cobalt;i++) await new Promise(r=>setTimeout(r,50));
  await root.locator("#status").filter({hasText:/\d+ peaks/}).waitFor();
  assert.notEqual(await peaks(),cobalt,"the preset recalculates the pattern");
  await wave.fill("1.6");
  assert.equal(await text(),"Custom");
  await root.locator("#source").selectOption("ND");
  await menu.selectOption({label:"Thermal neutrons"});
  assert.equal(await wave.inputValue(),"1.54");
  await root.locator("#source").selectOption("XRD");
  await wave.fill(start);
  assert.match(await text(),/^Cobalt/);
}

async function symmetryChecks(page,root,canvas) {
  const now=pattern=>root.locator("#groupNow").filter({hasText:pattern}).waitFor({timeout:3000});
  const badge=pattern=>root.locator("#groupBadge").filter({hasText:pattern}).waitFor({timeout:3000});
  const coords=root.locator("#coords input");
  await badge(/^Pm-3m \(221\)$/);
  await root.locator("#groupBadge").click();
  await now(/^Pm-3m \(221\)$/);
  assert.equal(await root.locator("#orbits tr").count(),3);
  assert.match(await root.locator("#orbits tr").last().innerText(),/O\s+3c[\s\S]*3, 4, 5/);
  assert(await root.locator("#snap").isDisabled());

  // Displace Ti, find the lower group, then restore the higher one.
  await tab(root,"Atoms");
  await root.locator("#site").selectOption("1");
  await coords.nth(2).fill("0.51");
  await coords.nth(2).blur();
  await badge(/^Pm-3m \(221\) → P4mm \(99\)$/);
  await tab(root,"Symmetry");
  if (process.env.SYM_IMAGE && root===page) await page.screenshot({path:process.env.SYM_IMAGE,fullPage:true});
  await root.locator("#symprec").selectOption("0.1");
  await now(/^Pm-3m/);
  await root.locator("#snapNote").filter({hasText:/up to 0\.0391 Å/}).waitFor({timeout:3000});
  await root.locator("#snap").click();
  await root.locator("#symprec").selectOption("0.01");
  await now(/^Pm-3m/);
  await tab(root,"Atoms");
  await root.locator("#site").selectOption("1");
  assert.equal(Number(await coords.nth(2).inputValue()),0.5);

  // Edit equivalent atoms together, in the preview and when committed.
  const elements=()=>root.locator("#site option").allInnerTexts();
  await root.locator("#together").check();
  await root.locator("#site").selectOption("2");
  await root.locator("#species input").first().fill("F");
  await root.locator("#species input").first().blur();
  assert.equal((await elements()).filter(t=>t.endsWith("F")).length,3);
  await root.locator("#site").selectOption("1");
  await coords.first().fill("0.55");
  await coords.first().blur();
  await root.locator("#message").filter({hasText:/Symmetry fixes/}).waitFor({timeout:3000});
  await root.locator("#add").click();
  for (const [i,v] of ["0.3","0","0"].entries()) await coords.nth(i).fill(v);
  await root.locator("#place").click();
  assert.equal(await root.locator("#site option").count(),12);
  await badge(/^Pm-3m \(221\)$/);
  await root.locator("#remove").click();
  assert.equal(await root.locator("#site option").count(),6);
  await root.locator("#together").uncheck();
  await root.locator("#revert").click();
  await badge(/^Pm-3m \(221\)$/);

  // Orientation by plane normal and upward direction, as in the classic view.
  const picture=()=>canvas.evaluate(c=>c.toDataURL());
  await tab(root,"View");
  const views=new Set([await picture()]);
  for (const name of ["a*","b*","c*"]) {
    await root.locator(".presets button",{hasText:name}).click();
    await page.waitForTimeout(80);
    views.add(await picture());
  }
  assert(views.size>=3,"presets change the view");
  for (const id of ["oh","ok","ol"]) await root.locator("#"+id).fill("1");
  for (const [id,v] of [["ou","1"],["ov","-1"],["ow","0"]]) await root.locator("#"+id).fill(v);
  await root.locator("#orientNote").filter({hasText:/^d\(1 1 1\) = 2\.2551 Å$/}).waitFor({timeout:3000});
  await page.waitForTimeout(80);
  const body=await picture();
  if (process.env.VIEW_IMAGE && root===page) await page.screenshot({path:process.env.VIEW_IMAGE,fullPage:true});
  await root.locator("#roll").fill("30");
  await page.waitForTimeout(80);
  assert((await picture())!==body,"roll turns the view");
  await root.locator("#oh").fill("0");await root.locator("#ok").fill("0");await root.locator("#ol").fill("0");
  await root.locator("#orientNote").filter({hasText:/other than zero/}).waitFor({timeout:3000});
  await root.locator(".presets button").last().click();
  await root.locator("#reset").click();
  await tab(root,"Atoms");
}

async function editingAids(page,root,canvas) {
  const picture=()=>canvas.evaluate(c=>c.toDataURL());
  const labels=()=>root.locator("#peakRows td:first-child").allInnerTexts();
  await root.locator("#site").selectOption("1");
  await root.locator("#nearest").filter({hasText:/^Nearest neighboursO 1\.953 Å ×6/}).waitFor({timeout:3000});
  await root.locator("#reset").click();
  await page.waitForTimeout(80);
  const free=await picture();
  for (const axis of ["a","b","c"]) {
    const before=await picture();
    await root.locator(".axis",{hasText:axis}).click();
    await page.waitForTimeout(80);
    assert((await picture())!==before,"view along "+axis);
  }
  await root.locator("#reset").click();
  await page.waitForTimeout(80);
  assert((await picture())===free,"reset restores the first view");

  // An atom on top of another one gives a warning before it is placed.
  await root.locator("#add").click();
  for (const [i,v] of ["0.5","0.5","0.6"].entries()) await root.locator("#coords input").nth(i).fill(v);
  await root.locator("#nearest.warning").filter({hasText:/short contactTi 0\.391/}).waitFor({timeout:3000});
  await root.locator("#cancel").click();
  await root.locator("#nearest:not(.warning)").filter({hasText:/^Nearest neighboursO 1\.953/}).waitFor({timeout:3000});

  // Keyboard shortcuts, and one step back to the loaded structure.
  assert(await root.locator("#revert").isDisabled());
  await root.locator("#site").selectOption("2");
  await root.locator("#edit").focus();
  await page.keyboard.press("Delete");
  assert.equal(await root.locator("#site option").count(),5);
  await page.keyboard.press("Control+z");
  assert.equal(await root.locator("#site option").count(),6);
  await page.keyboard.press("Control+Shift+z");
  assert.equal(await root.locator("#site option").count(),5);
  await root.locator("#revert").click();
  assert.equal(await root.locator("#site option").count(),6);
  assert(await root.locator("#revert").isDisabled());

  // A lattice change follows reflections instead of losing every peak.
  const summary=pattern=>root.locator("#peakSummary").filter({hasText:pattern}).waitFor({timeout:3000});
  await root.locator("#peakDetails summary").click();
  await summary(/Patterns match/);
  await root.locator("#peakRows tr").first().waitFor({timeout:3000});
  assert.deepEqual((await labels()).slice(0,3),["(100)","(110)","(111)"]);
  await tab(root,"Cell");
  const cell=root.locator("#parameters input").first();
  await cell.fill("4.1");
  await summary(/^13 peaks shifted, up to -\d+\.\d+°1 entered the range$/);
  assert(await root.locator("#peakTable th.shift").isVisible());
  await root.locator("#track").uncheck();
  await summary(/14 edited-only13 original-only/);
  await root.locator("#track").check();
  await summary(/13 peaks shifted/);
  const file=page.waitForEvent("download");
  await root.locator("#peakCsv").click();
  const csv=require("node:fs").readFileSync(await (await file).path(),"utf8").trim().split("\n");
  assert.equal(csv.length,15);
  assert.match(csv[1],/^"\(100\)",26\.4/);
  await root.locator("#peakRows tr").nth(1).click();
  await summary(/^1 peak shifted/);
  await root.locator("#liveFit").click();
  await summary(/13 peaks shifted/);
  await cell.blur();
  await root.locator("#undo").click();
  await summary(/Patterns match/);
  assert(await root.locator("#trackLabel").isHidden());
  const pattern=()=>root.locator("#preview").evaluate(c=>c.toDataURL());
  const full=await pattern();
  await root.locator("#weak").click();
  await page.waitForTimeout(80);
  assert.equal(await root.locator("#weak").getAttribute("aria-pressed"),"true");
  await root.locator("#weak").click();
  await page.waitForTimeout(80);
  assert((await pattern())===full,"Weak peaks toggles back");
  await root.locator("#peakDetails summary").click();
}

async function extinctionChecks(p) {
  await p.locator("#cif").setInputFiles(require("node:path").join(__dirname,"centred.cif"));
  await p.getByText("centred.cif · 2 sites").waitFor();
  const status=pattern=>p.locator("#status").filter({hasText:pattern}).waitFor({timeout:3000});
  await status(/4 → 4 peaks/);
  await p.locator("#add").click();
  for (const [i,v] of ["0.23","0.31","0.42"].entries()) await p.locator("#coords input").nth(i).fill(v);
  await p.locator("#place").click();
  await status(/4 → 7 peaks/);
  await p.locator("#peakDetails summary").click();
  await p.locator("#peakRows .unique").first().waitFor();
  assert.equal(await p.locator("#peakRows .unique").count(),3);
  const chart=()=>p.locator("#preview").evaluate(c=>c.toDataURL());
  const full=await chart();
  await p.locator("#weak").click();
  await p.waitForTimeout(120);
  assert((await chart())!==full,"weak peaks have a separate intensity zoom");
  await p.locator("#liveFit").click();
  await p.waitForTimeout(120);
  assert((await chart())===full,"reset restores the full scale");
  if (process.env.PEAK_IMAGE) await p.screenshot({path:process.env.PEAK_IMAGE,fullPage:true});
  await p.locator("#start").fill("33");
  await p.locator("#end").fill("36");
  await status(/0 → 1 peaks/);
  assert.match(await p.locator("#peakRows").innerText(),/Edited only/);
  await p.locator("#undo").click();
  await status(/0 → 0 peaks/);
  await p.locator("#redo").click();
  await status(/0 → 1 peaks/);
}

async function drag(page, root) {
  await root.locator("#edit").click();
  const canvas = root.locator("#canvas");
  assert(await root.locator("#revert").isDisabled(),"nothing to revert after loading");
  await canvas.scrollIntoViewIfNeeded();
  await page.waitForTimeout(300);
  await root.locator("#status").filter({hasText:/peaks/}).waitFor({timeout:5000});
  const image = () => root.locator("#preview").evaluate(c=>c.toDataURL());
  await root.locator("#bonds").click();
  await root.locator("#octahedra").click();
  await root.locator("#geometryInfo").filter({hasText:/1 polyhedron/}).waitFor({timeout:3000});
  assert.match(await root.locator("#geometryInfo").innerText(),/[1-9]\d* bonds/);
  await checkGeometry(page,root,image);
  await wavelengthPresets(root);
  await symmetryChecks(page,root,canvas);
  await editingAids(page,root,canvas);
  await chartChecks(page,root,true);
  await tab(root,"Atoms");
  await root.locator("#site").selectOption("");
  await tab(root,"Cell");
  const parameters=root.locator("#parameters input");
  assert.match(await root.locator("#system").innerText(),/Cubic/);
  assert(await parameters.nth(1).isDisabled());
  await page.waitForTimeout(150);
  const structure=()=>canvas.evaluate(c=>c.toDataURL());
  const initial=await structure();
  await parameters.first().press("ArrowUp");
  await root.locator("#cellChange").filter({hasText:"+0.001 Å"}).waitFor({timeout:3000});
  assert((await structure())!==initial,"single lattice step redraws the crystal");
  await parameters.first().blur();
  assert.equal(Number(await parameters.nth(2).inputValue()),3.9069);
  await root.locator("#undo").click();
  await page.waitForTimeout(150);
  assert((await structure())===initial,"undo restores original scale");
  await parameters.first().fill("4.1");
  await page.waitForTimeout(150);
  const expanded=await structure();
  if (root===page && process.env.PREVIEW_IMAGE) await page.screenshot({path:process.env.PREVIEW_IMAGE,fullPage:true});
  assert(expanded!==initial,"cubic expansion appears while typing");
  await parameters.first().blur();
  await page.waitForTimeout(150);
  assert((await structure())===expanded,"committed cell keeps the preview scale");
  await root.locator("#undo").click();
  await page.waitForTimeout(200);
  await addSite(page,root,canvas,image);
  await tab(root,"Cell");
  await root.locator("#lock").uncheck();
  assert(await parameters.nth(1).isEnabled());
  await root.locator("#lock").check();
  await tab(root,"Atoms");
  await root.locator("#site").selectOption("2");
  await root.locator("#remove").click();
  assert.equal(await root.locator("#site option").count(),5);
  await root.locator("#undo").click();
  assert.equal(await root.locator("#site option").count(),6);
  await root.locator("#site").selectOption("1");
  await canvas.scrollIntoViewIfNeeded();
  await page.waitForTimeout(300);
  if (root===page) {
    const occupancy=root.locator("#species input").nth(1);
    await occupancy.fill("0.6");
    await occupancy.blur();
    await page.waitForTimeout(300);
    const both = await image();
    await root.locator("#original").click();
    await page.waitForTimeout(100);
    assert((await image())!==both, "can isolate the edited pattern");
    await root.locator("#original").click();
    await root.locator("#undo").click();
    await root.locator("#site").selectOption("1");
    await page.waitForTimeout(200);
  }
  const original = await image();
  const box = await canvas.boundingBox();
  const x = box.x + box.width/2, y = box.y + box.height/2;
  await page.mouse.move(x, y);
  await page.mouse.down();
  await page.mouse.move(x+42, y-18, {steps:8});
  await page.waitForTimeout(250);
  assert((await image())!==original,"powder preview updated while pointer held");
  await page.mouse.up();
  const coordinate = root.locator("#coords input").first();
  const value = Number(await coordinate.inputValue());
  assert(value > .5 && value < 1, "center Ti moved");
  await root.locator("#undo").click();
  await root.locator("#site").selectOption("1");
  assert.equal(Number(await coordinate.inputValue()), .5);
  await root.locator("#redo").click();
  await root.locator("#site").selectOption("1");
  assert.equal(Number(await coordinate.inputValue()), value);
  await page.waitForTimeout(200);
  for (const [selector,index,input] of [["#species input",0,"Fe"],["#species input",1,"0.7"],["#parameters input",0,"4.1"]]) {
    await tab(root,selector.startsWith("#param") ? "Cell" : "Atoms");
    const field = root.locator(selector).nth(index);
    const before = await image();
    await field.fill(input);
    await page.waitForTimeout(260);
    assert((await image())!==before,"live preview updated while typing "+input);
    assert.match(await root.locator("#status").textContent(),/peaks/);
    await field.blur();
    await page.waitForTimeout(120);
  }
  await tab(root,"Atoms");
  return value;
}

// Apply adds a new structure and leaves the open one and the viewer alone.
async function namedStructures(page) {
  await page.getByText("Load SrTiO₃ example").first().click();
  const f=page.locator('iframe[src*="xrd_workspace"]').first().contentFrame();
  const badge=text=>f.locator("#groupBadge").filter({hasText:text}).waitFor();
  const name=f.locator("#newName"), apply=f.locator("#apply"), c=f.locator("#parameters input").nth(2);
  const added=text=>page.getByText("Added "+text+" as a new structure").waitFor();
  await badge("221");
  if (!/Editing/.test(await f.locator("#edit").innerText())) await f.locator("#edit").click();
  assert.equal(await name.inputValue(),"SrTiO3_edited");
  assert(await apply.isDisabled());
  await tab(f,"Cell");
  await f.locator("#lock").uncheck();
  await c.fill("4.1");
  await c.blur();
  await badge("P4/mmm (123)");
  await f.locator("#octahedra").click();
  await tab(f,"Polyhedra");
  await f.locator("#addSet").click();
  // Marks this document. A reloaded viewer would lose it.
  await f.locator("body").evaluate(()=>{window.kept=true;});
  await name.fill("STO strained");
  await apply.click();
  await added("STO strained.cif");
  await f.locator("#apply:disabled").waitFor();
  const unchanged=async()=>{
    assert(await f.locator("body").evaluate(()=>window.kept),"the viewer does not reload");
    assert.equal(Number(await c.inputValue()),4.1);
    assert.equal(await f.locator(".set").count(),2);
    assert(await f.locator("#undo").isEnabled());
  };
  await unchanged();
  assert.equal(await page.locator(".st-key-se_select_structure input").first().inputValue(),"SrTiO3.cif");
  // A further variant gets a name of its own.
  await f.locator("#newName").evaluate(async n=>{while (n.value!=="STO strained_2") await new Promise(r=>setTimeout(r,30));});
  await tab(f,"Cell");
  await c.fill("4.2");
  await c.blur();
  await name.fill("STO strained");
  await apply.click();
  await added("STO strained_2.cif");
  assert.equal(Number(await c.inputValue()),4.2);
  if (process.env.APPLY_IMAGE) await page.screenshot({path:process.env.APPLY_IMAGE});
  const chart=page.locator('[data-testid="stPlotlyChart"]');
  await chart.getByText(/STO strained_2/).first().waitFor({state:"attached"});
  // The original is untouched, and the new structure opens with its own cell.
  await page.getByRole("tab",{name:/Lattice Parameters/}).first().click();
  assert.equal(await page.locator('[class*="st-key-se_a_"] input').first().inputValue(),"3.90590");
  await page.getByRole("tab",{name:/Visualization/}).first().click();
  await page.locator(".st-key-se_select_structure [role=combobox], .st-key-se_select_structure input").first().click();
  await page.getByRole("option",{name:"STO strained.cif"}).click();
  await badge(/^P4\/mmm \(123\)$/);
  await tab(f,"Cell");
  assert.match(await f.locator("#system").innerText(),/^Tetragonal · b = a/);
  assert.equal(Number(await c.inputValue()),4.1);
}

async function main() {
  const browser = await chromium.launch();
  const p = await browser.newPage({viewport:{width:1440,height:940}});
  p.setDefaultTimeout(8000);
  const errors = [];
  p.on("pageerror", e=>errors.push(e.message));
  try {
    await p.goto(process.argv[2] || "http://127.0.0.1:8113/");
    if (process.argv[3] === "full") {
      const second=await browser.newPage({viewport:{width:1440,height:940}});
      second.setDefaultTimeout(8000);
      second.on("pageerror", e=>errors.push(e.message));
      await second.goto(process.argv[2]);
      await namedStructures(second);
      await second.close();
      await p.getByText("Load SrTiO₃ example").first().click();
      const frames=p.locator('iframe[src*="xrd_workspace"]');
      const viewer=frames.first().contentFrame();
      await viewer.locator("#edit").waitFor();
      const chart=p.locator('[data-testid="stPlotlyChart"]');
      await chart.first().waitFor({state:"attached",timeout:8000});
      assert.equal(await frames.count(),1);
      assert.equal(await p.getByText("Fast Rust chart").count(),0);
      const value=await drag(p,viewer);
      const comparison = () => viewer.locator("#preview").evaluate(c=>c.toDataURL());
      const edited = await comparison();
      assert.match(await viewer.locator("#apply").innerText(),/●/);
      await viewer.locator("#apply").click();
      await p.getByText("Added SrTiO3_edited.cif as a new structure").waitFor();
      await viewer.locator("#apply:disabled").waitFor();
      assert((await comparison())===edited,"Apply keeps the original pattern for comparison");
      assert(await viewer.locator("#revert").isEnabled(),"original stays available after Apply");
      await chart.getByText(/SrTiO3_edited/).first().waitFor({state:"attached",timeout:8000});
      // The table of the new structure holds the mixed site and its position.
      await p.locator(".st-key-se_select_structure [role=combobox], .st-key-se_select_structure input").first().click();
      await p.getByRole("option",{name:"SrTiO3_edited.cif"}).click();
      await viewer.locator("#site option",{hasText:"Fe"}).waitFor({state:"attached"});
      const names=await viewer.locator("#site option").allInnerTexts();
      await viewer.locator("#edit").click();
      await viewer.locator("#site").selectOption(String(names.findIndex(t=>t.includes("Fe"))-1));
      assert.equal(Number(await viewer.locator("#species input").last().inputValue()),0.7);
      assert.equal(Number(await viewer.locator("#parameters input").first().inputValue()),4.1);
      await p.getByText("Visualization",{exact:false}).first().click();
      await p.getByText("Rust viewer & atom editor").first().click();
      await p.getByText("Coordination polyhedra").first().waitFor({timeout:8000});
      assert.equal(await p.locator('[data-testid="stException"]').count(),0);
    } else {
      await p.getByText("SrTiO3.cif · 5 sites").waitFor();
      await drag(p,p);
      const comparison = () => p.locator("#preview").evaluate(c=>c.toDataURL());
      const edited = await comparison();
      await p.locator("#files .active").click();
      await p.waitForTimeout(300);
      assert((await comparison())===edited,"Reopening a file keeps the initial pattern");
      const fileReady=p.waitForEvent("download");
      await p.locator("#download").click();
      const cif=await (await fileReady).path();
      const data=require("node:fs").readFileSync(cif,"utf8");
      assert.match(data,/Fe2 Fe .* 0.7/);
      assert.match(data,/_cell_length_a 4.1/);
      await p.locator("#cif").setInputFiles({name:"edited.cif",mimeType:"text/plain",buffer:Buffer.from(data)});
      await p.getByText("edited.cif · 5 sites").waitFor();
      await p.locator("#diffraction").click();
      await p.locator("#traces button").first().waitFor();
      assert.equal(await p.locator("#traces button").count(),2);
      await p.locator("#type").selectOption("ND");
      await p.locator("#calculate").click();
      assert.match(await p.locator("#traces").innerText(),/ND/);
      await chartChecks(p,p,false);
      await p.locator("#chart").hover();
      await p.mouse.wheel(0,-400);
      await p.locator("#fit").click();
      assert.equal(await p.locator("#message").textContent(),"");
      await extinctionChecks(p);
    }
    assert.deepEqual(errors,[]);
    console.log("Browser checks passed");
  } catch(e) {
    console.error(errors, (await p.locator("body").innerText()).slice(0,2000));
    for (const f of p.frames().slice(1)) console.error(f.url(),(await f.locator("body").innerText({timeout:1000}).catch(()=>"-")).slice(0,350));
    throw e;
  } finally {await browser.close();}
}
main();
