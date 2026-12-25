import { setupGeometry, geometrySites, geometryOptions, overlays, bondLabels, openTab, picking, pickCenter } from "./geometry.js";
import { latticeRules } from "./lattice.js";
import { setupSymmetry, symmetryOf, together } from "./symmetry.js";
import { preview, reference } from "./live.js";
import { $, embedded, run, message, context, swatch, frame, save } from "./common.js";

const canvas = $("canvas");
const colors = {O:"#ee414f", Sr:"#50c88d", Ti:"#6285ce", Ba:"#28b48f", C:"#45546b", H:"#e9eeee",
  Fe:"#c25935", Si:"#e5ac7f", Cl:"#56ca3b", Na:"#9b6dda", N:"#3753e6", S:"#f5d147", Cu:"#dc8249"};
function color(el) {
  return colors[el] ?? "hsl(" + ((el.charCodeAt(0)*39 + (el.charCodeAt(1)||0))%360) + " 56% 55%)";
}
function fields(container, names) {
  return names.map(name => {
    const label = document.createElement("label"), input = document.createElement("input");
    input.type = name === "Element" ? "text" : "number";
    input.step = "any";
    label.append(name, input);
    $(container).append(label);
    return input;
  });
}
const coords = fields("coords", ["Frac x", "Frac y", "Frac z"]);
const cellNames = ["a","b","c","α","β","γ"];
const params = fields("parameters", cellNames);
const [element, occ] = fields("species", ["Element","Occupancy"]);
let model, selected, editing = false, pointer, scene, camera, zoom;
let onChange, rules, system, component = 0;
let originalCell, originalModel, loadedModel, draftCell, placement;
export function loadEditor(crystal, changed, crystalSystem, locked=true, original) {
  system=crystalSystem;
  original ??= crystal;
  originalCell=original.cell;
  originalModel=original;
  loadedModel=null;
  rules=latticeRules(system,originalCell);
  $("constraint").hidden=!rules.active;
  $("lock").checked=rules.active && locked;
  onChange = changed;
  reference(original);
  update(run("load", {model: crystal}), false, true);
  reset(originalCell);
}
function reset(cell) {
  run("fit",{cell});
  camera = turned([[1,0,0],[0,-1,0],[0,0,1]],-0.52,-0.34); zoom = 1; pointer = null;
  drawRoom(true);
}
// Independent of the key order used by Python or Rust, and of the last
// digit, which can change when a number passes through JSON.
const signature = ({cell,sites}) => JSON.stringify([cell,sites.map(({f,species})=>[f,species])],
  (_,v)=>typeof v==="number" ? Number(v.toPrecision(12)) : v);
function update(state, notify = true, loaded = false) {
  draftCell = null;
  placement = null;
  model = state.model;
  const snapshot=signature(model);
  loadedModel ??= snapshot;
  $("revert").disabled = snapshot===signature(originalModel);
  $("apply").dataset.pending = snapshot!==loadedModel;
  geometrySites(model.sites,loaded);
  selected = state.selected;
  if ($("lock").checked && rules.constrain(model.cell).some((v,i)=>Math.abs(v-model.cell[i])>1e-5)) {
    $("lock").checked=false;
  }
  if (notify) onChange(model,system);
  const choices = model.sites.map((s, i) => new Option((i+1)+" · "+s.species.map(([el,o]) => el+(o===1?"":" × "+o)).join(" / "), i));
  $("site").replaceChildren(new Option("Select an atom…", ""), ...choices);
  // Use the measured value as the step base. Otherwise the first click
  // rounds a value like 3.9059 to the browser's 0.001 grid.
  params.forEach((v,i) => v.defaultValue = v.value = model.cell[i]);
  $("legend").replaceChildren();
  for (const el of new Set(model.sites.flatMap(s=>s.species.map(([e])=>e)))) {
    const tag = document.createElement("span");
    swatch(tag, color(el), el);
    $("legend").append(tag);
  }
  inspect();
  preview(model);
  symmetryOf(model,loaded ? originalModel : null);
}
function inspect() {
  const site = model.sites[selected];
  const placing = Boolean(placement);
  for (const id of ["site","download","edit"]) $(id).disabled=placing;
  const pending=$("apply").dataset.pending==="true";
  $("apply").disabled=placing || !pending;
  $("apply").textContent=pending ? "● Apply edits" : "Apply edits";
  $("apply").title=pending ? "Add the edited structure to the calculator under this name" : "No edits to apply";
  $("place").hidden = $("cancel").hidden = $("placementHelp").hidden = !placing;
  $("candidate").hidden = !placing;
  $("wrapText").textContent=placing ? "Wrap into cell on placement" : "Wrap into cell after drag";
  $("add").hidden = placing;
  $("site").options[0].text = placing ? "New atom" : "Select an atom…";
  $("site").value = selected ?? "";
  coords.forEach((v,i) => {
    v.defaultValue = v.value = site ? Number(site.f[i].toFixed(10)) : 0;
    v.disabled = !editing || (!site && !placing);
  });
  if (!site || !site.species[component]) component = 0;
  $("component").hidden = !site || site.species.length < 2;
  $("component").replaceChildren(...(site?.species || []).map(([el,o], i) => new Option(el+" × "+o, i)));
  $("component").value = component;
  element.value = site ? site.species[component][0] : "O";
  occ.defaultValue = occ.value = site ? site.species[component][1] : 1;
  element.disabled = occ.disabled = !editing || (!site && !placing);
  $("actions").hidden = $("wrapLabel").hidden = $("togetherLabel").hidden = !editing;
  $("remove").hidden = !site;
  $("live").hidden = !editing;
  const locked=$("lock").checked;
  $("lock").disabled=!editing || placing;
  $("system").textContent=rules.name+" · "+(locked?rules.rule:"All parameters independent");
  params.forEach((input,i)=>input.disabled=!editing || placing || (locked && rules.dependent(i)));
  $("apply").hidden = $("nameLabel").hidden = !embedded || !editing;
  $("remove").disabled=model.sites.length===1;
  $("remove").textContent=site?.species.length>1 ? "Delete site" : "Delete atom";
  $("edit").setAttribute("aria-pressed", editing);
  $("edit").textContent=editing?"✓ Editing atoms":"✎ Edit atoms";
  $("hint").textContent = editing ?
    "Drag an atom to move its entire site in the screen plane. Drag empty space to rotate. Edits can break symmetry." +
    (embedded ? " Apply before changing other calculator settings." : "") :
    "Drag to rotate · Scroll to zoom · Select a site to inspect fractional coordinates";
  draw();
}
function change(op, args) {
  message();
  const before=signature(model);
  try {
    update(run(op, {...args,together:together()}));
    if (together() && (op==="move" || op==="edit") && signature(model)===before) {
      message("Symmetry fixes this value. Turn off “Edit equivalent atoms together” to change this atom alone.");
    }
  }
  catch(e) { message(e.message); update({model,selected},false); }
}
function select(index) {
  if (selected !== index) component = 0;
  selected = run("select",{index}).selected;
  inspect();
}
function readSite() {
  const old = model.sites[selected];
  const species = old ? old.species.slice() : [];
  species[component] = [element.value.trim(), occ.valueAsNumber];
  return {f: coords.map(c => c.valueAsNumber), species};
}
$("edit").onclick = () => {
  editing = !editing;
  if (editing) openTab("atomPanel");
  if (editing && selected === null) select(0);
  else inspect();
  preview(model);
};
$("component").onchange = e => {component = Number(e.target.value); inspect();};
$("site").onchange = e => select(e.target.value === "" ? null : Number(e.target.value));
$("undo").onclick = () => change("history", {redo:false});
$("redo").onclick = () => change("history", {redo:true});
$("revert").onclick = () => change("replace", {model:originalModel});
// Leave the native shortcuts alone while typing in a field.
document.addEventListener("keydown", e => {
  if (!editing || placement || pointer || !canvas.clientWidth || e.target.closest?.("input,select")) return;
  const key=e.key.toLowerCase();
  if ((e.ctrlKey || e.metaKey) && !e.altKey && (key==="z" || key==="y")) {
    e.preventDefault();
    // The buttons only update with the next frame. Do not drop fast input.
    change("history", {redo:key==="y" || e.shiftKey});
  } else if ((key==="delete" || key==="backspace") && selected!==null) {
    e.preventDefault();
    $("remove").click();
  }
});
const known=document.createElement("datalist");
known.id="elements";
document.body.append(known);
element.setAttribute("list",known.id);
element.autocomplete="off";
element.onfocus = () => {
  if (!known.children.length) known.append(...run("elements").map(el=>new Option(el)));
  element.select();
};
function withSite(site) {
  const sites = model.sites.slice();
  sites[selected] = site;
  return {...model, sites};
}
// Equivalent sites follow in the preview too. Incomplete input keeps the
// plain draft, so that the preview reports what is wrong with it.
function drafted(site,add) {
  if (together()) {
    try { return run("draft",{site,add,together:true}); } catch { /* see above */ }
  }
  return add ? {...model,sites:[...model.sites,site]} : withSite(site);
}
// Preview valid drafts during typing. Commit once on blur so a single
// number is a single undo step, including when entered with the keyboard.
for (const field of [...coords, element, occ]) {
  field.oninput = () => {
    if (placement) {
      if (coords.includes(field)) placement.moved=true;
      previewPlacement();
      draw();
    } else if (selected !== null) preview(drafted(readSite(),false));
  };
  field.onchange = () => {
    if (selected !== null) change("edit", {site:readSite()});
  };
}
$("lock").onchange=()=>{
  if ($("lock").checked) change("lattice",{cell:rules.constrain(model.cell)});
  else inspect();
};
for (const field of coords) field.step="0.001";
for (const [i,field] of params.entries()) {
  field.step=i<3?"0.001":"0.01";
  field.title=i<3?"Arrow step 0.001 Å":"Arrow step 0.01°";
  function cell() {
    const values=params.map(v=>v.valueAsNumber);
    return $("lock").checked ? rules.constrain(values) : values;
  }
  field.oninput = () => {
    const values=cell();
    params.forEach((input,j)=>{if(input.disabled) input.value=Number.isFinite(values[j])?values[j]:"";});
    draftCell = values.every(Number.isFinite) ? values : null;
    preview(draftCell ? {...model,cell:draftCell} : model);
    draw();
  };
  field.onchange = () => change("lattice",{cell:cell()});
}
for (const field of [...params,...coords,element,occ]) {
  field.onkeydown = e => { if(e.key==="Enter") field.blur(); };
}
occ.step = "0.01";
occ.max = "1";

// Keep a proposed site out of the committed structure until Place atom.
// Rotating the camera and dragging again lets the user adjust all 3 axes.
function writePosition(f) {
  coords.forEach((v,i)=>v.value=Number(f[i].toFixed(7)));
}
function previewPlacement() {
  const site=readSite();
  $("place").disabled=!placement.moved || !site.f.every(Number.isFinite);
  if (!$("place").disabled) preview(drafted(site,true));
  else preview(model);
}
function drawPlacement() {
  const atom=$("candidate");
  const el=element.value.trim();
  atom.textContent=el.slice(0,2);
  atom.style.setProperty("--atom",color(el || "O"));
  const corners=scene.corners;
  if (!placement.moved) {
    // Stage the atom to the left of the cell at the depth of its centre.
    const x=Math.max(32,Math.min(...corners.map(p=>p[0]))-68);
    writePosition(run("displace",{f:[.5,.5,.5],dx:x-canvas.clientWidth/2,dy:0}));
  }
  const f=coords.map(c=>c.valueAsNumber);
  if (!f.every(Number.isFinite)) return;
  // The orthographic projection is affine in fractional coordinates.
  const project=k=>f.reduce((s,v,i)=>s+v*(corners[1<<i][k]-corners[0][k]),corners[0][k]);
  placement.x=project(0);
  placement.y=project(1);
  atom.style.left=placement.x+"px";
  atom.style.top=placement.y+"px";
}
$("add").onclick = () => {
  message();
  openTab("atomPanel");
  placement={previous:selected,moved:false,zoom};
  // Leave room for the staging area even in a narrow or zoomed view.
  const half=canvas.clientWidth/2;
  const extent=Math.max(...scene.corners.map(p=>Math.abs(p[0]-half)));
  zoom*=Math.min(1,Math.max(half-100,half*.4)/extent);
  select(null);
  $("place").disabled=true;
};
$("cancel").onclick = () => {
  message();
  pointer=null;
  const {previous,zoom:before}=placement;
  placement=null;
  zoom=before;
  select(previous);
  preview(model);
};
document.addEventListener("keydown",e=>{
  if (placement && e.key==="Escape") $("cancel").click();
});
$("place").onclick = () => {
  const site=readSite();
  if ($("wrap").checked) site.f=site.f.map(v=>v-Math.floor(v));
  message();
  try { update(run("add",{site,together:together()})); }
  catch(e) { message(e.message); }
};
$("remove").onclick = () => change("remove");

$("download").onclick = () => save("modified.cif",run("export"));
$("reset").onclick = () => reset(model.cell);

// A 0.001 Å step is typically much smaller than a screen pixel.
function showCellChange(cell) {
  const groups = new Map();
  cell.forEach((value,i)=>{
    const delta=Number((value-originalCell[i]).toFixed(6));
    if (!delta) return;
    const key=(delta>0?"+":"")+delta+(i<3?" Å":"°");
    if (!groups.has(key)) groups.set(key,[]);
    groups.get(key).push(cellNames[i]);
  });
  const badge=$("cellChange");
  const text=Array.from(groups,([change,names])=>names.join(", ")+" "+change).join(" · ");
  if (badge.textContent!==text) badge.textContent=text;
  badge.hidden=!text;
}

function drawScene() {
  if (!model || !canvas.clientWidth) return;
  const drag = pointer?.move ? [pointer.dx,pointer.dy] : null;
  let probe=null;
  if (placement?.moved) {
    const site=readSite();
    if (site.f.every(Number.isFinite) && Number.isFinite(site.species[0][1])) probe=site;
  }
  const view={probe,width:canvas.clientWidth,height:canvas.clientHeight,images:$("images").checked,zoom,camera,drag,together:together(),
    ...geometryOptions()};
  try {
    scene = run("scene",{...view,draft:draftCell});
  } catch (error) {
    if (!draftCell) throw error;
    // Incomplete angles can temporarily be incompatible during typing.
    draftCell = null;
    scene = run("scene",view);
  }
  if (makeRoom) {
    makeRoom=false;
    if (fitOuter()) return drawScene();
  }
  showCellChange(draftCell ?? model.cell);
  const ctx = context(canvas);
  if (scene.drag_position) {
    preview({...model,sites:model.sites.map((s,i)=>({...s,f:scene.drag_position[i]}))});
    coords.forEach((v,i)=>v.value=Number(scene.drag_position[selected][i].toFixed(5)));
  }
  $("undo").disabled = Boolean(placement) || !scene.undo;
  $("redo").disabled = Boolean(placement) || !scene.redo;
  if (placement) drawPlacement();
  showNearest(scene.nearest,Boolean(probe) || selected!==null);
  ctx.lineWidth = 1.5;
  scene.corners.forEach(([x,y],i) => {
    for (let j=0; j<3; j++) {
      if (i & (1<<j)) continue;
      const [u,v] = scene.corners[i | (1<<j)];
      ctx.beginPath(); ctx.moveTo(x,y); ctx.lineTo(u,v);
      ctx.strokeStyle = i ? "#6c7d9d" : ["#d34a54","#199567","#416cd1"][j];
      ctx.stroke();
    }
  });
  const siteColor = i => color(model.sites[i].species[0][0]);
  const steps = overlays(ctx,scene.geometry,scene.scale,radius,siteColor);
  for (const [i,p] of scene.points) steps.push([p[2],()=>drawAtom(ctx,i,p)]);
  for (const [i,p] of scene.geometry.outer) steps.push([p[2],()=>{
    ctx.globalAlpha=.8;
    drawAtom(ctx,i,p,true);
    ctx.globalAlpha=1;
  }]);
  steps.sort((a,b)=>a[0]-b[0]);
  for (const [,step] of steps) step();
  axisNames(ctx,scene.corners);
  bondLabels(ctx,scene.geometry,scene.scale);
}
function axisNames(ctx,corners) {
  const [ox,oy]=corners[0];
  ctx.save();
  ctx.font="italic 700 16px system-ui";ctx.textAlign="center";ctx.textBaseline="middle";
  ctx.lineWidth=4;ctx.lineJoin="round";ctx.strokeStyle="#ffffffe6";
  ["a","b","c"].forEach((name,j)=>{
    const [x,y]=corners[1<<j];
    const length=Math.hypot(x-ox,y-oy);
    if (length<12) return; // looking down this axis
    const away=radiusMax()+13;
    const px=x+(x-ox)/length*away, py=y+(y-oy)/length*away;
    ctx.strokeText(name,px,py);
    ctx.fillStyle=["#c23540","#0f7d53","#2f59b8"][j];
    ctx.fillText(name,px,py);
  });
  ctx.restore();
}
const radiusMax = () => Number($("radius").value)*Math.sqrt(zoom)*1.32;
function showNearest(groups,active) {
  const box=$("nearest"), short=groups.filter(g=>g.short);
  box.hidden=!active;
  box.classList.toggle("warning",short.length>0);
  const title=short.length ? "⚠ Very short contact" : groups.length ? "Nearest neighbours" : "No neighbours within 4 Å";
  const items=(short.length?short:groups).map(g=>g.element+" "+g.distance.toFixed(3)+" Å"+(g.count>1?" ×"+g.count:""));
  const key=title+items.join();
  if (box.dataset.key===key) return;
  box.dataset.key=key;
  const heading=document.createElement("b"), chips=document.createElement("div");
  heading.textContent=title;
  chips.className="chips";
  groups=short.length?short:groups;
  items.forEach((text,i)=>{
    const chip=document.createElement("span");
    chip.className="chip";
    swatch(chip,color(groups[i].element.split("/")[0]),text);
    chips.append(chip);
  });
  box.replaceChildren(heading,chips);
}
function drawAtom(ctx,i,[x,y],outside=false) {
  const [el] = model.sites[i].species[0];
  const r = radius(i);
  const fill = ctx.createRadialGradient(x-r*.35,y-r*.4,r*.04,x,y,r);
  fill.addColorStop(0,"#fff");
  fill.addColorStop(.55,color(el));
  fill.addColorStop(1,"#243856");
  ctx.beginPath(); ctx.arc(x,y,r,0,Math.PI*2); ctx.fillStyle = fill; ctx.fill();
  const species = model.sites[i].species;
  if (species.length>1 || species[0][1]<1) {
    let start = -Math.PI/2;
    ctx.lineWidth = 4;
    for (const [symbol, amount] of species) {
      const end = start+2*Math.PI*amount;
      ctx.beginPath(); ctx.arc(x,y,r-2,start,end);ctx.strokeStyle=color(symbol);ctx.stroke();
      start=end;
    }
    if (start<1.5*Math.PI) {
      ctx.beginPath();ctx.arc(x,y,r-2,start,1.5*Math.PI);ctx.strokeStyle="white";ctx.stroke();
    }
  }
  if (i===scene.selected && !outside) {
    ctx.beginPath(); ctx.arc(x,y,r+4,0,Math.PI*2);
    ctx.strokeStyle = "#e98c18"; ctx.lineWidth = 3; ctx.stroke();
  }
  if ($("labels").checked && !outside) {
    ctx.font = "600 14px system-ui"; ctx.textAlign = "center"; ctx.fillStyle = "#162345";
    ctx.fillText(el+(i+1),x,y-r-7);
  }
}
function radius(i) {
  const el = model.sites[i].species[0][0];
  return Number($("radius").value)*Math.sqrt(zoom)*({O:.78,H:.55,Sr:1.28,Ba:1.32}[el]??1);
}
const draw = frame(drawScene);
// Zoom out once if atoms outside the cell would be cut off in any rotation.
let makeRoom=false;
function drawRoom(room) {
  makeRoom ||= room===true;
  draw();
}
function fitOuter() {
  const w=canvas.clientWidth, h=canvas.clientHeight;
  const reach=Math.max(0,...scene.geometry.outer.map(([i,[x,y,z]])=>Math.hypot(x-w/2,y-h/2,z*scene.scale)+radius(i)));
  const room=.49*Math.min(w,h);
  if (reach<=room || zoom<=.25) return false;
  zoom=Math.max(.25,zoom*room/reach);
  makeRoom=reach>room*1.02;
  return true;
}
setupGeometry(drawRoom,color);
for (const id of ["images","labels","radius"]) $(id).oninput = draw;
function magnify(factor) {zoom = Math.min(7, Math.max(.25,zoom*factor));draw();}
// Turn about the vertical, then the horizontal screen axis. The rows of the
// camera are screen right, screen down and the direction to the viewer.
function turned([right,down,near],dx,dy) {
  const mix=(a,b,p,q)=>a.map((v,i)=>p*v+q*b[i]);
  const x=mix(right,near,Math.cos(dx),Math.sin(dx)), z=mix(near,right,Math.cos(dx),-Math.sin(dx));
  return [x,mix(down,z,Math.cos(dy),Math.sin(dy)),mix(z,down,Math.cos(dy),-Math.sin(dy))];
}
for (const button of document.querySelectorAll(".axis")) button.onclick = () => {
  const axis=Number(button.dataset.axis), unit=k=>[0,1,2].map(i=>Number(i===k%3));
  camera=run("orient",{toward:unit(axis),direct:true,up:unit(axis+2),roll:0}).camera;
  draw();
};
const hkl=["oh","ok","ol"], uvw=["ou","ov","ow"];
function orient() {
  const note=$("orientNote"), read=ids=>ids.map(id=>$(id).valueAsNumber);
  const plane=read(hkl), up=read(uvw);
  $("rollValue").textContent=$("roll").value+"°";
  if (![...plane,...up].every(Number.isInteger)) { note.textContent="Enter whole numbers."; return; }
  try {
    const result=run("orient",{toward:plane,direct:false,up,roll:$("roll").valueAsNumber});
    camera=result.camera;
    const tilt=plane.reduce((s,v,i)=>s+v*up[i],0);
    note.textContent="d("+plane.join(" ")+") = "+result.spacing.toFixed(4)+" Å"+
      (tilt ? ". [u v w] is not in the plane, so its projection points up." : "");
    const [x,y,z]=camera;
    $("matrix").textContent=[x,y.map(v=>-v),z].map(row=>row.map(v=>(v<0?"−":"+")+Math.abs(v).toFixed(6)).join("  ")).join("\n");
    draw();
  } catch (e) { note.textContent=e.message; }
}
for (const id of [...hkl,...uvw,"roll"]) $(id).oninput=orient;
$("orient").onclick=orient;
for (const button of document.querySelectorAll(".presets button")) button.onclick = () => {
  for (const [ids,text] of [[hkl,button.dataset.hkl],[uvw,button.dataset.up]]) text.split(" ").forEach((v,i)=>$(ids[i]).value=v);
  $("roll").value=0;
  orient();
};
setupSymmetry({
  select,
  open:()=>openTab("symmetryPanel"),
  change:draw,
  // Snap the coordinates and use the lattice constraints of the new system.
  snap(found) {
    const next=latticeRules(found.system,found.ideal.cell);
    const usual=next.constrain(found.ideal.cell).every((v,i)=>Math.abs(v-found.ideal.cell[i])<1e-5);
    system=usual ? found.system : null;
    rules=usual ? next : latticeRules(null,found.ideal.cell);
    $("constraint").hidden=!rules.active;
    $("lock").checked=rules.active;
    change("replace",{model:found.ideal});
  }
});
// The calculator has stored these edits. Later ones are pending again.
export function applied(sent) {
  loadedModel=signature(sent);
  $("apply").dataset.pending = signature(model)!==loadedModel;
  inspect();
}
$("plus").onclick = () => magnify(1.2);
$("minus").onclick = () => magnify(1/1.2);
canvas.onwheel = e => {e.preventDefault();magnify(Math.exp(-e.deltaY*.001));};
canvas.onpointerdown = e => {
  if (pointer || !scene || e.button!==0) return;
  const hit = !placement && scene.points.findLast(([i,[x,y]])=>Math.hypot(e.offsetX-x,e.offsetY-y)<=radius(i)+2);
  if (hit) select(hit[0]);
  pointer = {id:e.pointerId,x:e.clientX,y:e.clientY,camera,move:editing && hit,hit,dx:0,dy:0};
  if (placement && Math.hypot(e.offsetX-placement.x,e.offsetY-placement.y)<=28) {
    const f=coords.map(c=>c.valueAsNumber);
    if (f.every(Number.isFinite)) pointer.start=f;
  }
  canvas.setPointerCapture(e.pointerId);
};
function moveCandidate(f,dx,dy) {
  writePosition(run("displace",{f,dx,dy}));
  placement.moved=true;
  previewPlacement();
}
canvas.onpointermove = e => {
  if (e.pointerId!==pointer?.id) return;
  pointer.dx=e.clientX-pointer.x;
  pointer.dy=e.clientY-pointer.y;
  if (pointer.start) moveCandidate(pointer.start,pointer.dx,pointer.dy);
  else if (!pointer.move) camera=turned(pointer.camera,pointer.dx*.009,pointer.dy*.009);
  draw();
};
canvas.onpointerup = e => {
  if (e.pointerId!==pointer?.id) return;
  const {move,hit,dx,dy} = pointer;
  if (hit && picking() && Math.hypot(dx,dy)<=2) pickCenter(hit[0],hit[2]);
  if (pointer.start) {
    if (Math.hypot(dx,dy)>1) moveCandidate(pointer.start,e.clientX-pointer.x,e.clientY-pointer.y);
  } else if (placement && Math.hypot(dx,dy)<2) {
    const f=coords.map(c=>c.valueAsNumber);
    if (f.every(Number.isFinite)) moveCandidate(f,e.offsetX-placement.x,e.offsetY-placement.y);
  }
  pointer = null;
  if (move && Math.hypot(dx,dy)>2) change("move",{dx,dy,wrap:$("wrap").checked});
  else if (move) {inspect();preview(model);}
  draw();
};
canvas.onlostpointercapture = e => {
  if (pointer?.id!==e.pointerId) return;
  pointer=null;
  if (!placement) {inspect();preview(model);}
};
new ResizeObserver(draw).observe(canvas);
