import { $, run } from "./common.js";

// Determine the symmetry of the committed structure after each edit. The
// worker holds the search, this module only shows its latest answer.
let worker, id = 0, reference, model, found, waiting;
let hooks = {};
export const together = () => $("together").checked;

export function setupSymmetry(callbacks) {
  hooks = callbacks;
  $("symprec").onchange = () => request();
  $("together").onchange = () => {
    if (together() && !found) request();
    hooks.change();
  };
  $("snap").onclick = () => found && hooks.snap(found);
  $("groupBadge").onclick = () => hooks.open();
}
export function symmetryOf(next, original) {
  model = next;
  if (original) {
    reference = original;
    $("together").checked = false;
    worker?.terminate();
    worker = null;
  }
  request();
}
function start() {
  worker = new Worker(new URL("./symmetry-worker.js",import.meta.url),{type:"module"});
  worker.fresh = true;
  worker.onmessage = ({data}) => {
    if (data.crashed) { worker.terminate(); worker = null; }
    if (data.id!==id) return;
    clearTimeout(waiting);
    found = data.found;
    if (found) run("set_group",{group:found.group});
    show(data);
  };
  worker.onerror = () => show({error:"Could not start the symmetry search."});
}
function request() {
  if (!model) return;
  if (!worker) start();
  found = null;
  id++;
  $("snap").disabled = true;
  clearTimeout(waiting);
  // Do not flicker for the usual few milliseconds.
  waiting = setTimeout(() => { $("groupNow").textContent = "Determining…"; $("groupBadge").textContent = "…"; },250);
  worker.postMessage({id, model, reference:worker.fresh ? reference : null, tolerance:Number($("symprec").value)});
  worker.fresh = false;
}
const label = ({symbol,number}) => symbol.replace(/\s+/g,"")+" ("+number+")";
function show({found:s, original, error}) {
  const badge = $("groupBadge");
  badge.hidden = !s;
  $("symmetryDetails").hidden = !s;
  if (!s) {
    $("groupNow").textContent = "Not determined";
    $("groupNote").textContent = error;
    return;
  }
  const changed = original && original.number!==s.number;
  $("groupNow").textContent = label(s);
  badge.textContent = changed ? label(original)+" → "+label(s) : label(s);
  badge.classList.toggle("changed",Boolean(changed));
  $("groupNote").textContent = s.system[0].toUpperCase()+s.system.slice(1)+" · "+
    (!original ? "" : changed ? "Loaded structure: "+label(original) : "Same space group as loaded");
  const rows = s.orbits.map(o => {
    const row = document.createElement("tr");
    for (const text of [o.species,o.wyckoff,o.site_symmetry,o.sites.map(i=>i+1).join(", ")]) row.insertCell().textContent = text;
    row.tabIndex = 0;
    row.title = "Select site "+(o.sites[0]+1);
    row.onclick = () => hooks.select(o.sites[0]);
    row.onkeydown = e => { if (e.key==="Enter") row.click(); };
    return row;
  });
  $("orbits").replaceChildren(...rows.slice(0,200));
  const exact = s.largest_shift<1e-7 && s.cell_change<1e-8;
  $("snap").disabled = exact;
  $("snap").textContent = exact ? "✓ Matches this symmetry exactly" : "Apply "+label(s)+" to the structure";
  $("snapNote").textContent = exact ? "" :
    "Moves atoms by up to "+s.largest_shift.toFixed(4)+" Å"+(s.cell_change>1e-8 ? " and adjusts the cell by up to "+s.cell_change.toFixed(4)+" (Å or °)" : "")+". You can undo it.";
}
